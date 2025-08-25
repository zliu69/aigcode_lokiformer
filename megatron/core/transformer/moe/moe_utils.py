# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

import math
from typing import Optional

import torch

from megatron.core import parallel_state
from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region

try:
    from megatron.core.extensions.transformer_engine import (
        fused_permute,
        fused_sort_chunks_by_index,
        fused_unpermute,
    )

    HAVE_TE = True
except ImportError:
    HAVE_TE = False


def top_p_sampling_batched_all_sequence(
    logits: torch.Tensor,
    top_p: float = 0.9,
    temperature: float = 1.0,
):
    """
    Apply Top-p (nucleus) sampling for MoE routing.

    Args:
        logits: [num_tokens, num_experts]
        top_p: cumulative probability threshold
        temperature: softmax temperature

    Returns:
        probs_out:   [num_tokens, num_experts]  非选中专家的 prob 为 0
        indices_out: [num_tokens, num_experts]  每行固定为 arange(num_experts)
    """
    # 1. temperature & softmax
    logits = logits / temperature
    probs = torch.softmax(logits, dim=-1)

    # 2. 排序
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    cumsum_probs = torch.cumsum(sorted_probs, dim=-1)

    # 3. 构造掩码：保留累计概率首次超过 top-p 的那一位
    mask = cumsum_probs > top_p
    mask_shift = torch.zeros_like(mask)
    mask_shift[:, 1:] = mask[:, :-1]  # 右移一位，保留触发阈值的那个专家
    mask = mask_shift.bool()

    # 4. 将掩码应用到排序后的概率，再 scatter 回原顺序
    sorted_probs = torch.where(mask, 0.0, sorted_probs)
    batch_arange = torch.arange(logits.size(0), device=logits.device).unsqueeze(1).expand_as(sorted_idx)
    out_probs = torch.zeros_like(probs)
    out_probs[batch_arange, sorted_idx] = sorted_probs

    # 5. 重新归一化（避免除 0）
    norm = out_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    out_probs = out_probs / norm


    # 7. 返回与 logits 同形的张量
    indices_out = torch.arange(logits.size(1), device=logits.device).unsqueeze(0).expand_as(out_probs)
    return out_probs, indices_out

def switch_load_balancing_loss_func(
    probs: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    topk: int,
    moe_aux_loss_coeff: float,
    sequence_partition_group=None,
):
    """Calculate the auxiliary loss for load balancing.
    Refer to the Switch Transformer paper (https://arxiv.org/abs/2101.03961) for details.

    Args:
        probs (torch.Tensor): Softmax probabilities output by the router for each token.
                              Shape in [num_tokens, num_experts].
        tokens_per_expert (torch.Tensor): Number of tokens assigned to each expert.
                                          Shape in [num_experts]
        topk (int): The number of experts selected for each token.
        moe_aux_loss_coeff (float): The coefficient for the auxiliary loss.
        sequence_partition_group (optional): The parallel group over which the sequence is
                                             partitioned. If None, no partitioning is applied.
                                             Defaults to None.

    Returns:
        torch.Tensor: The auxiliary loss for load balancing.
    """
    num_sub_sequence = 1

    # If the sequence is partitioned by certain parallelism strategies like Sequence Parallelism
    # or Context Parallelism, compute the gradient of the auxiliary loss with respect to the full
    # sequence.
    if sequence_partition_group is not None:
        # We can keep `aggregated_probs_per_expert` local since we don't need the gradient for
        # `tokens_per_expert`, saving one allreduce operation for `aggregated_probs_per_expert`.
        num_sub_sequence = torch.distributed.get_world_size(sequence_partition_group)
        torch.distributed.all_reduce(tokens_per_expert, group=sequence_partition_group)

    num_tokens = probs.shape[0] * num_sub_sequence
    num_experts = probs.shape[1]

    # The formula of aux_loss: aux_loss = sum((probs_per_expert/num_tokens) *
    # (tokens_per_expert/(num_tokens*topk))) * num_experts * moe_aux_loss_coeff.
    # This can be simplified to fuse the division and multiplication operations.
    aggregated_probs_per_expert = probs.sum(dim=0)
    aux_loss = torch.sum(aggregated_probs_per_expert * tokens_per_expert) * (
        num_experts * moe_aux_loss_coeff / (num_tokens * num_tokens * topk)
    )
    return aux_loss


def sequence_load_balancing_loss_func(
    probs: torch.Tensor,
    routing_map: torch.Tensor,
    batch_size: int,
    seq_length: int,
    topk: int,
    moe_aux_loss_coeff: float,
    sequence_partition_group=None,
):
    """
    Calculate the auxiliary loss in sequence-level by computing the loss for each individual sample.
    Refer to the DeepSeek-V2 huggingface repo
    (https://huggingface.co/deepseek-ai/DeepSeek-V2) for details.

    Args:
        probs (torch.Tensor): Softmax probabilities output by the router for each token.
                              Shape in [num_tokens, num_experts].
        routing_map (torch.Tensor): Mapping of tokens to experts assignment.
                                    Shape in [num_tokens, num_experts].
        batch_size (int): Batch size to process.
        seq_length (int): Sequence length to process.
        topk (int): Number of experts to route to for each token.
        moe_aux_loss_coeff (float): Scaling coefficient for the auxiliary loss.
        sequence_partition_group (optional): The parallel group over which the sequence is
                                             partitioned. If None, no partitioning is applied.
                                             Defaults to None.

    Returns:
        torch.Tensor: The sequence auxiliary loss for load balancing.
    """
    num_sub_sequence = 1
    num_experts = probs.shape[1]

    probs_for_aux_loss = probs.view(seq_length, batch_size, -1)
    routing_map = routing_map.view(seq_length, batch_size, -1)

    # If the sequence is partitioned by certain parallelism strategies like Sequence Parallelism
    # or Context Parallelism, compute the gradient of the auxiliary loss with respect to the full
    # sequence.
    if sequence_partition_group is not None:
        num_sub_sequence = torch.distributed.get_world_size(sequence_partition_group)
        seq_length *= num_sub_sequence
        probs_for_aux_loss = gather_from_sequence_parallel_region(
            probs_for_aux_loss, group=sequence_partition_group
        )

    cost_coeff = routing_map.sum(dim=0, dtype=torch.float).div_(seq_length * topk / num_experts)
    seq_aux_loss = (cost_coeff * probs_for_aux_loss.mean(dim=0)).sum(dim=1).mean()
    seq_aux_loss *= moe_aux_loss_coeff

    return seq_aux_loss


def z_loss_func(logits, z_loss_coeff):
    """Encourages the router's logits to remain small to enhance stability.
    Please refer to the ST-MoE paper (https://arxiv.org/pdf/2202.08906.pdf) for details.

    Args:
        logits (torch.Tensor): The logits of the router.

    Returns:
        torch.Tensor: The logits after applying the z-loss.
    """

    z_loss = torch.mean(torch.square(torch.logsumexp(logits, dim=-1))) * z_loss_coeff
    return z_loss


def sinkhorn(cost: torch.Tensor, tol: float = 0.0001):
    """Sinkhorn based MoE routing function"""
    cost = torch.exp(cost)
    d0 = torch.ones(cost.size(0), device=cost.device, dtype=cost.dtype)
    d1 = torch.ones(cost.size(1), device=cost.device, dtype=cost.dtype)

    eps = 0.00000001
    error = 1e9
    d1_old = d1
    while error > tol:
        d0 = (1 / d0.size(0)) * 1 / (torch.sum(d1 * cost, 1) + eps)
        d1 = (1 / d1.size(0)) * 1 / (torch.sum(d0.unsqueeze(1) * cost, 0) + eps)
        error = torch.mean(torch.abs(d1_old - d1))
        d1_old = d1
    return d1 * cost * d0.unsqueeze(1)


def get_capacity(num_tokens: int, num_experts: int, capacity_factor: float, min_capacity=None):
    """
    Calculate the capacity of each expert.

    Args:
        num_tokens (int): num of the input tokens.
        num_experts (int): num of the experts.
        capacity_factor (float): Capacity factor.
        min_capacity (int, optional): Minimum capacity. Defaults to None.

    Returns:
        Tensor: Capacity of each expert.
    """
    capacity = math.ceil((num_tokens / num_experts) * capacity_factor)
    if min_capacity is not None and capacity < min_capacity:
        capacity = min_capacity
    return capacity


class MoEAuxLossAutoScaler(torch.autograd.Function):
    """An AutoScaler that triggers the backward pass and scales the grad for auxiliary loss."""

    main_loss_backward_scale: torch.Tensor = torch.tensor(1.0)

    @staticmethod
    def forward(ctx, output: torch.Tensor, aux_loss: torch.Tensor):
        """Preserve the aux_loss by storing it in the context to avoid garbage collection.

        Args:
            output (torch.Tensor): The output tensor.
            aux_loss (torch.Tensor): The auxiliary loss tensor.

        Returns:
            torch.Tensor: The output tensor.
        """
        ctx.save_for_backward(aux_loss)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """Compute and scale the gradient for auxiliary loss..

        Args:
            grad_output (torch.Tensor): The gradient of the output.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: The gradient of the output, scaled auxiliary loss
                                               gradient.
        """
        (aux_loss,) = ctx.saved_tensors
        aux_loss_backward_scale = MoEAuxLossAutoScaler.main_loss_backward_scale
        scaled_aux_loss_grad = torch.ones_like(aux_loss) * aux_loss_backward_scale
        return grad_output, scaled_aux_loss_grad

    @staticmethod
    def set_loss_scale(scale: torch.Tensor):
        """set the scale of the aux loss.

        Args:
            scale (torch.Tensor): The scale value to set. Please ensure that the scale passed in
                                  matches the scale of the main_loss.
        """
        MoEAuxLossAutoScaler.main_loss_backward_scale = scale


def permute(
    tokens,
    routing_map,
    num_out_tokens: Optional[int] = None,
    fused: bool = False,
    drop_and_pad: bool = False,
):
    """Permute the tokens and probs based on the mask.
    Tokens with the same designated expert will be grouped together.
    The shape of mask is [tokens, num_experts], it indicates which experts were selected
    by each token.

    When drop_and_pad=True, in routing_map, the number of non-zeros in each column equals to
    expert capacity. This function exploits this feature to use ops that support cuda graph.

    Args:
        tokens (torch.Tensor): The input token tensor, [num_tokens, hidden].
        routing_map (torch.Tensor): The sparse token to expert mapping, [num_tokens, num_experts].
        num_out_tokens (int, optional): The number of output tokens. If None, it's set to
                                        the number of input tokens.
        fused (bool, optional): Whether use the fused permute function.
        drop_and_pad (bool, optional): Whether or not the token dispatcher uses token-drop
                                       and pads the number of tokens to the expert capacity.
                                       If set to true, routing_map has a fixed number of non-zeros
                                       in each column.
    """
    if fused:
        if not HAVE_TE or fused_permute is None:
            raise ValueError("fused_permute is not available. Please install TE >= 2.1.0.")
        return fused_permute(tokens, routing_map, num_out_tokens)

    num_tokens, hidden = tokens.shape
    num_experts = routing_map.shape[1]
    if drop_and_pad and not (num_out_tokens is None):
        capacity = num_out_tokens // num_experts
        assert not routing_map.requires_grad
        # mask [num_tokens, num_experts] -> [num_experts, num_tokens]
        routing_map = routing_map.to(dtype=torch.int8).T.contiguous()
        # use argsort to put indices of all non-zeros in the beginning of list
        # and keep the first `capacity` number of indices
        sorted_indices = routing_map.argsort(dim=-1, descending=True, stable=True)[
            :, :capacity
        ].contiguous()
        # flatten from [num_experts, capacity] to 1D
        sorted_indices = sorted_indices.view(-1)
    else:
        # mask [num_tokens, num_experts] -> [num_experts, num_tokens]
        routing_map = routing_map.bool().T.contiguous()

        # Create a dense expert-to-token mapping from the sparse token-to-expert mapping
        token_indices = (
            torch.arange(num_tokens, device=routing_map.device).unsqueeze(0).expand(num_experts, -1)
        )
        sorted_indices = token_indices.masked_select(routing_map)

    # use the mapping to permute the tokens
    permuted_input = tokens.index_select(0, sorted_indices)

    return permuted_input, sorted_indices


def unpermute(
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    restore_shape: torch.Size,
    probs: torch.Tensor = None,
    routing_map: torch.Tensor = None,
    fused: bool = False,
    drop_and_pad: bool = False,
):
    """
    Restore the original order of tokens after permutation. If probs are provided, it
    will also apply them to the tokens before restoring the order.

    When drop_and_pad=True, the tensors will have the following properties:
      - In routing_map, the number of non-zeros in each column equals to expert capacity
      - The size of sorted_indices equals to num_experts * capacity, each split of `capacity`
        contains the indices of tokens routed to an expert.
    This function exploits these features to use ops that support cuda graph.

    Args:
        permuted_tokens (torch.Tensor): The permuted token tensor.
        sorted_indices (torch.Tensor): The indices used to sort the tokens.
        restore_shape (torch.Size): The shape of the unpermuted tensor.
        probs (torch.Tensor, optional): The unpermuted probs tensor,
        routing_map (torch.Tensor, optional): Token to expert mapping, shape
            [num_tokens, num_experts].
        fused (bool, optional): Whether use the fused unpermute function.
        drop_and_pad (bool, optional): Whether or not the token dispatcher uses token-drop
                                       and pads the number of tokens to the expert capacity.

    Returns:
        torch.Tensor: The tokens restored to their original order.
    """
    if fused:
        if not HAVE_TE or fused_unpermute is None:
            raise ValueError("fused_unpermute is not available. Please install TE >= 2.1.0.")
        return fused_unpermute(permuted_tokens, sorted_indices, probs, restore_shape)

    _, hidden = restore_shape

    if probs is not None:
        assert routing_map is not None, "Mask must be provided to permute the probs."
        if drop_and_pad:
            num_experts = routing_map.size(1)
            num_permuted_tokens = sorted_indices.size(0)
            capacity = num_permuted_tokens // num_experts
            num_unpermuted_tokens = probs.size(0)

            # [num_unpermuted_tokens, num_experts] -> num_experts * num_unpermuted_tokens
            probs_T_1D = probs.T.contiguous().view(-1)

            # get 1D indices of the probs selected by routing_map
            indices_dim0 = torch.arange(num_experts, device=routing_map.device).unsqueeze(-1)
            indices_dim1 = sorted_indices.view(num_experts, capacity)
            indices_1D = (indices_dim0 * num_unpermuted_tokens + indices_dim1).view(-1)

            # get probs from indices
            permuted_probs = probs_T_1D.index_select(0, indices_1D)
        else:
            permuted_probs = probs.T.contiguous().masked_select(routing_map.T.contiguous())
        permuted_tokens = (permuted_tokens * permuted_probs.unsqueeze(-1)).to(dtype=permuted_tokens.dtype)
        # print("### permuted_tokens unpermute output dtype: {}".format(permuted_tokens.dtype))
    # Create an output tensor filled with zeros
    output_tokens = torch.zeros(
        restore_shape, device=permuted_tokens.device, dtype=permuted_tokens.dtype
    )
    # Scatter add the permuted_input back to the original positions
    output_tokens.scatter_add_(0, sorted_indices.unsqueeze(1).expand(-1, hidden), permuted_tokens)
    return output_tokens


def sort_chunks_by_idxs(
    input: torch.Tensor, split_sizes: torch.Tensor, sorted_idxs: torch.Tensor, fused: bool = False
):
    """Split and sort the input tensor based on the split_sizes and sorted indices."""
    if fused:
        if not HAVE_TE or fused_sort_chunks_by_index is None:
            raise ValueError(
                "fused_sort_chunks_by_index is not available. Please install TE >= 2.1.0."
            )
        return fused_sort_chunks_by_index(input, split_sizes, sorted_idxs)

    input = torch.split(input, split_sizes.tolist(), dim=0)
    output = torch.cat([input[i] for i in sorted_idxs.tolist()], dim=0)
    return output


def group_limited_topk(
    scores: torch.Tensor,
    topk: int,
    num_tokens: int,
    num_experts: int,
    num_groups: int,
    group_topk: int,
):
    """Perform top-k routing on a subset of expert groups.

    When using group-limited routing:
    1. Experts are divided into 'moe_router_num_groups' equal-sized groups
    2. For each token, 'moe_router_group_topk' groups are selected based on routing scores
       (specifically, the sum of top-2 expert scores within each group)
    3. From these selected groups, 'moe_router_topk' individual experts are chosen

    Two common use cases:
    - Device-limited routing: Set 'moe_router_num_groups' equal to expert parallel size (EP)
      to limit each token to experts on a subset of devices
      (See DeepSeek-V2: https://arxiv.org/pdf/2405.04434)

    - Node-limited routing: Set 'moe_router_num_groups' equal to number of nodes in EP group
      to limit each token to experts on a subset of nodes
      (See DeepSeek-V3: https://arxiv.org/pdf/2412.19437)

    Args:
        scores (torch.Tensor): Softmax scores generated by the router.
        topk (int): The number of experts to select for each token.
        num_tokens (int): The number of tokens.
        num_experts (int): The number of experts.
        num_groups (int): Number of groups for routed experts.
        group_topk (int): Number of groups selected for each token.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Probs and indices tensor.
    """
    # Organize the experts into groups
    group_scores = scores.view(num_tokens, num_groups, -1).topk(2, dim=-1)[0].sum(dim=-1)
    group_idx = torch.topk(group_scores, k=group_topk, dim=-1, sorted=False)[1]
    group_mask = torch.zeros_like(group_scores)
    group_mask.scatter_(1, group_idx, 1)

    # Mask the experts based on selection groups
    score_mask = (
        group_mask.unsqueeze(-1)
        .expand(num_tokens, num_groups, num_experts // num_groups)
        .reshape(num_tokens, -1)
    )

    masked_scores = scores.masked_fill(~score_mask.bool(), float('-inf'))
    probs, top_indices = torch.topk(masked_scores, k=topk, dim=-1)

    return probs, top_indices


def topk_softmax_with_capacity(
    logits: torch.Tensor,
    topk: int,
    capacity_factor: Optional[float] = None,
    pad_to_capacity: bool = False,
    drop_policy: str = "probs",
    use_pre_softmax: bool = False,
    num_groups: Optional[int] = None,
    group_topk: Optional[int] = None,
    scaling_factor: Optional[float] = None,
    deterministic_mode: bool = False,
    score_function: str = "softmax",
    expert_bias: Optional[torch.Tensor] = None,
    use_top_p: bool = False,
    top_p_threshold: float = 0.9,
    temperature: float = 1.0,
):
    """Apply capacity and padding to the top-k selection.
    Args:
        logits (torch.Tensor): Logits tensor.
        topk (int): The number of experts to select for each token.
        capacity_factor (float): The capacity factor of each expert. Will drop tokens if the number
                               of tokens exceeds the capacity.
        pad_to_capacity (bool): Whether to need padding in token drop mode.
        drop_policy (str): The policy to drop tokens. Can be either "prob" or "position".
                           If "prob", the tokens with the lowest probabilities will be dropped.
                           If "position", tokens at the end of each batch will be dropped.
        use_pre_softmax (bool): Whether to apply softmax before top-k selection.
        num_groups (int): Number of groups for routed experts.
        group_topk (int): Number of selected groups for each token.
        scaling_factor (float): Scaling factor of routing score in top-k selection.
        deterministic_mode (bool): Deprecated.
        score_function (str): The score function to use. Can be either "softmax" or "sigmoid".
        expert_bias (torch.Tensor): The bias added to logits for expert routing.

    Returns:
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            - routing_probs (torch.Tensor): A tensor of shape [num_tokens, num_experts] containing
              the routing probabilities for each token to each expert.
            - routing_map (torch.Tensor): A mask tensor of shape [num_tokens, num_experts]
              indicating which experts were selected for each token. True values represent
              the selected experts.
            - tokens_per_expert (torch.Tensor): A tensor of shape [num_experts] containing
              the number of local tokens assigned to each expert before dropping and padding.
    """
    assert logits.dim() == 2, f"Expected 2D logits [num_tokens, num_experts], got {logits.dim()}."
    num_tokens, num_experts = logits.shape


    # ---------- 工具函数 ----------
    def compute_topk(scores, topk, num_groups=None, group_topk=None):
        if group_topk:
            return group_limited_topk(
                scores=scores,
                topk=topk,
                num_tokens=num_tokens,
                num_experts=num_experts,
                num_groups=num_groups,
                group_topk=group_topk,
            )
        else:
            return torch.topk(scores, k=topk, dim=1)

    def compute_top_p(scores, top_p_threshold, temperature):
        return top_p_sampling_batched_all_sequence(scores, top_p_threshold, temperature)

    # ---------- Top-p 分支 ----------
    if use_top_p:
        if score_function == "softmax":
            if use_pre_softmax:
                scores = torch.softmax(logits, dim=-1, dtype=torch.float32).type_as(logits)
                probs, top_indices = compute_top_p(scores, top_p_threshold, temperature)
            else:
                probs, top_indices = compute_top_p(logits, top_p_threshold, temperature)
        elif score_function == "sigmoid":
            scores = torch.sigmoid(logits)
            if expert_bias is not None:
                scores_for_routing = scores + expert_bias
                probs, top_indices = compute_top_p(scores_for_routing, top_p_threshold, temperature)
            else:
                probs, top_indices = compute_top_p(scores, top_p_threshold, temperature)
        else:
            raise ValueError(f"Invalid score_function: {score_function}")

        if scaling_factor:
            probs = probs * scaling_factor

        # 过滤负数 / 越界索引
        valid_idx_mask = (top_indices >= 0) & (top_indices < num_experts)
        non_zero_mask = (probs > 0) & valid_idx_mask

        topk_masked_gates = torch.zeros_like(logits)
        topk_map = torch.zeros_like(logits, dtype=torch.bool)

        if non_zero_mask.any():
            non_zero_probs = probs[non_zero_mask]
            non_zero_indices = top_indices[non_zero_mask]
            non_zero_token_indices = (
                torch.arange(num_tokens, device=logits.device)
                .unsqueeze(1)
                .expand_as(probs)[non_zero_mask]
            )

            topk_masked_gates[non_zero_token_indices, non_zero_indices] = non_zero_probs
            topk_map[non_zero_token_indices, non_zero_indices] = True

        tokens_per_expert = topk_map.sum(dim=0)

        from megatron.training import print_rank_0
        if torch.rand(1) < 0.001:
            print_rank_0(f"DEBUG: topk_softmax_with_capacity - tokens_per_expert: {tokens_per_expert}")

        # ---------- Top-p + capacity ----------
        if capacity_factor is None:
            return topk_masked_gates, topk_map, tokens_per_expert
        else:
            expert_capacity = get_capacity(
                num_tokens=num_tokens, num_experts=num_experts, capacity_factor=capacity_factor
            )

            if drop_policy == "probs":
                _, capacity_indices = torch.topk(
                    topk_masked_gates, k=expert_capacity, dim=0, sorted=False
                )
                capacity_mask = torch.zeros_like(logits).scatter_(0, capacity_indices, 1).bool()
            elif drop_policy == "position":
                _, capacity_indices = torch.topk(
                    topk_map.int(), k=expert_capacity, dim=0, sorted=False
                )
                capacity_mask = torch.zeros_like(logits).scatter_(0, capacity_indices, 1).bool()
            else:
                raise ValueError(f"Invalid drop_policy: {drop_policy}")

            if pad_to_capacity:
                final_map = capacity_mask
                final_probs = topk_masked_gates * final_map
            else:
                final_map = torch.logical_and(topk_map, capacity_mask)
                final_probs = topk_masked_gates * final_map

            return final_probs, final_map, tokens_per_expert

    else:
        # Original top-k logic
        if score_function == "softmax":
            if use_pre_softmax:
                scores = torch.softmax(logits, dim=-1, dtype=torch.float32).type_as(logits)
                probs, top_indices = compute_topk(scores, topk, num_groups, group_topk)
            else:
                scores, top_indices = compute_topk(logits, topk, num_groups, group_topk)
                probs = torch.softmax(scores, dim=-1, dtype=torch.float32).type_as(logits)
        elif score_function == "sigmoid":
            scores = torch.sigmoid(logits)
            if expert_bias is not None:
                scores_for_routing = scores + expert_bias
                _, top_indices = compute_topk(scores_for_routing, topk, num_groups, group_topk)
                scores = torch.gather(scores, dim=1, index=top_indices).type_as(logits)
            else:
                scores, top_indices = compute_topk(scores, topk, num_groups, group_topk)
            probs = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20) if topk > 1 else scores
        else:
            raise ValueError(f"Invalid score_function: {score_function}")

        if scaling_factor:
            probs = probs * scaling_factor

        # TODO Try using element-wise operations instead of scatter?
        # Add safety check for top_indices
        if torch.any(top_indices < 0):
            print(f"WARNING: top_indices contains negative values, min: {top_indices.min().item()}")
            # Replace negative indices with 0
            top_indices = torch.clamp(top_indices, min=0)
        
        topk_masked_gates = torch.zeros_like(logits).scatter(1, top_indices, probs)
        topk_map = torch.zeros_like(logits).int().scatter(1, top_indices, 1).bool()
        tokens_per_expert = topk_map.sum(dim=0)

        if capacity_factor is None:
            # TopK without capacity
            return topk_masked_gates, topk_map, tokens_per_expert
        else:
            # TopK with capacity
            expert_capacity = get_capacity(
                num_tokens=num_tokens * topk, num_experts=num_experts, capacity_factor=capacity_factor
            )

            # Maskout exceeded tokens
            if drop_policy == "probs":
                _, capacity_indices = torch.topk(
                    topk_masked_gates, k=expert_capacity, dim=0, sorted=False
                )
                capacity_mask = torch.zeros_like(logits).scatter(0, capacity_indices, 1).bool()
            elif drop_policy == "position":
                _, capacity_indices = torch.topk(topk_map.int(), k=expert_capacity, dim=0, sorted=False)
                capacity_mask = torch.zeros_like(logits).scatter(0, capacity_indices, 1).bool()
            else:
                raise ValueError(f"Invalid drop_policy: {drop_policy}")

            if pad_to_capacity:
                final_map = capacity_mask
                final_probs = topk_masked_gates * final_map
            else:
                # Get exceed mask and maskout exceeded probs and indices
                final_map = torch.logical_and(topk_map, capacity_mask)
                final_probs = topk_masked_gates * final_map
            return final_probs, final_map, tokens_per_expert


def topk_with_shared_experts(
    logits: torch.Tensor,
    topk: int,
    shared_experts_num: int,
    capacity_factor: Optional[float] = None,
    pad_to_capacity: bool = False,
    drop_policy: str = "probs",
    use_pre_softmax: bool = False,
    num_groups: Optional[int] = None,
    group_topk: Optional[int] = None,
    scaling_factor: Optional[float] = None,
    deterministic_mode: bool = False,
    score_function: str = "softmax",
    expert_bias: Optional[torch.Tensor] = None,
    use_top_p: bool = False,
    top_p_threshold: float = 0.9,
    temperature: float = 1.0,
):
    """Apply capacity and padding to the top-k selection.
    Args:
        logits (torch.Tensor): Logits tensor(special experts probs and shared experts probs).
        topk (int): The number of experts to select for each token.
        capacity_factor (float): The capacity factor of each expert. Will drop tokens if the number
                               of tokens exceeds the capacity.
        pad_to_capacity (bool): Whether to need padding in token drop mode.
        drop_policy (str): The policy to drop tokens. Can be either "prob" or "position".
                           If "prob", the tokens with the lowest probabilities will be dropped.
                           If "position", tokens at the end of each batch will be dropped.
        use_pre_softmax (bool): Whether to apply softmax before top-k selection.
        num_groups (int): Number of groups for routed experts.
        group_topk (int): Number of selected groups for each token.
        scaling_factor (float): Scaling factor of routing score in top-k selection.
        deterministic_mode (bool): Deprecated.
        score_function (str): The score function to use. Can be either "softmax" or "sigmoid".
        expert_bias (torch.Tensor): The bias added to logits for expert routing.

    Returns:
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            - routing_probs (torch.Tensor): A tensor of shape [num_tokens, num_experts] containing
              the routing probabilities for each token to each expert.
            - routing_map (torch.Tensor): A mask tensor of shape [num_tokens, num_experts]
              indicating which experts were selected for each token. True values represent
              the selected experts.
            - tokens_per_expert (torch.Tensor): A tensor of shape [num_experts] containing
              the number of local tokens assigned to each expert before dropping and padding.
    """
    assert logits.dim() == 2, f"Expected 2D logits [num_tokens, num_experts], got {logits.dim()}."
    experts_logits, shared_logits = torch.tensor_split(logits, (shared_experts_num-1,), dim=1)
    num_tokens, num_experts = experts_logits.shape

    def compute_topk(scores, topk, num_groups=None, group_topk=None):
        if group_topk:
            return group_limited_topk(
                scores=scores,
                topk=topk,
                num_tokens=num_tokens,
                num_experts=num_experts,
                num_groups=num_groups,
                group_topk=group_topk,
            )
        else:
            return torch.topk(scores, k=topk, dim=1)
    
    def compute_top_p(scores, top_p_threshold, temperature):
        """Apply top-p sampling to select experts"""
        return top_p_sampling_batched_all_sequence(scores, top_p_threshold, temperature)

    if use_top_p:
        # Use top-p sampling instead of top-k
        if score_function == "softmax":
            scores, top_indices = compute_top_p(experts_logits, top_p_threshold, temperature)
            # scores already contains softmax probabilities, so we need to handle shared_logits separately
            shared_probs = torch.softmax(shared_logits, dim=-1, dtype=torch.float32).type_as(logits)
            probs = torch.cat((scores, shared_probs), dim=-1)
        elif score_function == "sigmoid":
            scores, top_indices = compute_top_p(experts_logits, top_p_threshold, temperature)
            shared_probs = torch.sigmoid(shared_logits).type_as(logits)
            probs = torch.cat((scores, shared_probs), dim=-1)
        else:
            raise ValueError(f"Invalid score_function: {score_function}")
    else:
        # Original top-k logic
        if score_function == "softmax":
            scores, top_indices = compute_topk(experts_logits, topk, num_groups, group_topk)
            probs = torch.softmax(torch.cat((scores, shared_logits), dim=-1), dim=-1, dtype=torch.float32).type_as(logits)
        elif score_function == "sigmoid":
            scores, top_indices = compute_topk(experts_logits, topk, num_groups, group_topk)
            probs = torch.sigmoid(torch.cat((scores, shared_logits), dim=-1)).type_as(logits)
        else:
            raise ValueError(f"Invalid score_function: {score_function}")

    if scaling_factor:
        probs = probs * scaling_factor

    experts_probs, shared_probs = torch.tensor_split(probs, (topk,), dim=-1)
    # TODO Try using element-wise operations instead of scatter?
    # Add safety check for top_indices
    if torch.any(top_indices < 0):
        print(f"WARNING: top_indices contains negative values in shared experts, min: {top_indices.min().item()}")
        # Replace negative indices with 0
        top_indices = torch.clamp(top_indices, min=0)
    
    topk_masked_gates = torch.zeros_like(experts_logits).scatter(1, top_indices, experts_probs)
    topk_map = torch.zeros_like(experts_logits).int().scatter(1, top_indices, 1).bool()
    tokens_per_expert = topk_map.sum(dim=0)
    # topk_masked_gates = torch.zeros_like(logits).scatter(1, top_indices, probs)
    # topk_map = torch.zeros_like(logits).int().scatter(1, top_indices, 1).bool()
    # tokens_per_expert = topk_map.sum(dim=0)


    return topk_masked_gates, topk_map, tokens_per_expert, shared_probs


def save_to_aux_losses_tracker(
    name: str,
    loss: torch.Tensor,
    layer_number: int,
    num_layers: int,
    reduce_group: torch.distributed.ProcessGroup = None,
    avg_group: torch.distributed.ProcessGroup = None,
    max_group: torch.distributed.ProcessGroup = None,
):
    """Save the auxiliary loss for logging.
    Args:
        name (str): The name of the loss.
        loss (torch.Tensor): The loss tensor.
        layer_number (int): Layer index of the loss.
        num_layers (int): The number of total layers.
        reduce_group (torch.distributed.ProcessGroup): The group for reducing the loss.
        mean_group (torch.distributed.ProcessGroup): The group for averaging the loss.
    """
    # Skip aux loss logging if layer_number is None.
    if layer_number is None:
        return

    tracker = parallel_state.get_moe_layer_wise_logging_tracker()
    if name not in tracker:
        tracker[name] = {}
        tracker[name]["values"] = torch.zeros(num_layers, device=loss.device)
    
    # 对于平均值类型的指标（如 avg_experts_per_token），不应该累积，而是直接赋值
    # 对于累积类型的指标（如 loss），应该累积
    if "avg_" in name or "rate" in name or "ratio" in name or "diversity" in name or "confidence" in name or "entropy" in name or "consistency" in name:
        tracker[name]["values"][layer_number - 1] = loss.detach()  # 直接赋值
    else:
        tracker[name]["values"][layer_number - 1] += loss.detach()  # 累积
    
    tracker[name]["reduce_group"] = reduce_group
    tracker[name]["avg_group"] = avg_group
    tracker[name]["max_group"] = max_group


def clear_aux_losses_tracker():
    """Clear the auxiliary losses."""
    tracker = parallel_state.get_moe_layer_wise_logging_tracker()
    for name in tracker:
        tracker[name]["values"].zero_()
        tracker[name]["reduce_group"] = None
        tracker[name]["avg_group"] = None
        tracker[name]["max_group"] = None


def reduce_aux_losses_tracker_across_ranks():
    """Collect and reduce the auxiliary losses across ranks."""
    tracker = parallel_state.get_moe_layer_wise_logging_tracker()
    # print("### reduce_aux_losses_tracker_across_ranks: {}\n".format(tracker))
    for name in tracker:
        values = tracker[name]["values"]
        # Collect aux losses across PP.
        # print("### reduce_aux_losses_tracker_across_ranks name: {}\nvalues: {}\n".format(name, values))
        # print("### parallel_state.get_pipeline_model_parallel_group: {}\n".format(parallel_state.get_pipeline_model_parallel_group()))
        torch.distributed.all_reduce(
            values, group=parallel_state.get_pipeline_model_parallel_group()
        )
        # Reduce aux losses across ranks.
        if tracker[name].get('reduce_group') is not None:
            torch.distributed.all_reduce(values, group=tracker[name].get('reduce_group'))
        if tracker[name].get('avg_group') is not None:
            torch.distributed.all_reduce(
                values, group=tracker[name]['avg_group'], op=torch.distributed.ReduceOp.AVG
            )
        if tracker[name].get('max_group') is not None:
            torch.distributed.all_reduce(
                values, group=tracker[name]['max_group'], op=torch.distributed.ReduceOp.MAX
            )


def track_moe_metrics(
    loss_scale, iteration, writer, wandb_writer=None, total_loss_dict=None, per_layer_logging=False
):
    """Track the MoE metrics for logging."""
    # Aux loss logging
    reduce_aux_losses_tracker_across_ranks()
    tracker = parallel_state.get_moe_layer_wise_logging_tracker()
    
    # 添加调试信息
    from megatron.training import print_rank_0
    # print_rank_0(f"DEBUG: track_moe_metrics - writer is None: {writer is None}")
    # print_rank_0(f"DEBUG: track_moe_metrics - tracker keys: {list(tracker.keys())}")
    
    if writer is not None:
        aux_losses = {k: v['values'].float() * loss_scale for k, v in tracker.items()}
        #print_rank_0(f"DEBUG: track_moe_metrics - aux_losses keys: {list(aux_losses.keys())}")
        for name, loss_list in aux_losses.items():
            mean_value = loss_list.mean()
            #print_rank_0(f"DEBUG: track_moe_metrics - {name}: {mean_value.item():.6f}")
            if total_loss_dict is not None:
                if name not in total_loss_dict:
                    total_loss_dict[name] = mean_value
                else:
                    total_loss_dict[name] += mean_value
    else:

        #print_rank_0(f"DEBUG: track_moe_metrics - writer is None, but processing total_loss_dict")
        for name, v in tracker.items():
            mean_value = v['values'].float().mean()
           # print_rank_0(f"DEBUG: track_moe_metrics - {name}: {mean_value.item():.6f}")
            if total_loss_dict is not None:
                if name not in total_loss_dict:
                    total_loss_dict[name] = mean_value
                else:
                    total_loss_dict[name] += mean_value

            # currently when using add_scalars,
            # torch.utils.add_scalars makes each timer its own run, which
            # polutes the runs list, so we just add each as a scalar
            if writer is not None:
                writer.add_scalar(name, mean_value, iteration)
                if per_layer_logging:
                    for i, loss in enumerate(v['values'].tolist()):
                        writer.add_scalar(f"moe/{name}_layer_{i}", loss, iteration)

            # W&B logging lacks support for logging multiple scalars simultaneously.
            # As a workaround, we log each scalar individually first, then we can create
            # a custom panel to manually group them to a single plot.
            if wandb_writer:
                wandb_writer.log({f"{name}": mean_value}, iteration)
                if per_layer_logging:
                    wandb_writer.log(
                        {
                            f"moe/{name}_layer_{i}": loss
                            for i, loss in enumerate(v['values'].tolist())
                        },
                        iteration,
                    )

    clear_aux_losses_tracker()








def get_updated_expert_bias(tokens_per_expert, expert_bias, expert_bias_update_rate):
    """Update expert bias for biased expert routing. See https://arxiv.org/abs/2408.15664v1#

    Args:
        tokens_per_expert (torch.Tensor): The number of tokens assigned to each expert.
        expert_bias (torch.Tensor): The bias for each expert.
        expert_bias_udpate_rate (float): The update rate for the expert bias.
    """
    with torch.no_grad():
        # All Reduce Across TPxCPxDP group
        torch.distributed.all_reduce(
            tokens_per_expert,
            group=parallel_state.get_tensor_and_data_parallel_group(with_context_parallel=True),
        )
        average_tokens = tokens_per_expert.sum(dim=-1, keepdim=True) / tokens_per_expert.shape[-1]
        offset = average_tokens - tokens_per_expert
        updated_expert_bias = expert_bias + torch.sign(offset) * expert_bias_update_rate
        return updated_expert_bias
        
def save_moe_activation_metrics(
    layer_number: int,
    num_layers: int,
    tokens_per_expert: torch.Tensor,    # [num_experts] 当前层的每个专家获得的token数
    routing_probs: torch.Tensor,    # [num_tokens, num_experts] 概率
    num_experts: int,
    routing_map: torch.Tensor = None,    # [num_tokens, num_experts] 路由映射
    sequence_partition_group=None,
):
    if layer_number is None:
        return 
    
    # 添加调试信息
    from megatron.training import print_rank_0
    if torch.rand(1) < 0.0005: 
        print_rank_0(f"DEBUG: save_moe_activation_metrics - routing_probs > 0 sum: {(routing_probs > 0).sum()}")
        print_rank_0(f"DEBUG: save_moe_activation_metrics - routing_probs sample: {routing_probs[0]}")
    
    # 每个 token 激活的专家数 - 针对Top-Any的修复
    if routing_map is not None:
        # 对于Top-Any，使用routing_map来计算实际激活的专家数
        experts_per_token = routing_map.sum(dim=1)  # [num_tokens]
    else:
        # 备用方案：基于 routing_probs > 0
        experts_per_token = (routing_probs > 0).sum(dim=1)  # [num_tokens]
    
    avg_experts_per_token = experts_per_token.float().mean()
    
    # if torch.rand(1) < 0.01:  # 1% 的概率打印调试信息
    #      print_rank_0(f"DEBUG: save_moe_activation_metrics - avg_experts_per_token: {avg_experts_per_token}")

    # 专家利用率统计（基于当前层的 tokens_per_expert）
    expert_utilization_std = tokens_per_expert.float().std()
    max_tokens = tokens_per_expert.float().max()
    min_tokens = tokens_per_expert.float().min()
    load_balance_ratio = min_tokens / (max_tokens + 1e-8)

    metrics = {
        "avg_experts_per_token": avg_experts_per_token,
        "expert_utilization_std": expert_utilization_std,
        "load_balance_ratio": load_balance_ratio,
        "max_tokens_per_expert": max_tokens,
        "min_tokens_per_expert": min_tokens,
    }

    for name, value in metrics.items():
        save_to_aux_losses_tracker(
            name=name,
            loss=value,
            layer_number=layer_number,
            num_layers=num_layers,
            avg_group=sequence_partition_group,
        )


def save_moe_routing_metrics(
    layer_number: int,
    num_layers: int,
    routing_probs: torch.Tensor,
    routing_map: torch.Tensor,
    sequence_partition_group=None,
):
    if layer_number is None:
        return

    mask = routing_probs > 0
    prob_masked = routing_probs * mask.float()

    routing_entropy = -(prob_masked * torch.log(prob_masked + 1e-8)).sum(dim=1).mean()
    routing_confidence = prob_masked.max(dim=1)[0].mean()

    # 修复：routing_diversity 应该基于 routing_probs > 0，而不是 routing_map
    routing_diversity = mask.sum(dim=1).float().mean()
    if routing_map.shape[0] > 1:
        routing_consistency = (routing_map[:-1] & routing_map[1:]).sum(dim=1).float().mean()
    else:
        routing_consistency = torch.tensor(0.0, device=routing_map.device)

    metrics = {
        "routing_entropy": routing_entropy,
        "routing_confidence": routing_confidence,
        "routing_diversity": routing_diversity,
        "routing_consistency": routing_consistency,
    }

    for name, value in metrics.items():
        save_to_aux_losses_tracker(
            name=name,
            loss=value,
            layer_number=layer_number,
            num_layers=num_layers,
            avg_group=sequence_partition_group,
        )



def save_moe_efficiency_metrics(
    layer_number: int,
    num_layers: int,
    num_tokens: int,
    num_experts: int,
    tokens_per_expert: torch.Tensor,
    routing_probs: torch.Tensor,
    routing_map: torch.Tensor = None,  # 添加routing_map参数
    sequence_partition_group=None,
):
    if layer_number is None:
        return

    total_prob = routing_probs.sum(dim=0).float()
    
    # 检查并处理NaN/Inf值
    if torch.isnan(total_prob).any() or torch.isinf(total_prob).any():
        print(f"Warning: Found NaN/Inf in total_prob: {total_prob}")
        total_prob = torch.where(torch.isnan(total_prob) | torch.isinf(total_prob), 
                                torch.zeros_like(total_prob), total_prob)
    
    if sequence_partition_group is not None and torch.distributed.is_initialized():
        torch.distributed.all_reduce(
            total_prob, op=torch.distributed.ReduceOp.SUM, group=sequence_partition_group
        )
        
        # 再次检查all_reduce后的结果
        if torch.isnan(total_prob).any() or torch.isinf(total_prob).any():
            print(f"Warning: Found NaN/Inf in total_prob after all_reduce: {total_prob}")
            total_prob = torch.where(torch.isnan(total_prob) | torch.isinf(total_prob), 
                                    torch.zeros_like(total_prob), total_prob)

    # 真正激活的专家数 - 针对Top-Any的修复算法
    if routing_map is not None:
        # 对于Top-Any，routing_map已经包含了实际的路由结果
        # 计算每个专家是否被至少一个token路由到
        expert_activation = routing_map.sum(dim=0) > 0  # [num_experts]
        active_expert_cnt = expert_activation.sum().float().clamp(min=1)
        
    else:
        # 备用方案：使用tokens_per_expert来判断
        active_expert_cnt = (tokens_per_expert > 0).sum().float().clamp(min=1)

    total_computed_tokens = tokens_per_expert.sum().float()
    if sequence_partition_group is not None and torch.distributed.is_initialized():
        torch.distributed.all_reduce(
            total_computed_tokens, op=torch.distributed.ReduceOp.SUM, group=sequence_partition_group
        )

    computation_efficiency = total_computed_tokens / (num_tokens * active_expert_cnt)
    expert_utilization = active_expert_cnt / num_experts
    active_tokens = tokens_per_expert[total_prob > 0].float()
    avg_load = active_tokens.mean()
    # 修复：当只有一个活跃专家时，负载不平衡为0
    if active_tokens.numel() <= 1:
        load_imbalance = torch.tensor(0.0, device=active_tokens.device)
    else:
        load_imbalance = active_tokens.std() / (avg_load + 1e-8)

    metrics = {
        "computation_efficiency": computation_efficiency,
        "expert_utilization": expert_utilization,
        "avg_load": avg_load,
        "load_imbalance": load_imbalance,
    }

    for name, value in metrics.items():
        save_to_aux_losses_tracker(
            name=name,
            loss=value,
            layer_number=layer_number,
            num_layers=num_layers,
            avg_group=sequence_partition_group,
        )