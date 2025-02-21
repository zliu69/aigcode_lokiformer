# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

from abc import ABC, abstractmethod

import torch

from megatron.core import parallel_state
from megatron.core.tensor_parallel import (
    gather_from_sequence_parallel_region,
    get_cuda_rng_tracker,
    get_data_parallel_rng_tracker_name,
)
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.moe.moe_utils import (
    MoEAuxLossAutoScaler,
    save_to_aux_losses_tracker,
    sinkhorn,
    switch_load_balancing_loss_func,
    topk_softmax_with_capacity,
    topk_sigmoid_with_capacity,
    z_loss_func,
)
from megatron.core.transformer.transformer_config import TransformerConfig
from typing import(
    Optional,
)

class Router(ABC, MegatronModule):
    """Base Router class"""

    def __init__(self, config: TransformerConfig, num_experts: Optional[int] = None) -> None:
        """
        Initialize the Router module.

        Args:
            config (TransformerConfig): Configuration object for the Transformer model.
        """
        super().__init__(config)
        self.config = config
        # print("### Router(ABC, MegatronModule) num_experts: {}\n".format(num_experts))
        self.num_experts = self.config.num_moe_experts if num_experts is None else num_experts
        # print("### Router(ABC, MegatronModule) self.num_experts: {}\n".format(self.num_experts))
        self.moe_aux_loss_func = None
        self.layer_number = None

        # Initialize the gate weights.
        self.weight = torch.nn.Parameter(
            torch.empty((self.num_experts, self.config.hidden_size), dtype=torch.float32)
        )
        if config.perform_initialization:
            if get_cuda_rng_tracker().is_initialized():
                with get_cuda_rng_tracker().fork(get_data_parallel_rng_tracker_name()):
                    config.init_method(self.weight)
        else:
            config.init_method(self.weight)
        self.weight.data = self.weight.data.to(dtype=config.params_dtype)
        setattr(self.weight, 'sequence_parallel', config.sequence_parallel)

    def gating(self, input: torch.Tensor):
        """Forward pass of the router gate.

        Args:
            input (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Logits tensor.
        """
        if self.weight.device.type == 'cpu':
            # move weights to GPU
            self.weight.data = self.weight.data.to(device=torch.cuda.current_device())
        logits = torch.nn.functional.linear(input, self.weight)
        return logits

    @abstractmethod
    def routing(self, logits: torch.Tensor):
        """Routing function.

        Args:
            logits (torch.Tensor): Logits tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Tuple of tensors representing max probs and the indices.
        """
        raise NotImplementedError("Routing function not implemented.")

    @abstractmethod
    def forward(self, input: torch.Tensor):
        """
        Forward pass of the router.

        Args:
            input (torch.Tensor): Input tensor.
        """
        raise NotImplementedError("Forward function not implemented.")

    def set_layer_number(self, layer_number: int):
        """Set the layer number for the router."""
        self.layer_number = layer_number


class TopKRouter(Router):
    """Route each token to the top-k experts."""

    def __init__(self, config: TransformerConfig) -> None:
        """Initialize the zero token dropping router.

        Args:
            config (TransformerConfig): The configuration for the transformer model.
        """
        super().__init__(config=config)
        self.topk = self.config.moe_router_topk
        self.routing_type = self.config.moe_router_load_balancing_type
        self.input_jitter = None

    def sinkhorn_load_balancing(self, logits: torch.Tensor):
        """Apply sinkhorn routing to the logits tensor.

        Args:
            logits (torch.Tensor): The logits tensor.

        Returns:
            torch.Tensor: The logits tensor after applying sinkhorn routing.
        """

        def _sinkhorn_activation(logits):
            if self.topk == 1:
                logits = torch.sigmoid(logits)
            else:  # k > 1
                logits = torch.softmax(logits, dim=-1, dtype=torch.float32).type_as(logits)
            return logits

        assert self.config.moe_aux_loss_coeff == 0, "Sinkhorn routing does not support aux loss."
        if self.training:
            with torch.no_grad():
                norm_logits = sinkhorn(
                    logits.to(dtype=torch.float32)
                )  # explicit fp32 conversion for stability
                _, indices = torch.topk(norm_logits, k=self.topk, dim=1)
            logits = _sinkhorn_activation(logits)
            scores = torch.gather(logits, 1, indices)
        else:
            logits = _sinkhorn_activation(logits)
            scores, indices = torch.topk(logits, k=self.topk, dim=1)
        return scores, indices

    def aux_loss_load_balancing(self, logits: torch.Tensor):
        """Apply loss-based load balancing to the logits tensor.

        Args:
            logits (torch.Tensor): the logits tensor after gating, shape: [num_tokens, num_experts].

        Returns:
            probs (torch.Tensor): the probabilities tensor after load balancing.
            indices (torch.Tensor): the indices tensor after top-k selection.
        """
        probs, indices, tokens_per_expert = topk_softmax_with_capacity(
            logits,
            self.topk,
            capacity_factor=self.config.moe_expert_capacity_factor,
            pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
            drop_policy=self.config.moe_token_drop_policy,
            use_pre_softmax=self.config.moe_router_pre_softmax,
        )

        if self.training:
            # Apply load balancing loss
            scores = torch.softmax(logits, dim=-1, dtype=torch.float32)
            probs = self.apply_load_balancing_loss(scores, tokens_per_expert, activation=probs)
        return probs, indices
    
    def aux_loss_load_balancing_sigmoid(self, logits: torch.Tensor):
        """Apply loss-based load balancing to the logits tensor.

        Args:
            logits (torch.Tensor): the logits tensor after gating, shape: [num_tokens, num_experts].

        Returns:
            probs (torch.Tensor): the probabilities tensor after load balancing.
            indices (torch.Tensor): the indices tensor after top-k selection.
        """
        probs, indices, tokens_per_expert = topk_sigmoid_with_capacity(
            logits,
            self.topk,
            capacity_factor=self.config.moe_expert_capacity_factor,
            pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
            drop_policy=self.config.moe_token_drop_policy,
            use_pre_softmax=self.config.moe_router_pre_softmax,
        )

        if self.training:
            # Apply load balancing loss
            scores = torch.softmax(logits, dim=-1, dtype=torch.float32)
            probs = self.apply_load_balancing_loss(scores, tokens_per_expert, activation=probs)
        return probs, indices

    def apply_load_balancing_loss(
        self,
        probs: torch.Tensor,
        num_local_tokens_per_expert: torch.Tensor,
        activation: torch.Tensor,
    ):
        """Applies auxiliary loss to the MoE layer.

        Args:
            probs (torch.Tensor): The probs output by the router for each token. [num_tokens, num_experts]
            num_local_tokens_per_expert (torch.Tensor): The number of tokens per expert. [num_experts]
            activation (torch.Tensor): The activation tensor to attach the gradient function to.

        Returns:
            torch.Tensor: The activation tensor with the attached gradient function.
        """
        moe_aux_loss_coeff = self.config.moe_aux_loss_coeff
        sequence_partition_group = None
        if self.config.moe_token_dispatcher_type == "alltoall_seq":
            sequence_partition_group = parallel_state.get_context_parallel_group()
            moe_aux_loss_coeff /= parallel_state.get_tensor_model_parallel_world_size()
        else:
            sequence_partition_group = parallel_state.get_tensor_and_context_parallel_group()

        aux_loss = switch_load_balancing_loss_func(
            probs,
            num_local_tokens_per_expert,
            self.topk,
            moe_aux_loss_coeff,
            sequence_partition_group=sequence_partition_group,
        )
        save_to_aux_losses_tracker(
            "load_balancing_loss",
            aux_loss / moe_aux_loss_coeff,
            self.layer_number,
            self.config.num_layers,
            reduce_group=sequence_partition_group,
        )
        # Track expert assignment metrics
        # print("### router topk router apply_load_balancing_loss num_local_tokens_per_expert: {}\n num_local_tokens_per_expert.float().mean(): {}\n sequence_partition_group: {}\n rank: {}\n world_size: {}\n".format(num_local_tokens_per_expert, num_local_tokens_per_expert.float().mean(), sequence_partition_group, torch.distributed.get_rank(group=sequence_partition_group), torch.distributed.get_world_size(group=sequence_partition_group)))
        save_to_aux_losses_tracker(
            name="tokens_per_expert",
            loss=num_local_tokens_per_expert.float().mean(),
            layer_number=self.layer_number,
            num_layers=self.config.num_layers,
            avg_group=sequence_partition_group,
        )
        
        # Track expert utilization (what percentage of experts are being used)
        expert_utilization = (num_local_tokens_per_expert > 0).float().mean()
        # print("### router topk router apply_load_balancing_loss expert_utilization: {}\n sequence_partition_group: {}\n".format(expert_utilization, sequence_partition_group))
        # print("### router topk router apply_load_balancing_loss expert_utilization: {}\n sequence_partition_group: {}\n rank: {}\n world_size: {}\n get_all_ranks: {}\n".format(expert_utilization, sequence_partition_group, torch.distributed.get_rank(group=sequence_partition_group), torch.distributed.get_world_size(group=sequence_partition_group), parallel_state.get_all_ranks()))

        save_to_aux_losses_tracker(
            name="expert_utilization",
            loss=expert_utilization,
            layer_number=self.layer_number,
            num_layers=self.config.num_layers,
            avg_group=sequence_partition_group,
        )
        
        # Track max tokens per expert to monitor load imbalance
        max_tokens = num_local_tokens_per_expert.float().max()
        save_to_aux_losses_tracker(
            name="max_tokens_per_expert",
            loss=max_tokens,
            layer_number=self.layer_number,
            num_layers=self.config.num_layers,
            max_group=sequence_partition_group,
        )
        activation = MoEAuxLossAutoScaler.apply(activation, aux_loss)
        return activation

    def apply_z_loss(self, logits):
        """Encourages the router's logits to remain small to enhance stability.
        Please refer to the ST-MoE paper (https://arxiv.org/pdf/2202.08906.pdf) for details.

        Args:
            logits (torch.Tensor): The logits of the router.

        Returns:
            torch.Tensor: The logits after applying the z-loss.
        """
        if self.config.moe_z_loss_coeff is not None and self.training:
            moe_z_loss_coeff = (
                self.config.moe_z_loss_coeff
                / parallel_state.get_tensor_and_context_parallel_world_size()
            )
            z_loss = z_loss_func(logits, moe_z_loss_coeff)
            logits = MoEAuxLossAutoScaler.apply(logits, z_loss)
            save_to_aux_losses_tracker(
                "z_loss", z_loss / moe_z_loss_coeff, self.layer_number, self.config.num_layers
            )
        return logits

    def apply_input_jitter(self, input: torch.Tensor):
        """Add noise to the input tensor.
        Refer to https://arxiv.org/abs/2101.03961.

        Args:
            input (Tensor): Input tensor.

        Returns:
            Tensor: Jittered input.
        """
        if self.config.moe_input_jitter_eps is not None:
            eps = self.config.moe_input_jitter_eps
            if self.input_jitter is None:
                self.input_jitter = torch.distributions.uniform.Uniform(
                    torch.tensor(1.0 - eps, device=input.device),
                    torch.tensor(1.0 + eps, device=input.device),
                ).rsample
            return input * self.input_jitter(input.shape)
        else:
            return input

    def routing(self, logits: torch.Tensor):
        """Top-k routing function

        Args:
            logits (torch.Tensor): Logits tensor after gating.

        Returns:
            probs (torch.Tensor): the probabilities tensor after load balancing.
            indices (torch.Tensor): the indices tensor after top-k selection.
        """
        logits = logits.view(-1, self.config.num_moe_experts)

        # Apply Z-Loss
        logits = self.apply_z_loss(logits)

        if self.config.moe_token_dispatcher_type == "alltoall_seq":
            # Gather the logits from the TP region
            logits = gather_from_sequence_parallel_region(logits)

        if self.routing_type == "sinkhorn":
            scores, indices = self.sinkhorn_load_balancing(logits)
        elif self.routing_type == "aux_loss":
            if self.config.moe_router_gating_score_type == "sigmoid":
                scores, indices = self.aux_loss_load_balancing_sigmoid(logits)
            else:
                scores, indices = self.aux_loss_load_balancing(logits)
        elif self.routing_type == "none":
            # A naive top-k routing without load balancing
            # scores, indices, _ = topk_softmax_with_capacity(
            #     logits,
            #     self.topk,
            #     capacity_factor=self.config.moe_expert_capacity_factor,
            #     pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
            #     drop_policy=self.config.moe_token_drop_policy,
            #     use_pre_softmax=self.config.moe_router_pre_softmax,
            # )
            # modify it to add experts assignment info 
            if self.config.moe_router_gating_score_type == "sigmoid":
                scores, indices, tokens_per_expert = topk_sigmoid_with_capacity(
                    logits,
                    self.topk,
                    capacity_factor=self.config.moe_expert_capacity_factor,
                    pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
                    drop_policy=self.config.moe_token_drop_policy,
                    use_pre_softmax=self.config.moe_router_pre_softmax,
                )
            else:
                scores, indices, tokens_per_expert = topk_softmax_with_capacity(
                    logits,
                    self.topk,
                    capacity_factor=self.config.moe_expert_capacity_factor,
                    pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
                    drop_policy=self.config.moe_token_drop_policy,
                    use_pre_softmax=self.config.moe_router_pre_softmax,
                )
            #Track expert utilization (what percentage of experts are being used)
            expert_utilization = (tokens_per_expert > 0).float().mean()
            save_to_aux_losses_tracker(
                name="expert_utilization",
                loss=expert_utilization,
                layer_number=self.layer_number,
                num_layers=self.config.num_layers
            )
            
            # Optionally track max tokens per expert to monitor load imbalance
            max_tokens = tokens_per_expert.float().max()
            save_to_aux_losses_tracker(
                name="max_tokens_per_expert",
                loss=max_tokens,
                layer_number=self.layer_number,
                num_layers=self.config.num_layers
            )

        else:
            raise ValueError(f"Unsupported MoE routing type: {self.routing_type}")

        return scores, indices

    def forward(self, input: torch.Tensor):
        """
        Forward pass of the router.

        Args:
            input (torch.Tensor): Input tensor.
        """
        self.hidden = input.shape[-1]

        # Apply input jitter
        input = self.apply_input_jitter(input)
        logits = self.gating(input)
        logits = logits.view(-1, self.config.num_moe_experts)

        scores, indices = self.routing(logits)

        return scores, indices
    
class SharedTopKRouter(Router):
    """Route each token to the top-k experts."""

    def __init__(self, config: TransformerConfig, num_experts: Optional[int] = None, topk: Optional[int] = None) -> None:
        """Initialize the zero token dropping router.

        Args:
            config (TransformerConfig): The configuration for the transformer model.
        """
        assert config.shared_experts_num > 0, "SharedTopKRouter must have share experts."
        self.num_experts = num_experts
        if not num_experts:
            super().__init__(config=config, num_experts=config.num_moe_experts + config.shared_experts_num)
        else:
            super().__init__(config=config, num_experts=num_experts)
        self.topk = self.config.moe_router_topk if topk is None else topk
        self.routing_type = self.config.moe_router_load_balancing_type
        self.input_jitter = None

    def sinkhorn_load_balancing(self, logits: torch.Tensor):
        """Apply sinkhorn routing to the logits tensor.

        Args:
            logits (torch.Tensor): The logits tensor.

        Returns:
            torch.Tensor: The logits tensor after applying sinkhorn routing.
        """

        def _sinkhorn_activation(logits):
            if self.topk == 1:
                logits = torch.sigmoid(logits)
            else:  # k > 1
                logits = torch.softmax(logits, dim=-1, dtype=torch.float32).type_as(logits)
            return logits

        assert self.config.moe_aux_loss_coeff == 0, "Sinkhorn routing does not support aux loss."
        if self.training:
            with torch.no_grad():
                norm_logits = sinkhorn(
                    logits.to(dtype=torch.float32)
                )  # explicit fp32 conversion for stability
                _, indices = torch.topk(norm_logits, k=self.topk, dim=1)
            logits = _sinkhorn_activation(logits)
            scores = torch.gather(logits, 1, indices)
        else:
            logits = _sinkhorn_activation(logits)
            scores, indices = torch.topk(logits, k=self.topk, dim=1)
        return scores, indices

    def aux_loss_load_balancing(self, logits: torch.Tensor):
        """Apply loss-based load balancing to the logits tensor.

        Args:
            logits (torch.Tensor): the logits tensor after gating, shape: [num_tokens, num_experts].

        Returns:
            probs (torch.Tensor): the probabilities tensor after load balancing.
            indices (torch.Tensor): the indices tensor after top-k selection.
        """
        
        assert logits.dim() == 2, f"Expected 2D logits [num_tokens, num_experts], got {logits.dim()}."
        # num_tokens = logits.shape[0]
        num_experts = logits.shape[1] - self.config.shared_experts_num
        
        # if topk == 1:
        #     # Pre softmax
        #     scores = torch.softmax(experts_logits, dim=-1, dtype=torch.float32).type_as(experts_logits)
        #     probs, top_indices = torch.topk(scores, k=topk, dim=1)
        # else:
        #     # Post softmax
            
        #         # Requires applying softmax before selecting the top-k when k is 1, since softmax on a [num_tokens, 1] would yield a zero gradient.
        #         # raise ValueError("Please use --moe-router-pre-softmax when topk is 1.")
        if self.topk < num_experts:
            experts_logits, shared_logits = torch.tensor_split(logits, (num_experts,), dim=1)
            scores, top_indices = torch.topk(experts_logits, k=self.topk, dim=1)
            if self.config.moe_router_gating_score_type == "sigmoid":
                probs = torch.sigmoid(torch.cat((scores, shared_logits), dim=-1)).type_as(logits)
            else:
                probs = torch.softmax(torch.cat((scores, shared_logits), dim=-1), dim=-1, dtype=torch.float32).type_as(logits)
            if self.training:
            # Apply load balancing loss
                tokens_per_expert = torch.bincount(top_indices.view(-1), minlength=num_experts)
                scores = torch.softmax(experts_logits, dim=-1, dtype=torch.float32)
                experts_probs, shared_probs = torch.tensor_split(probs, (self.topk,), dim=-1)
                probs = self.apply_load_balancing_loss(scores, tokens_per_expert, activation=experts_probs)
                probs = torch.cat((probs, shared_probs), dim=-1)
            return probs, top_indices
        else:
            # print("### SharedTopKRouter aux_loss_load_balancing logits: {}\n aux_loss_load_balancing logits shape: {}\n".format(logits, logits.shape))
            if self.config.moe_router_gating_score_type == "sigmoid":
                probs = torch.sigmoid(logits).type_as(logits)
            else:
                probs = torch.softmax(logits, dim=-1, dtype=torch.float32).type_as(logits)
            # print("### SharedTopKRouter aux_loss_load_balancing probs: {}\n aux_loss_load_balancing probs shape: {}\n".format(probs, probs.shape))

            return probs, None
        # if capacity_factor is None:
            # TopK without capacity

    def aux_loss_load_balancing_sigmoid(self, logits: torch.Tensor):
        """Apply loss-based load balancing to the logits tensor.

        Args:
            logits (torch.Tensor): the logits tensor after gating, shape: [num_tokens, num_experts].

        Returns:
            probs (torch.Tensor): the probabilities tensor after load balancing.
            indices (torch.Tensor): the indices tensor after top-k selection.
        """
        probs, indices, tokens_per_expert = topk_sigmoid_with_capacity(
            logits,
            self.topk,
            capacity_factor=self.config.moe_expert_capacity_factor,
            pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
            drop_policy=self.config.moe_token_drop_policy,
            use_pre_softmax=self.config.moe_router_pre_softmax,
        )

        if self.training:
            # Apply load balancing loss
            scores = torch.softmax(logits, dim=-1, dtype=torch.float32)
            probs = self.apply_load_balancing_loss(scores, tokens_per_expert, activation=probs)
        return probs, indices

    def apply_load_balancing_loss(
        self,
        probs: torch.Tensor,
        num_local_tokens_per_expert: torch.Tensor,
        activation: torch.Tensor,
    ):
        """Applies auxiliary loss to the MoE layer.

        Args:
            probs (torch.Tensor): The probs output by the router for each token. [num_tokens, num_experts]
            num_local_tokens_per_expert (torch.Tensor): The number of tokens per expert. [num_experts]
            activation (torch.Tensor): The activation tensor to attach the gradient function to.

        Returns:
            torch.Tensor: The activation tensor with the attached gradient function.
        """
        moe_aux_loss_coeff = self.config.moe_aux_loss_coeff
        sequence_partition_group = None
        if self.config.moe_token_dispatcher_type == "alltoall_seq":
            sequence_partition_group = parallel_state.get_context_parallel_group()
            moe_aux_loss_coeff /= parallel_state.get_tensor_model_parallel_world_size()
        else:
            sequence_partition_group = parallel_state.get_tensor_and_context_parallel_group()

        aux_loss = switch_load_balancing_loss_func(
            probs,
            num_local_tokens_per_expert,
            self.topk,
            moe_aux_loss_coeff,
            sequence_partition_group=sequence_partition_group,
        )
        save_to_aux_losses_tracker(
            "load_balancing_loss",
            aux_loss / moe_aux_loss_coeff,
            self.layer_number,
            self.config.num_layers,
            reduce_group=sequence_partition_group,
        )
        # Track expert assignment metrics
        # print("### router topk router apply_load_balancing_loss num_local_tokens_per_expert: {}\n num_local_tokens_per_expert.float().mean(): {}\n sequence_partition_group: {}\n rank: {}\n world_size: {}\n".format(num_local_tokens_per_expert, num_local_tokens_per_expert.float().mean(), sequence_partition_group, torch.distributed.get_rank(group=sequence_partition_group), torch.distributed.get_world_size(group=sequence_partition_group)))
        save_to_aux_losses_tracker(
            name="tokens_per_expert",
            loss=num_local_tokens_per_expert.float().mean(),
            layer_number=self.layer_number,
            num_layers=self.config.num_layers,
            avg_group=sequence_partition_group,
        )
        
        # Track expert utilization (what percentage of experts are being used)
        expert_utilization = (num_local_tokens_per_expert > 0).float().mean()
        # print("### router topk router apply_load_balancing_loss expert_utilization: {}\n sequence_partition_group: {}\n".format(expert_utilization, sequence_partition_group))
        # print("### router topk router apply_load_balancing_loss expert_utilization: {}\n sequence_partition_group: {}\n rank: {}\n world_size: {}\n get_all_ranks: {}\n".format(expert_utilization, sequence_partition_group, torch.distributed.get_rank(group=sequence_partition_group), torch.distributed.get_world_size(group=sequence_partition_group), parallel_state.get_all_ranks()))

        save_to_aux_losses_tracker(
            name="expert_utilization",
            loss=expert_utilization,
            layer_number=self.layer_number,
            num_layers=self.config.num_layers,
            avg_group=sequence_partition_group,
        )
        
        # Track max tokens per expert to monitor load imbalance
        max_tokens = num_local_tokens_per_expert.float().max()
        save_to_aux_losses_tracker(
            name="max_tokens_per_expert",
            loss=max_tokens,
            layer_number=self.layer_number,
            num_layers=self.config.num_layers,
            max_group=sequence_partition_group,
        )
        activation = MoEAuxLossAutoScaler.apply(activation, aux_loss)
        return activation

    def apply_z_loss(self, logits):
        """Encourages the router's logits to remain small to enhance stability.
        Please refer to the ST-MoE paper (https://arxiv.org/pdf/2202.08906.pdf) for details.

        Args:
            logits (torch.Tensor): The logits of the router.

        Returns:
            torch.Tensor: The logits after applying the z-loss.
        """
        if self.config.moe_z_loss_coeff is not None and self.training:
            moe_z_loss_coeff = (
                self.config.moe_z_loss_coeff
                / parallel_state.get_tensor_and_context_parallel_world_size()
            )
            z_loss = z_loss_func(logits, moe_z_loss_coeff)
            logits = MoEAuxLossAutoScaler.apply(logits, z_loss)
            save_to_aux_losses_tracker(
                "z_loss", z_loss / moe_z_loss_coeff, self.layer_number, self.config.num_layers
            )
        return logits

    def apply_input_jitter(self, input: torch.Tensor):
        """Add noise to the input tensor.
        Refer to https://arxiv.org/abs/2101.03961.

        Args:
            input (Tensor): Input tensor.

        Returns:
            Tensor: Jittered input.
        """
        if self.config.moe_input_jitter_eps is not None:
            eps = self.config.moe_input_jitter_eps
            if self.input_jitter is None:
                self.input_jitter = torch.distributions.uniform.Uniform(
                    torch.tensor(1.0 - eps, device=input.device),
                    torch.tensor(1.0 + eps, device=input.device),
                ).rsample
            return input * self.input_jitter(input.shape)
        else:
            return input

    def routing(self, logits: torch.Tensor):
        """Top-k routing function

        Args:
            logits (torch.Tensor): Logits tensor after gating.

        Returns:
            probs (torch.Tensor): the probabilities tensor after load balancing.
            indices (torch.Tensor): the indices tensor after top-k selection.
        """
        if self.num_experts:
            logits = logits.view(-1, self.num_experts)
        else:
            logits = logits.view(-1, self.config.num_moe_experts + self.config.shared_experts_num)

        # Apply Z-Loss
        logits = self.apply_z_loss(logits)

        if self.config.moe_token_dispatcher_type == "alltoall_seq":
            # Gather the logits from the TP region
            logits = gather_from_sequence_parallel_region(logits)

        # if self.routing_type == "sinkhorn":
        #     scores, indices = self.sinkhorn_load_balancing(logits)
        # elif self.routing_type == "aux_loss":
        #     if self.config.moe_router_gating_score_type == "sigmoid":
        #         scores, indices = self.aux_loss_load_balancing_sigmoid(logits)
        #     else:
        #         
        # print("### SharedTopKRouter routing logits: {}\n routing logits shape: {}\n".format(logits, logits.shape))

        scores, indices = self.aux_loss_load_balancing(logits)
        # elif self.routing_type == "none":
        #     # A naive top-k routing without load balancing
        #     # scores, indices, _ = topk_softmax_with_capacity(
        #     #     logits,
        #     #     self.topk,
        #     #     capacity_factor=self.config.moe_expert_capacity_factor,
        #     #     pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
        #     #     drop_policy=self.config.moe_token_drop_policy,
        #     #     use_pre_softmax=self.config.moe_router_pre_softmax,
        #     # )
        #     # modify it to add experts assignment info 
        #     if self.config.moe_router_gating_score_type == "sigmoid":
        #         scores, indices, tokens_per_expert = topk_sigmoid_with_capacity(
        #             logits,
        #             self.topk,
        #             capacity_factor=self.config.moe_expert_capacity_factor,
        #             pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
        #             drop_policy=self.config.moe_token_drop_policy,
        #             use_pre_softmax=self.config.moe_router_pre_softmax,
        #         )
        #     else:
        #         scores, indices, tokens_per_expert = topk_softmax_with_capacity(
        #             logits,
        #             self.topk,
        #             capacity_factor=self.config.moe_expert_capacity_factor,
        #             pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
        #             drop_policy=self.config.moe_token_drop_policy,
        #             use_pre_softmax=self.config.moe_router_pre_softmax,
        #         )
        #     #Track expert utilization (what percentage of experts are being used)
        #     expert_utilization = (tokens_per_expert > 0).float().mean()
        #     save_to_aux_losses_tracker(
        #         name="expert_utilization",
        #         loss=expert_utilization,
        #         layer_number=self.layer_number,
        #         num_layers=self.config.num_layers
        #     )
            
        #     # Optionally track max tokens per expert to monitor load imbalance
        #     max_tokens = tokens_per_expert.float().max()
        #     save_to_aux_losses_tracker(
        #         name="max_tokens_per_expert",
        #         loss=max_tokens,
        #         layer_number=self.layer_number,
        #         num_layers=self.config.num_layers
        #     )

        # else:
        #     raise ValueError(f"Unsupported MoE routing type: {self.routing_type}")

        return scores, indices

    def forward(self, input: torch.Tensor):
        """
        Forward pass of the router.

        Args:
            input (torch.Tensor): Input tensor.
        """
        self.hidden = input.shape[-1]
        # print("### SharedTopKRouter forward input: {}\n forward input shape: {}\n".format(input, input.shape))
        # Apply input jitter
        input = self.apply_input_jitter(input)
        logits = self.gating(input)
        # print("### SharedTopKRouter forward logits: {}\n forward logits shape: {}\n".format(logits, logits.shape))
        # logits = logits.view(-1, self.config.num_moe_experts)

        scores, indices = self.routing(logits)

        return scores, indices
    
class CGCTopKRouter(Router):
    """Route each token to the top-k experts."""

    def __init__(self, config: TransformerConfig, level: str = 'groups', num_experts: Optional[int] = None) -> None:
        """Initialize the zero token dropping router.

        Args:
            config (TransformerConfig): The configuration for the transformer model.
        """
        # print("num_experts: {}\n".format(num_experts))
        super().__init__(config=config, num_experts=num_experts)
        self.level = level
        if self.level == "groups":
            self.topk = self.config.cgc_router_topk
            self.routing_type = self.config.cgc_router_load_balancing_type
        else:
            self.topk = self.config.moe_router_topk
            self.routing_type = self.config.moe_router_load_balancing_type
        
        self.input_jitter = None

    def sinkhorn_load_balancing(self, logits: torch.Tensor):
        """Apply sinkhorn routing to the logits tensor.

        Args:
            logits (torch.Tensor): The logits tensor.

        Returns:
            torch.Tensor: The logits tensor after applying sinkhorn routing.
        """

        def _sinkhorn_activation(logits):
            if self.topk == 1:
                logits = torch.sigmoid(logits)
            else:  # k > 1
                logits = torch.softmax(logits, dim=-1, dtype=torch.float32).type_as(logits)
            return logits

        assert self.config.moe_aux_loss_coeff == 0, "Sinkhorn routing does not support aux loss."
        if self.training:
            with torch.no_grad():
                norm_logits = sinkhorn(
                    logits.to(dtype=torch.float32)
                )  # explicit fp32 conversion for stability
                _, indices = torch.topk(norm_logits, k=self.topk, dim=1)
            logits = _sinkhorn_activation(logits)
            scores = torch.gather(logits, 1, indices)
        else:
            logits = _sinkhorn_activation(logits)
            scores, indices = torch.topk(logits, k=self.topk, dim=1)
        return scores, indices

    def aux_loss_load_balancing(self, logits: torch.Tensor, load_balance: bool=True):
        """Apply loss-based load balancing to the logits tensor.

        Args:
            logits (torch.Tensor): the logits tensor after gating, shape: [num_tokens, num_experts].

        Returns:
            probs (torch.Tensor): the probabilities tensor after load balancing.
            indices (torch.Tensor): the indices tensor after top-k selection.
        """
        # print("### aux_loss_load_balancing self.level: {}\n self.topk: {}\n self.routing_type: {}\n".format(self.level, self.topk, self.routing_type))
        probs, indices, tokens_per_expert = topk_softmax_with_capacity(
            logits,
            self.topk,
            capacity_factor=self.config.moe_expert_capacity_factor,
            pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
            drop_policy=self.config.moe_token_drop_policy,
            use_pre_softmax=self.config.moe_router_pre_softmax,
        )

        if self.training:
            # Apply load balancing loss
            scores = torch.softmax(logits, dim=-1, dtype=torch.float32)
            # print("self.level in aux_loss_load_balancing: {}\n".format(self.level))
            probs = self.apply_load_balancing_loss(scores, tokens_per_expert, activation=probs, load_balance=load_balance)
        return probs, indices
    
    def aux_loss_load_balancing_sigmoid(self, logits: torch.Tensor, load_balance: bool=True):
        """Apply loss-based load balancing to the logits tensor.

        Args:
            logits (torch.Tensor): the logits tensor after gating, shape: [num_tokens, num_experts].

        Returns:
            probs (torch.Tensor): the probabilities tensor after load balancing.
            indices (torch.Tensor): the indices tensor after top-k selection.
        """
        probs, indices, tokens_per_expert = topk_sigmoid_with_capacity(
            logits,
            self.topk,
            capacity_factor=self.config.moe_expert_capacity_factor,
            pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
            drop_policy=self.config.moe_token_drop_policy,
            use_pre_softmax=self.config.moe_router_pre_softmax,
            keep_order=True,
        )

        if self.training:
            # Apply load balancing loss
            scores = torch.softmax(logits, dim=-1, dtype=torch.float32)
            # print("self.level in aux_loss_load_balancing_sigmoid: {}\n".format(self.level))
            probs = self.apply_load_balancing_loss(scores, tokens_per_expert, activation=probs, load_balance=load_balance)
        return probs, indices

    def apply_load_balancing_loss(
        self,
        probs: torch.Tensor,
        num_local_tokens_per_expert: torch.Tensor,
        activation: torch.Tensor,
        load_balance: bool=True,
    ):
        """Applies auxiliary loss to the MoE layer.

        Args:
            probs (torch.Tensor): The probs output by the router for each token. [num_tokens, num_experts]
            num_local_tokens_per_expert (torch.Tensor): The number of tokens per expert. [num_experts]
            activation (torch.Tensor): The activation tensor to attach the gradient function to.

        Returns:
            torch.Tensor: The activation tensor with the attached gradient function.
        """
        moe_aux_loss_coeff = self.config.moe_aux_loss_coeff
        sequence_partition_group = None
        if self.config.moe_token_dispatcher_type == "alltoall_seq":
            sequence_partition_group = parallel_state.get_context_parallel_group()
            moe_aux_loss_coeff /= parallel_state.get_tensor_model_parallel_world_size()
        else:
            sequence_partition_group = parallel_state.get_tensor_and_context_parallel_group()

        aux_loss = switch_load_balancing_loss_func(
            probs,
            num_local_tokens_per_expert,
            self.topk,
            moe_aux_loss_coeff,
            sequence_partition_group=sequence_partition_group,
        )

        # print("self.level in apply_load_balancing_loss: {}\n".format(self.level))

        save_to_aux_losses_tracker(
            "cgc_{}_load_balancing_loss".format(self.level),
            aux_loss / moe_aux_loss_coeff,
            self.layer_number,
            self.config.num_layers,
            reduce_group=sequence_partition_group,
        )
        # Track expert assignment metrics
        # print("### router topk router apply_load_balancing_loss num_local_tokens_per_expert: {}\n num_local_tokens_per_expert.float().mean(): {}\n sequence_partition_group: {}\n rank: {}\n world_size: {}\n".format(num_local_tokens_per_expert, num_local_tokens_per_expert.float().mean(), sequence_partition_group, torch.distributed.get_rank(group=sequence_partition_group), torch.distributed.get_world_size(group=sequence_partition_group)))
        save_to_aux_losses_tracker(
            name="cgc_{}_tokens_per_expert".format(self.level),
            loss=num_local_tokens_per_expert.float().mean(),
            layer_number=self.layer_number,
            num_layers=self.config.num_layers,
            avg_group=sequence_partition_group,
        )
        
        # Track expert utilization (what percentage of experts are being used)
        expert_utilization = (num_local_tokens_per_expert > 0).float().mean()
        # print("### router topk router apply_load_balancing_loss expert_utilization: {}\n sequence_partition_group: {}\n".format(expert_utilization, sequence_partition_group))
        # print("### router topk router apply_load_balancing_loss expert_utilization: {}\n sequence_partition_group: {}\n rank: {}\n world_size: {}\n get_all_ranks: {}\n".format(expert_utilization, sequence_partition_group, torch.distributed.get_rank(group=sequence_partition_group), torch.distributed.get_world_size(group=sequence_partition_group), parallel_state.get_all_ranks()))

        save_to_aux_losses_tracker(
            name="cgc_{}_expert_utilization".format(self.level),
            loss=expert_utilization,
            layer_number=self.layer_number,
            num_layers=self.config.num_layers,
            avg_group=sequence_partition_group,
        )
        
        # Track max tokens per expert to monitor load imbalance
        max_tokens = num_local_tokens_per_expert.float().max()
        save_to_aux_losses_tracker(
            name="cgc_{}_max_tokens_per_expert".format(self.level),
            loss=max_tokens,
            layer_number=self.layer_number,
            num_layers=self.config.num_layers,
            max_group=sequence_partition_group,
        )
        if load_balance:
            activation = MoEAuxLossAutoScaler.apply(activation, aux_loss)
        
        return activation

    def apply_z_loss(self, logits):
        """Encourages the router's logits to remain small to enhance stability.
        Please refer to the ST-MoE paper (https://arxiv.org/pdf/2202.08906.pdf) for details.

        Args:
            logits (torch.Tensor): The logits of the router.

        Returns:
            torch.Tensor: The logits after applying the z-loss.
        """
        if self.config.moe_z_loss_coeff is not None and self.training:
            moe_z_loss_coeff = (
                self.config.moe_z_loss_coeff
                / parallel_state.get_tensor_and_context_parallel_world_size()
            )
            z_loss = z_loss_func(logits, moe_z_loss_coeff)
            logits = MoEAuxLossAutoScaler.apply(logits, z_loss)
            save_to_aux_losses_tracker(
                "cgc_{}_z_loss".format(self.level), z_loss / moe_z_loss_coeff, self.layer_number, self.config.num_layers
            )
        return logits

    def apply_input_jitter(self, input: torch.Tensor):
        """Add noise to the input tensor.
        Refer to https://arxiv.org/abs/2101.03961.

        Args:
            input (Tensor): Input tensor.

        Returns:
            Tensor: Jittered input.
        """
        if self.config.moe_input_jitter_eps is not None:
            eps = self.config.moe_input_jitter_eps
            if self.input_jitter is None:
                self.input_jitter = torch.distributions.uniform.Uniform(
                    torch.tensor(1.0 - eps, device=input.device),
                    torch.tensor(1.0 + eps, device=input.device),
                ).rsample
            return input * self.input_jitter(input.shape)
        else:
            return input

    def routing(self, logits: torch.Tensor):
        """Top-k routing function

        Args:
            logits (torch.Tensor): Logits tensor after gating.

        Returns:
            probs (torch.Tensor): the probabilities tensor after load balancing.
            indices (torch.Tensor): the indices tensor after top-k selection.
        """
        logits = logits.view(-1, self.num_experts)

        # Apply Z-Loss
        logits = self.apply_z_loss(logits)

        if self.config.moe_token_dispatcher_type == "alltoall_seq":
            # Gather the logits from the TP region
            logits = gather_from_sequence_parallel_region(logits)

        if self.routing_type == "sinkhorn":
            scores, indices = self.sinkhorn_load_balancing(logits)
        elif self.routing_type == "aux_loss":
            if self.level == "groups":
                # print("self.level: {}\n".format(self.level))
                if self.config.cgc_router_gating_score_type == "sigmoid":
                    scores, indices = self.aux_loss_load_balancing_sigmoid(logits)
                else:
                    scores, indices = self.aux_loss_load_balancing(logits)
            else:
                if self.config.moe_router_gating_score_type == "sigmoid":
                    scores, indices = self.aux_loss_load_balancing_sigmoid(logits)
                else:
                    scores, indices = self.aux_loss_load_balancing(logits)
        elif self.routing_type == "none":
            if self.level == "groups":
                if self.config.cgc_router_gating_score_type == "sigmoid":
                    scores, indices = self.aux_loss_load_balancing_sigmoid(logits, False)
                else:
                    scores, indices = self.aux_loss_load_balancing(logits, False)
            else:
                if self.config.moe_router_gating_score_type == "sigmoid":
                    scores, indices = self.aux_loss_load_balancing_sigmoid(logits, False)
                else:
                    scores, indices = self.aux_loss_load_balancing(logits, False)
            # if self.level == "groups":
            # # A naive top-k routing without load balancing
            # # scores, indices, _ = topk_softmax_with_capacity(
            # #     logits,
            # #     self.topk,
            # #     capacity_factor=self.config.moe_expert_capacity_factor,
            # #     pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
            # #     drop_policy=self.config.moe_token_drop_policy,
            # #     use_pre_softmax=self.config.moe_router_pre_softmax,
            # # )
            # # modify it to add experts assignment info 
            #     if self.config.cgc_router_gating_score_type == "sigmoid":
            #         scores, indices, tokens_per_expert = topk_sigmoid_with_capacity(
            #             logits,
            #             self.topk,
            #             capacity_factor=self.config.moe_expert_capacity_factor,
            #             pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
            #             drop_policy=self.config.moe_token_drop_policy,
            #             use_pre_softmax=self.config.moe_router_pre_softmax,
            #         )
            #     else:
            #         scores, indices, tokens_per_expert = topk_softmax_with_capacity(
            #             logits,
            #             self.topk,
            #             capacity_factor=self.config.moe_expert_capacity_factor,
            #             pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
            #             drop_policy=self.config.moe_token_drop_policy,
            #             use_pre_softmax=self.config.moe_router_pre_softmax,
            #         )
            # else:
            #     if self.config.moe_router_gating_score_type == "sigmoid":
            #         scores, indices, tokens_per_expert = topk_sigmoid_with_capacity(
            #             logits,
            #             self.topk,
            #             capacity_factor=self.config.moe_expert_capacity_factor,
            #             pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
            #             drop_policy=self.config.moe_token_drop_policy,
            #             use_pre_softmax=self.config.moe_router_pre_softmax,
            #         )
            #     else:
            #         scores, indices, tokens_per_expert = topk_softmax_with_capacity(
            #             logits,
            #             self.topk,
            #             capacity_factor=self.config.moe_expert_capacity_factor,
            #             pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
            #             drop_policy=self.config.moe_token_drop_policy,
            #             use_pre_softmax=self.config.moe_router_pre_softmax,
            #         )
            # #Track expert utilization (what percentage of experts are being used)
            # expert_utilization = (tokens_per_expert > 0).float().mean()
            # save_to_aux_losses_tracker(
            #     name="cgc_{}_expert_utilization".format(self.level),
            #     loss=expert_utilization,
            #     layer_number=self.layer_number,
            #     num_layers=self.config.num_layers
            # )
            
            # # Optionally track max tokens per expert to monitor load imbalance
            # max_tokens = tokens_per_expert.float().max()
            # save_to_aux_losses_tracker(
            #     name="cgc_{}_max_tokens_per_expert".format(self.level),
            #     loss=max_tokens,
            #     layer_number=self.layer_number,
            #     num_layers=self.config.num_layers,
            # )

        else:
            raise ValueError(f"Unsupported MoE routing type: {self.routing_type}")

        return scores, indices

    def forward(self, input: torch.Tensor):
        """
        Forward pass of the router.

        Args:
            input (torch.Tensor): Input tensor.
        """
        self.hidden = input.shape[-1]

        # Apply input jitter
        input = self.apply_input_jitter(input)
        logits = self.gating(input)
        logits = logits.view(-1, self.num_experts)

        scores, indices = self.routing(logits)

        return scores, indices
