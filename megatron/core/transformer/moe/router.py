# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

from abc import ABC, abstractmethod
from functools import partial
from typing import Callable

import torch

from megatron.core import parallel_state
from megatron.core.tensor_parallel import gather_from_sequence_parallel_region
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.moe.moe_utils import (
    MoEAuxLossAutoScaler,
    save_to_aux_losses_tracker,
    sequence_load_balancing_loss_func,
    sinkhorn,
    switch_load_balancing_loss_func,
    topk_softmax_with_capacity,
    topk_with_shared_experts,
    group_limited_topk,
    z_loss_func,
)
from megatron.core.transformer.transformer_config import TransformerConfig, MLATransformerConfig

from typing import(
    Optional,
)

class Router(ABC, MegatronModule):
    """Base Router class"""

    def __init__(self, config: TransformerConfig, num_experts: Optional[int] = None,) -> None:
        """
        Initialize the Router module.

        Args:
            config (TransformerConfig): Configuration object for the Transformer model.
        """
        super().__init__(config)
        self.config = config
        self.num_experts = num_experts if num_experts else self.config.num_moe_experts
        self.moe_aux_loss_func = None
        self.layer_number = None

        if isinstance(self.config, MLATransformerConfig) and self.config.multi_latent_attention and self.config.use_kv_compressed_in_routing:
            self.config.hidden_size = self.config.kv_lora_rank
        # Initialize the gate weights.
        # TODO: Add support for GPU initialization, which requires updating the golden values.
        self.weight = torch.nn.Parameter(
            torch.empty((self.num_experts, self.config.hidden_size), dtype=torch.float32)
        )
        if config.perform_initialization:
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
        # Convert to specified datatype for routing computation if enabled
        router_dtype = input.dtype
        if self.config.moe_router_dtype == 'fp32':
            router_dtype = torch.float32
        elif self.config.moe_router_dtype == 'fp64':
            router_dtype = torch.float64
        logits = torch.nn.functional.linear(input.to(router_dtype), self.weight.to(router_dtype))
        # logits = torch.nn.functional.linear(input, self.weight)
        return logits

    @abstractmethod
    def routing(self, logits: torch.Tensor):
        """Routing function.

        Args:
            logits (torch.Tensor): Logits tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing token assignment
            probabilities and mapping.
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
        self.score_function = self.config.moe_router_score_function
        self.input_jitter = None

        self.enable_expert_bias = self.config.moe_router_enable_expert_bias
        if self.enable_expert_bias:
            self.register_buffer(
                'local_tokens_per_expert',
                torch.zeros(self.config.num_moe_experts, dtype=torch.float32),
                persistent=False,
            )
            self.register_buffer(
                'expert_bias', torch.zeros(self.config.num_moe_experts, dtype=torch.float32)
            )
        else:
            self.local_tokens_per_expert = None
            self.expert_bias = None

    def sinkhorn_load_balancing(self, logits: torch.Tensor):
        """Apply sinkhorn routing to the logits tensor.

        Args:
            logits (torch.Tensor): The logits tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing token assignment
            probabilities and mask.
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
        else:
            logits = _sinkhorn_activation(logits)
            _, indices = torch.topk(logits, k=self.topk, dim=1)
        map = torch.zeros_like(logits).int().scatter(1, indices, 1).bool()
        scores = logits * map
        return scores, map

    def aux_loss_load_balancing(self, logits: torch.Tensor):
        """Apply loss-based load balancing to the logits tensor.

        Args:
            logits (torch.Tensor): the logits tensor after gating, shape: [num_tokens, num_experts].

        Returns:
            probs (torch.Tensor): The probabilities of token to experts assignment.
            routing_map (torch.Tensor): The mask of token to experts assignment.
        """
        probs, routing_map, tokens_per_expert = topk_softmax_with_capacity(
            logits,
            self.topk,
            capacity_factor=self.config.moe_expert_capacity_factor,
            pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
            drop_policy=self.config.moe_token_drop_policy,
            use_pre_softmax=self.config.moe_router_pre_softmax,
            num_groups=self.config.moe_router_num_groups,
            group_topk=self.config.moe_router_group_topk,
            scaling_factor=self.config.moe_router_topk_scaling_factor,
            deterministic_mode=self.config.deterministic_mode,
            score_function=self.score_function,
            expert_bias=self.expert_bias,
        )

        if self.training and torch.is_grad_enabled():
            # Apply load balancing loss
            scores = torch.softmax(logits, dim=-1, dtype=torch.float32)
            aux_loss_func = partial(
                switch_load_balancing_loss_func,
                probs=scores,
                tokens_per_expert=tokens_per_expert,
                topk=self.topk,
            )
            probs = self.apply_load_balancing_loss(
                activation=probs, load_balancing_loss_func=aux_loss_func
            )
        return probs, routing_map

    def seq_aux_loss_load_balancing(self, logits: torch.Tensor, bsz: int, seq_length: int):
        """Apply loss-based load balancing to the logits tensor."""

        probs, routing_map, tokens_per_expert = topk_softmax_with_capacity(
            logits,
            self.topk,
            capacity_factor=self.config.moe_expert_capacity_factor,
            pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
            drop_policy=self.config.moe_token_drop_policy,
            use_pre_softmax=self.config.moe_router_pre_softmax,
            num_groups=self.config.moe_router_num_groups,
            group_topk=self.config.moe_router_group_topk,
            scaling_factor=self.config.moe_router_topk_scaling_factor,
            deterministic_mode=self.config.deterministic_mode,
            score_function=self.score_function,
            expert_bias=self.expert_bias,
        )

        if self.training and torch.is_grad_enabled():
            scores = torch.softmax(logits, dim=-1, dtype=torch.float32)
            aux_loss_func = partial(
                sequence_load_balancing_loss_func,
                probs=scores,
                routing_map=routing_map,
                batch_size=bsz,
                seq_length=seq_length,
                topk=self.topk,
            )
            probs = self.apply_load_balancing_loss(
                activation=probs, load_balancing_loss_func=aux_loss_func
            )

        return probs, routing_map

    def apply_load_balancing_loss(
        self, activation: torch.Tensor, load_balancing_loss_func: Callable
    ):
        """Calculate auxiliary loss, attach gradient function to activation and add to logging."""
        moe_aux_loss_coeff = self.config.moe_aux_loss_coeff
        if moe_aux_loss_coeff == 0:
            return activation
        sequence_partition_group = None
        if self.config.moe_token_dispatcher_type == "alltoall_seq":
            sequence_partition_group = parallel_state.get_context_parallel_group()
            moe_aux_loss_coeff /= parallel_state.get_tensor_model_parallel_world_size()
        elif parallel_state.get_tensor_and_context_parallel_world_size() > 1:
            sequence_partition_group = parallel_state.get_tensor_and_context_parallel_group()

        aux_loss = load_balancing_loss_func(
            moe_aux_loss_coeff=moe_aux_loss_coeff, sequence_partition_group=sequence_partition_group
        )
        save_to_aux_losses_tracker(
            "load_balancing_loss",
            aux_loss / moe_aux_loss_coeff,
            self.layer_number,
            self.config.num_layers,
            reduce_group=sequence_partition_group,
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
        if self.config.moe_z_loss_coeff is not None and self.training and torch.is_grad_enabled():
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
            probs (torch.Tensor): The probabilities of token to experts assignment.
            routing_map (torch.Tensor): The mapping of token to experts assignment,
                with shape [num_tokens, num_experts].
        """
        seq_length, bsz = logits.shape[:2]
        logits = logits.view(-1, self.config.num_moe_experts)

        # Apply Z-Loss
        # logits = self.apply_z_loss(logits)

        if self.config.moe_token_dispatcher_type == "alltoall_seq":
            # Gather the logits from the TP region
            logits = gather_from_sequence_parallel_region(logits)

        if self.routing_type == "sinkhorn":
            scores, routing_map = self.sinkhorn_load_balancing(logits)
        elif self.routing_type == "aux_loss":
            scores, routing_map = self.aux_loss_load_balancing(logits)
        elif self.routing_type == "seq_aux_loss":
            scores, routing_map = self.seq_aux_loss_load_balancing(logits, bsz, seq_length)
        elif self.routing_type == "none":
            # A naive top-k routing without load balancing
            scores, routing_map, _ = topk_softmax_with_capacity(
                logits,
                self.topk,
                capacity_factor=self.config.moe_expert_capacity_factor,
                pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
                drop_policy=self.config.moe_token_drop_policy,
                use_pre_softmax=self.config.moe_router_pre_softmax,
                num_groups=self.config.moe_router_num_groups,
                group_topk=self.config.moe_router_group_topk,
                scaling_factor=self.config.moe_router_topk_scaling_factor,
                deterministic_mode=self.config.deterministic_mode,
                score_function=self.score_function,
                expert_bias=self.expert_bias,
            )
        else:
            raise ValueError(f"Unsupported MoE routing type: {self.routing_type}")
        # Prevent extra local tokens accumulation on evaluation or activation recomputation
        if self.enable_expert_bias and torch.is_grad_enabled():
            with torch.no_grad():
                self.local_tokens_per_expert += routing_map.sum(dim=0)

        return scores, routing_map

    def forward(self, input: torch.Tensor):
        """
        Forward pass of the router.

        Args:
            input (torch.Tensor): Input tensor.
        """

        # Apply input jitter
        # input = self.apply_input_jitter(input)
        # print("### TopKRouter forward input: {}, shape: {}\n".format(input, input.shape))
        # print("### TopKRouter forward input 44 - 48: {}, shape 44 - 48: {}\n".format(input[44:48], input.shape))
        # logits = self.gating(input)
        logits = torch.nn.functional.linear(input.to(torch.float32), self.weight.to(torch.float32), None)

        # print("### TopKRouter forward logits: {}, shape: {}\n".format(logits, logits.shape))
        # print("### TopKRouter forward logits 44 - 48: {}, shape 44 - 48: {}\n".format(logits[44:48], logits.shape))

        scores, routing_map = self.routing(logits)
        # print("### TopKRouter forward scores: {}, shape: {}, routing_map: {}, shape: {}\n".format(scores, scores.shape, routing_map, routing_map.shape))
        # print("### TopKRouter forward scores 44 - 48: {}, shape 44 - 48: {}, routing_map: {}, shape: {}\n".format(scores[44:48], scores.shape, routing_map[44:48], routing_map.shape))

        return scores, routing_map
    

class SharedTopKRouter(Router):
    """Route each token to the top-k experts."""

    def __init__(self, config: TransformerConfig, num_experts: Optional[int] = None, topk: Optional[int] = None) -> None:
        """Initialize the zero token dropping router.

        Args:
            config (TransformerConfig): The configuration for the transformer model.
        """
        if num_experts:
            super().__init__(config=config, num_experts=num_experts)
        else:
            super().__init__(config=config)
        if topk:
            self.topk = topk
        else:
            self.topk = self.config.moe_router_topk
        # super().__init__(config=config)
        self.topk = self.config.moe_router_topk
        self.routing_type = self.config.moe_router_load_balancing_type
        self.score_function = self.config.moe_router_score_function
        self.input_jitter = None

        self.enable_expert_bias = self.config.moe_router_enable_expert_bias
        if self.enable_expert_bias:
            self.register_buffer(
                'local_tokens_per_expert',
                torch.zeros(self.config.num_moe_experts, dtype=torch.float32),
                persistent=False,
            )
            self.register_buffer(
                'expert_bias', torch.zeros(self.config.num_moe_experts, dtype=torch.float32)
            )
        else:
            self.local_tokens_per_expert = None
            self.expert_bias = None

    def sinkhorn_load_balancing(self, logits: torch.Tensor):
        """Apply sinkhorn routing to the logits tensor.

        Args:
            logits (torch.Tensor): The logits tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing token assignment
            probabilities and mask.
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
        else:
            logits = _sinkhorn_activation(logits)
            _, indices = torch.topk(logits, k=self.topk, dim=1)
        map = torch.zeros_like(logits).int().scatter(1, indices, 1).bool()
        scores = logits * map
        return scores, map

    def aux_loss_load_balancing(self, logits: torch.Tensor):
        """Apply loss-based load balancing to the logits tensor.

        Args:
            logits (torch.Tensor): the logits tensor after gating, shape: [num_tokens, num_experts].

        Returns:
            probs (torch.Tensor): The probabilities of token to experts assignment.
            routing_map (torch.Tensor): The mask of token to experts assignment.
        """
        assert logits.dim() == 2, f"Expected 2D logits [num_tokens, num_experts], got {logits.dim()}."
        experts_logits, shared_logits = torch.tensor_split(logits, (self.num_experts-self.config.num_shared_experts,), dim=1)
        # print("### SharedTopKRouter aux_loss_load_balancing experts_logits shape: {},\n experts_logits: {}\n".format(experts_logits.size(), experts_logits))
        # print("### SharedTopKRouter aux_loss_load_balancing shared_logits shape: {},\n shared_logits: {}\n".format(shared_logits.size(), shared_logits))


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

        # probs, routing_map, tokens_per_expert = topk_softmax_with_capacity(
        #     logits,
        #     self.topk,
        #     capacity_factor=self.config.moe_expert_capacity_factor,
        #     pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
        #     drop_policy=self.config.moe_token_drop_policy,
        #     use_pre_softmax=self.config.moe_router_pre_softmax,
        #     num_groups=self.config.moe_router_num_groups,
        #     group_topk=self.config.moe_router_group_topk,
        #     scaling_factor=self.config.moe_router_topk_scaling_factor,
        #     deterministic_mode=self.config.deterministic_mode,
        #     score_function=self.score_function,
        #     expert_bias=self.expert_bias,
        # )

        if self.score_function == "softmax":
            scores, top_indices = compute_topk(experts_logits, self.topk, self.config.moe_router_num_groups, self.config.moe_router_group_topk)
            probs = torch.softmax(torch.cat((scores, shared_logits), dim=-1), dim=-1, dtype=torch.float32).type_as(logits)
            # probs = torch.softmax(scores, dim=-1, dtype=torch.float32).type_as(logits)
        elif self.score_function == "sigmoid":

            # if expert_bias is not None:
            #     scores = torch.sigmoid(experts_logits)
            #     scores_for_routing = scores + expert_bias
            #     _, top_indices = compute_topk(scores_for_routing, topk, num_groups, group_topk)
            #     scores = torch.gather(scores, dim=1, index=top_indices).type_as(logits)
            # else:
            scores, top_indices = compute_topk(experts_logits, self.topk, self.config.moe_router_num_groups, self.config.moe_router_group_topk)
            probs = torch.sigmoid(torch.cat((scores, shared_logits), dim=-1)).type_as(logits)
            # probs = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20) if topk > 1 else scores
        else:
            raise ValueError(f"Invalid score_function: {self.score_function}")

        if self.config.moe_router_topk_scaling_factor:
            probs = probs * self.config.moe_router_topk_scaling_factor

        experts_probs, shared_probs = torch.tensor_split(probs, (self.topk,), dim=-1)
        # TODO Try using element-wise operations instead of scatter?
        topk_masked_gates = torch.zeros_like(experts_logits).scatter(1, top_indices, experts_probs)
        topk_map = torch.zeros_like(experts_logits).int().scatter(1, top_indices, 1).bool()
        tokens_per_expert = topk_map.sum(dim=0)
        # topk_masked_gates = torch.zeros_like(logits).scatter(1, top_indices, probs)
        # topk_map = torch.zeros_like(logits).int().scatter(1, top_indices, 1).bool()
        # tokens_per_expert = topk_map.sum(dim=0)


        # return topk_masked_gates, topk_map, tokens_per_expert, shared_probs

        if self.training:
            # Apply load balancing loss
            scores = torch.softmax(experts_logits, dim=-1, dtype=torch.float32)
            aux_loss_func = partial(
                switch_load_balancing_loss_func,
                probs=scores,
                tokens_per_expert=tokens_per_expert,
                topk=self.topk,
            )
            topk_masked_gates = self.apply_load_balancing_loss(
                activation=topk_masked_gates, num_local_tokens_per_expert=tokens_per_expert, shared_probs=shared_probs, load_balancing_loss_func=aux_loss_func
            )
        return topk_masked_gates, topk_map, shared_probs

    # def seq_aux_loss_load_balancing(self, logits: torch.Tensor, bsz: int, seq_length: int):
    #     """Apply loss-based load balancing to the logits tensor."""

    #     probs, routing_map, tokens_per_expert = topk_softmax_with_capacity(
    #         logits,
    #         self.topk,
    #         capacity_factor=self.config.moe_expert_capacity_factor,
    #         pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
    #         drop_policy=self.config.moe_token_drop_policy,
    #         use_pre_softmax=self.config.moe_router_pre_softmax,
    #         num_groups=self.config.moe_router_num_groups,
    #         group_topk=self.config.moe_router_group_topk,
    #         scaling_factor=self.config.moe_router_topk_scaling_factor,
    #         deterministic_mode=self.config.deterministic_mode,
    #         score_function=self.score_function,
    #         expert_bias=self.expert_bias,
    #     )

    #     if self.training:
    #         scores = torch.softmax(logits, dim=-1, dtype=torch.float32)
    #         aux_loss_func = partial(
    #             sequence_load_balancing_loss_func,
    #             probs=scores,
    #             routing_map=routing_map,
    #             batch_size=bsz,
    #             seq_length=seq_length,
    #             topk=self.topk,
    #         )
    #         probs = self.apply_load_balancing_loss(
    #             activation=probs, load_balancing_loss_func=aux_loss_func
    #         )

    #     return probs, routing_map

    def apply_load_balancing_loss(
        self, activation: torch.Tensor, num_local_tokens_per_expert: torch.Tensor, shared_probs: torch.Tensor, load_balancing_loss_func: Callable
    ):
        """Calculate auxiliary loss, attach gradient function to activation and add to logging."""
        moe_aux_loss_coeff = self.config.moe_aux_loss_coeff
        if moe_aux_loss_coeff == 0:
            return activation
        sequence_partition_group = None
        if self.config.moe_token_dispatcher_type == "alltoall_seq":
            sequence_partition_group = parallel_state.get_context_parallel_group()
            moe_aux_loss_coeff /= parallel_state.get_tensor_model_parallel_world_size()
        elif parallel_state.get_tensor_and_context_parallel_world_size() > 1:
            sequence_partition_group = parallel_state.get_tensor_and_context_parallel_group()

        aux_loss = load_balancing_loss_func(
            moe_aux_loss_coeff=moe_aux_loss_coeff, sequence_partition_group=sequence_partition_group
        )
        save_to_aux_losses_tracker(
            "load_balancing_loss",
            aux_loss / moe_aux_loss_coeff,
            self.layer_number,
            self.config.num_layers,
            reduce_group=sequence_partition_group,
        )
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
        max_tokens = num_local_tokens_per_expert.float().max()
        save_to_aux_losses_tracker(
            name="max_tokens_per_expert",
            loss=max_tokens,
            layer_number=self.layer_number,
            num_layers=self.config.num_layers,
            max_group=sequence_partition_group,
        )
        shared_probs_mean = shared_probs.mean()
        save_to_aux_losses_tracker(
            name="shared_probs_mean",
            loss=shared_probs_mean,
            layer_number=self.layer_number,
            num_layers=self.config.num_layers,
            avg_group=sequence_partition_group,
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
            probs (torch.Tensor): The probabilities of token to experts assignment.
            routing_map (torch.Tensor): The mapping of token to experts assignment,
                with shape [num_tokens, num_experts].
        """
        seq_length, bsz = logits.shape[:2]
        logits = logits.view(-1, self.num_experts)
        # print("### SharedTopKRouter routing logits shape: {},\n".format(logits.size()))
            
        # Apply Z-Loss
        logits = self.apply_z_loss(logits)

        if self.config.moe_token_dispatcher_type == "alltoall_seq":
            # Gather the logits from the TP region
            logits = gather_from_sequence_parallel_region(logits)

        if self.routing_type == "aux_loss":
            scores, routing_map, probs = self.aux_loss_load_balancing(logits)
        else:
            raise ValueError(f"Unsupported MoE routing type: {self.routing_type}")

        # if self.routing_type == "sinkhorn":
        #     scores, routing_map = self.sinkhorn_load_balancing(logits)
        # elif self.routing_type == "aux_loss":
        #     scores, routing_map = self.aux_loss_load_balancing(logits)
        # elif self.routing_type == "seq_aux_loss":
        #     scores, routing_map = self.seq_aux_loss_load_balancing(logits, bsz, seq_length)
        # elif self.routing_type == "none":
        #     # A naive top-k routing without load balancing
        #     scores, routing_map, _ = topk_softmax_with_capacity(
        #         logits,
        #         self.topk,
        #         capacity_factor=self.config.moe_expert_capacity_factor,
        #         pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
        #         drop_policy=self.config.moe_token_drop_policy,
        #         use_pre_softmax=self.config.moe_router_pre_softmax,
        #         num_groups=self.config.moe_router_num_groups,
        #         group_topk=self.config.moe_router_group_topk,
        #         scaling_factor=self.config.moe_router_topk_scaling_factor,
        #         deterministic_mode=self.config.deterministic_mode,
        #         score_function=self.score_function,
        #         expert_bias=self.expert_bias,
        #     )
        # else:
        #     raise ValueError(f"Unsupported MoE routing type: {self.routing_type}")
        # Prevent extra local tokens accumulation on evaluation or activation recomputation
        if self.enable_expert_bias and torch.is_grad_enabled():
            with torch.no_grad():
                self.local_tokens_per_expert += routing_map.sum(dim=0)

        return scores, routing_map, probs

    def forward(self, input: torch.Tensor):
        """
        Forward pass of the router.

        Args:
            input (torch.Tensor): Input tensor.
        """

        # Apply input jitter
        input = self.apply_input_jitter(input)
        logits = self.gating(input)

        scores, routing_map, probs= self.routing(logits)

        return scores, routing_map, probs