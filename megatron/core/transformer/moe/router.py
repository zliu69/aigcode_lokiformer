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
    top_p_sampling_batched_all_sequence,
    save_moe_activation_metrics,
    save_moe_routing_metrics,
    save_moe_efficiency_metrics,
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
        # Check if top-p sampling is enabled
        use_top_p = getattr(self.config, 'moe_router_use_top_p', False)
        top_p_threshold = getattr(self.config, 'moe_router_top_p_threshold', 0.9)
        temperature = getattr(self.config, 'moe_router_temperature', 1.0)
        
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
            use_top_p=use_top_p,
            top_p_threshold=top_p_threshold,
            temperature=temperature,
        )
                
        # 保存激活指标 - 使用当前batch的tokens_per_expert，而不是累积值
        current_tokens_per_expert = routing_map.sum(dim=0)
        save_moe_activation_metrics(
            layer_number=self.layer_number,
            num_layers=self.config.num_layers,
            tokens_per_expert=current_tokens_per_expert,
            routing_probs=probs,
            num_experts=self.num_experts,
            routing_map=routing_map,  # 传入routing_map参数
            sequence_partition_group=None,
        )
        
        # 保存路由指标
        save_moe_routing_metrics(
            layer_number=self.layer_number,
            num_layers=self.config.num_layers,
            routing_probs=probs,
            routing_map=routing_map,
            sequence_partition_group=None,
        )
        

        num_tokens = routing_map.shape[0]
        save_moe_efficiency_metrics(
            layer_number=self.layer_number,
            num_layers=self.config.num_layers,
            num_tokens=num_tokens,
            routing_probs=probs,
            num_experts=self.num_experts,
            tokens_per_expert=current_tokens_per_expert,
            routing_map=routing_map,  # 传入routing_map参数
            sequence_partition_group=None,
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

        # Check if top-p sampling is enabled
        use_top_p = getattr(self.config, 'moe_router_use_top_p', False)
        top_p_threshold = getattr(self.config, 'moe_router_top_p_threshold', 0.9)
        temperature = getattr(self.config, 'moe_router_temperature', 1.0)
        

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
            use_top_p=use_top_p,
            top_p_threshold=top_p_threshold,
            temperature=temperature,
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
        logits = self.apply_z_loss(logits)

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
            # Check if top-p sampling is enabled
            use_top_p = getattr(self.config, 'moe_router_use_top_p', False)
            top_p_threshold = getattr(self.config, 'moe_router_top_p_threshold', 0.9)
            temperature = getattr(self.config, 'moe_router_temperature', 1.0)
            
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
                use_top_p=use_top_p,
                top_p_threshold=top_p_threshold,
                temperature=temperature,
            )
        else:
            raise ValueError(f"Unsupported MoE routing type: {self.routing_type}")
        
        # Save expert activation statistics for logging
        sequence_partition_group = None
        if self.config.moe_token_dispatcher_type == "alltoall_seq":
            sequence_partition_group = parallel_state.get_context_parallel_group()
        elif parallel_state.get_tensor_and_context_parallel_world_size() > 1:
            sequence_partition_group = parallel_state.get_tensor_and_context_parallel_group()
        
        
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
        input = self.apply_input_jitter(input)
        logits = self.gating(input)

        scores, routing_map = self.routing(logits)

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

        # Check if top-p sampling is enabled
        use_top_p = getattr(self.config, 'moe_router_use_top_p', False)
        top_p_threshold = getattr(self.config, 'moe_router_top_p_threshold', 0.9)
        temperature = getattr(self.config, 'moe_router_temperature', 1.0)
        
        # Use topk_with_shared_experts function with top-p support
        topk_masked_gates, topk_map, tokens_per_expert, shared_probs = topk_with_shared_experts(
            logits,
            self.topk,
            self.config.num_shared_experts,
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
            use_top_p=use_top_p,
            top_p_threshold=top_p_threshold,
            temperature=temperature,
        )

        # The topk_with_shared_experts function already handles scaling and returns the required tensors


        # return topk_masked_gates, topk_map, tokens_per_expert, shared_probs

        if self.training:
            # Apply load balancing loss
            # Extract experts logits from the full logits
            experts_logits, _ = torch.tensor_split(logits, (self.num_experts-self.config.num_shared_experts,), dim=1)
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
    #             seqnce_load_balancing_loss_func,
    #             probs=scores,
    #             routing_map=routing_map,
    #             batch_size=bsz,
    #             seq_length=seq_length,
    #             topk=self.topk,
    #         )
    #         probs = self.(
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
        elif self.routing_type == "none":
            # A naive routing without load balancing, supporting top-p
            use_top_p = getattr(self.config, 'moe_router_use_top_p', False)
            top_p_threshold = getattr(self.config, 'moe_router_top_p_threshold', 0.9)
            temperature = getattr(self.config, 'moe_router_temperature', 1.0)
            
            scores, routing_map, tokens_per_expert, probs = topk_with_shared_experts(
                logits,
                self.topk,
                self.config.num_shared_experts,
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
                use_top_p=use_top_p,
                top_p_threshold=top_p_threshold,
                temperature=temperature,
            )
        else:
            raise ValueError(f"Unsupported MoE routing type: {self.routing_type}")

        # Save expert activation statistics for logging
        sequence_partition_group = None
        if self.config.moe_token_dispatcher_type == "alltoall_seq":
            sequence_partition_group = parallel_state.get_context_parallel_group()
        elif parallel_state.get_tensor_and_context_parallel_world_size() > 1:
            sequence_partition_group = parallel_state.get_tensor_and_context_parallel_group()
        
        # 保存激活指标 - 使用当前batch的tokens_per_expert，而不是累积值
        current_tokens_per_expert = routing_map.sum(dim=0)
        save_moe_activation_metrics(
            layer_number=self.layer_number,
            num_layers=self.config.num_layers,
            routing_map=routing_map,
            tokens_per_expert=current_tokens_per_expert,
            num_experts=self.num_experts,
            sequence_partition_group=sequence_partition_group,
        )
        
        save_moe_routing_metrics(
            layer_number=self.layer_number,
            num_layers=self.config.num_layers,
            routing_probs=probs,
            routing_map=routing_map,
            sequence_partition_group=sequence_partition_group,
        )
        
        num_tokens = routing_map.shape[0]
        save_moe_efficiency_metrics(
            layer_number=self.layer_number,
            num_layers=self.config.num_layers,
            num_tokens=num_tokens,
            num_experts=self.num_experts,
            tokens_per_expert=current_tokens_per_expert,
            routing_map=routing_map,  # 传入routing_map参数
            sequence_partition_group=sequence_partition_group,
        )
        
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





class ReLURouter(Router):
    """Route each token to the experts with non-zero relu outputs."""

    def __init__(self, config: TransformerConfig) -> None:
        """Initialize the relu router.

        Args:
            config (TransformerConfig): The configuration for the transformer model.
        """
        super().__init__(config=config)
        self.topk = self.config.moe_router_topk
        # self.target_sparsity = 1 - self.topk / self.num_experts
        self.input_jitter = None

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

    def l1_reg_load_balancing(self, logits: torch.Tensor):
        """Apply load balancing L1 regularization loss to the ReLU output.

        Args:
            logits (torch.Tensor): Logits tensor after gating, shape: [num_tokens, num_experts].

        Returns:
            probs (torch.Tensor): The probabilities of token to experts assignment, shape [num_tokens, num_experts].
            routing_map (torch.Tensor): The mapping of token to experts assignment, shape [num_tokens, num_experts].
        """

        # if torch.rand(1) < 0.0005: 
        #     print("### ReLURouter routing logits: {},\n".format(logits[0]))
        if self.config.moe_router_use_relu2:
            probs = torch.relu(logits) ** 2
            routing_map = probs > 0
            
        else:   
            probs = torch.relu(logits)
            routing_map = probs > 0
        

 
        # masked_logits = torch.where(routing_map, probs, torch.tensor(-1e9, device=probs.device, dtype=probs.dtype))
        # probs = torch.softmax(masked_logits, dim=-1, dtype=torch.float32)
        
 
        # probs = torch.where(routing_map, probs, torch.tensor(0.0, device=probs.device, dtype=probs.dtype))

        if self.training and torch.is_grad_enabled():
            num_local_tokens_per_expert = routing_map.sum(dim=0)
            # Apply l1 regularization
            probs = self.apply_l1_reg(probs, num_local_tokens_per_expert, activation=probs)
            # Record the sparsity of the ReLU output
            sparsity = 1 - routing_map.sum().float() / routing_map.numel()
            self.config.moe_relu_sparsity += sparsity
        return probs, routing_map

    def apply_l1_reg(self, probs: torch.Tensor, num_local_tokens_per_expert: torch.Tensor, activation: torch.Tensor):
        """Apply load balancing L1 regularization loss to the ReLU output.

        Args:
            probs (torch.Tensor): The probs output by the router for each token.
                [num_tokens, num_experts]
            num_local_tokens_per_expert (torch.Tensor): The number of tokens per expert.
                [num_experts]
            activation (torch.Tensor): The activation tensor to attach the gradient function to.

        Returns:
            torch.Tensor: The activation tensor with the attached gradient function.
        """
        l1_reg_coeff = self.config.moe_relu_l1_reg_coeff.item()

        sequence_partition_group = None
        if self.config.moe_token_dispatcher_type == "alltoall_seq":
            sequence_partition_group = parallel_state.get_context_parallel_group()
            l1_reg_coeff /= parallel_state.get_tensor_model_parallel_world_size()
        else:
            sequence_partition_group = parallel_state.get_tensor_and_context_parallel_group()

        # L1 regularization with load balancing shares the same formula with switch load balancing loss:
        # l1_reg = sum((probs_per_expert/num_tokens) *
        # (tokens_per_expert/(num_tokens*topk))) * num_experts * l1_reg_coeff.
        l1_reg = switch_load_balancing_loss_func(
            probs,
            num_local_tokens_per_expert,
            self.topk,
            l1_reg_coeff,
            sequence_partition_group=sequence_partition_group,
        )

        save_to_aux_losses_tracker(
            "l1_reg_loss",
            l1_reg / l1_reg_coeff,
            self.layer_number,
            self.config.num_layers,
            reduce_group=sequence_partition_group,
        )
        activation = MoEAuxLossAutoScaler.apply(activation, l1_reg)
        return activation

    def routing(self, logits: torch.Tensor):
        """ReLU routing function

        Args:
            logits (torch.Tensor): Logits tensor after gating, shape: [num_tokens, num_experts].

        Returns:
            probs (torch.Tensor): The probabilities of token to experts assignment, shape [num_tokens, num_experts].
            routing_map (torch.Tensor): The mapping of token to experts assignment, shape [num_tokens, num_experts].
        """
        logits = logits.view(-1, self.config.num_moe_experts)

        if self.config.moe_token_dispatcher_type == "alltoall_seq":
            # Gather the logits from the TP region
            logits = gather_from_sequence_parallel_region(logits)

        scores, routing_map = self.l1_reg_load_balancing(logits)

        # Save expert activation statistics for logging
        sequence_partition_group = None
        if self.config.moe_token_dispatcher_type == "alltoall_seq":
            sequence_partition_group = parallel_state.get_context_parallel_group()
        elif parallel_state.get_tensor_and_context_parallel_world_size() > 1:
            sequence_partition_group = parallel_state.get_tensor_and_context_parallel_group()

        current_tokens_per_expert = routing_map.sum(dim=0)
        save_moe_activation_metrics(
            layer_number=self.layer_number,
            num_layers=self.config.num_layers,
            routing_map=routing_map,
            tokens_per_expert=current_tokens_per_expert,
            num_experts=self.num_experts,
            routing_probs=scores,
            sequence_partition_group=sequence_partition_group,
        )

        save_moe_routing_metrics(
            layer_number=self.layer_number,
            num_layers=self.config.num_layers,
            routing_probs=scores,
            routing_map=routing_map,
            sequence_partition_group=sequence_partition_group,
        )


        return scores, routing_map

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
        ##v3
        if hasattr(self.config, 'moe_router_layer_norm') and self.config.moe_router_layer_norm:
            self.layer_norm = torch.nn.LayerNorm(logits.shape[-1], elementwise_affine=True)
            logits = self.layer_norm(logits.to(dtype=self.config.params_dtype))

        scores, routing_map = self.routing(logits)

        return scores, routing_map


class DualReLURouter(Router):
    """Dual ReLU Router with separate training and inference routers.
    
    This router implements a dual-router architecture where:
    - Training mode: Uses router_train for expert selection and router_infer for regularization loss
    - Inference mode: Configurable routing strategy (infer_router, train_router, topk, topp)
    
    The dual-router design ensures:
    1. During training: All experts get sufficient gradients through router_train
    2. During inference: Flexible routing strategy selection for optimal performance
    3. Regularization: router_infer learns sparse selection strategy through L1 regularization
    
    Inference routing strategies (controlled by moe_inference_routing_strategy):
    - 'infer_router': Use router_infer with ReLU activation (default)
    - 'train_router': Use router_train with ReLU activation
    - 'topk': Use router_infer with top-k selection
    - 'topp': Use router_infer with top-p sampling
    """

    def __init__(self, config: TransformerConfig) -> None:
        """Initialize the dual relu router.

        Args:
            config (TransformerConfig): The configuration for the transformer model.
        """
        super().__init__(config=config)
        self.topk = self.config.moe_router_topk
        self.input_jitter = None
        

        if hasattr(self, 'weight'):
            delattr(self, 'weight')
        

        self.router_train = self._create_router_module()
        self.router_infer = self._create_router_module()
        
        # 将两个router模块注册为子模块，确保参数正确管理
        self.add_module('router_train', self.router_train)
        self.add_module('router_infer', self.router_infer)
        
        self.inference_routing_strategy = getattr(config, 'moe_inference_routing_strategy', 'infer_router')
        # 可选值: 'infer_router', 'topk', 'topp', 'train_router'

    def _create_router_module(self):
        """创建一个独立的路由器模块，包含独立的权重"""
        # 创建独立的权重参数
        weight = torch.nn.Parameter(
            torch.empty((self.num_experts, self.config.hidden_size), dtype=torch.float32)
        )
        if self.config.perform_initialization:
            self.config.init_method(weight)
        weight.data = weight.data.to(dtype=self.config.params_dtype)
        setattr(weight, 'sequence_parallel', self.config.sequence_parallel)
        
        # 创建一个继承自nn.Module的类，确保参数正确注册
        class RouterModule(torch.nn.Module):
            def __init__(self, weight):
                super().__init__()
                self.weight = weight
        
        router_module = RouterModule(weight)
        return router_module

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

    def gating(self, input: torch.Tensor):
        """Forward pass of the router gate (for compatibility with base class).
        This method is overridden in DualReLURouter to use router_train by default.

        Args:
            input (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Logits tensor from router_train.
        """
        return self.gating_with_router(input, self.router_train)

    def gating_with_router(self, input: torch.Tensor, router_module):
        """Forward pass of a specific router gate.

        Args:
            input (torch.Tensor): Input tensor.
            router_module: The router module to use for gating.

        Returns:
            torch.Tensor: Logits tensor.
        """
        if router_module.weight.device.type == 'cpu':
            # move weights to GPU
            router_module.weight.data = router_module.weight.data.to(device=torch.cuda.current_device())
        # Convert to specified datatype for routing computation if enabled
        router_dtype = input.dtype
        if self.config.moe_router_dtype == 'fp32':
            router_dtype = torch.float32
        elif self.config.moe_router_dtype == 'fp64':
            router_dtype = torch.float64
        logits = torch.nn.functional.linear(input.to(router_dtype), router_module.weight.to(router_dtype))

        if hasattr(self.config, 'moe_router_layer_norm') and self.config.moe_router_layer_norm:

            self.layer_norm = torch.nn.LayerNorm(logits.shape[-1], elementwise_affine=True)
            logits = self.layer_norm(logits)

        return logits

    def compute_relu_outputs(self, logits: torch.Tensor, router_name: str = "train"):
        """Compute ReLU outputs for a given router.

        Args:
            logits (torch.Tensor): Logits tensor after gating, shape: [num_tokens, num_experts].
            router_name (str): Name of the router ("train" or "infer").

        Returns:
            probs (torch.Tensor): The probabilities of token to experts assignment.
            routing_map (torch.Tensor): The mapping of token to experts assignment.
        """
        if self.config.moe_router_use_relu2:
            probs = torch.relu(logits) ** 2
            routing_map = probs > 0
        else:   
            probs = torch.relu(logits)
            routing_map = probs > 0

        return probs, routing_map

    def compute_inference_routing(self, input: torch.Tensor):
        """Compute routing for inference based on the configured strategy.
        
        Args:
            input (torch.Tensor): Input tensor.
            
        Returns:
            scores (torch.Tensor): The probabilities for expert selection.
            routing_map (torch.Tensor): The routing map for expert selection.
        """
        if self.inference_routing_strategy == 'infer_router':
            # 使用router_infer进行推理
            infer_logits = self.gating_with_router(input, self.router_infer)
            infer_logits = infer_logits.view(-1, self.config.num_moe_experts)
            
            if self.config.moe_token_dispatcher_type == "alltoall_seq":
                infer_logits = gather_from_sequence_parallel_region(infer_logits)
            
            scores, routing_map = self.compute_relu_outputs(infer_logits, "infer")
            
        elif self.inference_routing_strategy == 'train_router':
            # 使用router_train进行推理
            train_logits = self.gating_with_router(input, self.router_train)
            train_logits = train_logits.view(-1, self.config.num_moe_experts)
            
            if self.config.moe_token_dispatcher_type == "alltoall_seq":
                train_logits = gather_from_sequence_parallel_region(train_logits)
            
            scores, routing_map = self.compute_relu_outputs(train_logits, "train")
            
        elif self.inference_routing_strategy == 'topk':
            # 使用top-k策略进行推理
            logits = self.gating_with_router(input, self.router_train)
            logits = logits.view(-1, self.config.num_moe_experts)
            
            if self.config.moe_token_dispatcher_type == "alltoall_seq":
                logits = gather_from_sequence_parallel_region(logits)
            
            # 使用top-k softmax
            scores = torch.softmax(logits, dim=-1, dtype=torch.float32)
            _, indices = torch.topk(scores, k=self.topk, dim=1)
            routing_map = torch.zeros_like(scores).int().scatter(1, indices, 1).bool()
            scores = scores * routing_map
            
        elif self.inference_routing_strategy == 'topp':
            # 使用top-p策略进行推理
            logits = self.gating_with_router(input, self.router_infer)
            logits = logits.view(-1, self.config.num_moe_experts)
            
            if self.config.moe_token_dispatcher_type == "alltoall_seq":
                logits = gather_from_sequence_parallel_region(logits)
            

            top_p_threshold = getattr(self.config, 'moe_router_top_p_threshold', 0.9)
            temperature = getattr(self.config, 'moe_router_temperature', 1.0)
            

            scores, routing_map, _ = top_p_sampling_batched_all_sequence(
                logits,
                top_p_threshold=top_p_threshold,
                temperature=temperature,
                num_experts=self.num_experts
            )

        else:
            raise ValueError(f"Unsupported inference routing strategy: {self.inference_routing_strategy}")
            
        return scores, routing_map

    def apply_l1_reg(self, probs: torch.Tensor, num_local_tokens_per_expert: torch.Tensor, activation: torch.Tensor):
        """Apply load balancing L1 regularization loss to the ReLU output.

        Args:
            probs (torch.Tensor): The probs output by the router for each token.
                [num_tokens, num_experts]
            num_local_tokens_per_expert (torch.Tensor): The number of tokens per expert.
                [num_experts]
            activation (torch.Tensor): The activation tensor to attach the gradient function to.

        Returns:
            torch.Tensor: The activation tensor with the attached gradient function.
        """
        l1_reg_coeff = self.config.moe_relu_l1_reg_coeff.item()

        sequence_partition_group = None
        if self.config.moe_token_dispatcher_type == "alltoall_seq":
            sequence_partition_group = parallel_state.get_context_parallel_group()
            l1_reg_coeff /= parallel_state.get_tensor_model_parallel_world_size()
        else:
            sequence_partition_group = parallel_state.get_tensor_and_context_parallel_group()

        # L1 regularization with load balancing shares the same formula with switch load balancing loss:
        # l1_reg = sum((probs_per_expert/num_tokens) *
        # (tokens_per_expert/(num_tokens*topk))) * num_experts * l1_reg_coeff.
        l1_reg = switch_load_balancing_loss_func(
            probs,
            num_local_tokens_per_expert,
            self.topk,
            l1_reg_coeff,
            sequence_partition_group=sequence_partition_group,
        )

        save_to_aux_losses_tracker(
            "l1_reg_loss",
            l1_reg / l1_reg_coeff,
            self.layer_number,
            self.config.num_layers,
            reduce_group=sequence_partition_group,
        )
        activation = MoEAuxLossAutoScaler.apply(activation, l1_reg)
        return activation

    def routing(self, logits: torch.Tensor):
        """Dual ReLU routing function

        Args:
            logits (torch.Tensor): Logits tensor from router_train.

        Returns:
            train_scores (torch.Tensor): The probabilities from router_train for expert selection.
            train_routing_map (torch.Tensor): The routing map from router_train.
            infer_probs (torch.Tensor): The probabilities from router_infer for regularization (internal use only).
            infer_routing_map (torch.Tensor): The routing map from router_infer (internal use only).
        """
        # 计算router_train的输出（用于专家选择）
        train_scores, train_routing_map = self.compute_relu_outputs(logits, "train")
        
        # 计算router_infer的输出（用于正则化）
        # 使用保存的输入重新计算infer_logits
        infer_logits = self.gating_with_router(self._last_input, self.router_infer)
        infer_logits = infer_logits.view(-1, self.config.num_moe_experts)
        
        if self.config.moe_token_dispatcher_type == "alltoall_seq":
            infer_logits = gather_from_sequence_parallel_region(infer_logits)
            
        infer_probs, infer_routing_map = self.compute_relu_outputs(infer_logits, "infer")

        # 在训练时应用L1正则化到router_infer的输出
        if self.training and torch.is_grad_enabled():
            num_local_tokens_per_expert = infer_routing_map.sum(dim=0)
            # 应用l1正则化到infer_probs
            infer_probs = self.apply_l1_reg(infer_probs, num_local_tokens_per_expert, activation=infer_probs)
            # 记录稀疏度
            sparsity = 1 - infer_routing_map.sum().float() / infer_routing_map.numel()
            self.config.moe_relu_sparsity += sparsity

        # 保存专家激活统计信息用于日志记录
        sequence_partition_group = None
        if self.config.moe_token_dispatcher_type == "alltoall_seq":
            sequence_partition_group = parallel_state.get_context_parallel_group()
        elif parallel_state.get_tensor_and_context_parallel_world_size() > 1:
            sequence_partition_group = parallel_state.get_tensor_and_context_parallel_group()

        # 使用train_routing_map进行指标记录（因为这是实际用于专家选择的）
        current_tokens_per_expert = train_routing_map.sum(dim=0)
        save_moe_activation_metrics(
            layer_number=self.layer_number,
            num_layers=self.config.num_layers,
            routing_map=train_routing_map,
            tokens_per_expert=current_tokens_per_expert,
            num_experts=self.num_experts,
            routing_probs=train_scores,
            sequence_partition_group=sequence_partition_group,
        )

        save_moe_routing_metrics(
            layer_number=self.layer_number,
            num_layers=self.config.num_layers,
            routing_probs=train_scores,
            routing_map=train_routing_map,
            sequence_partition_group=sequence_partition_group,
        )

        return train_scores, train_routing_map, infer_probs, infer_routing_map

    def forward(self, input: torch.Tensor):
        """
        Forward pass of the dual router.

        Args:
            input (torch.Tensor): Input tensor.

        Returns:
            scores (torch.Tensor): The probabilities for expert selection.
            routing_map (torch.Tensor): The routing map for expert selection.
        """
        self.hidden = input.shape[-1]

        self._last_input = input
        
        # 应用输入抖动
        input = self.apply_input_jitter(input)
        
        if not self.training:

            scores, routing_map = self.compute_inference_routing(input)
            
            # 保存指标
            sequence_partition_group = None
            if self.config.moe_token_dispatcher_type == "alltoall_seq":
                sequence_partition_group = parallel_state.get_context_parallel_group()
            elif parallel_state.get_tensor_and_context_parallel_world_size() > 1:
                sequence_partition_group = parallel_state.get_tensor_and_context_parallel_group()

            current_tokens_per_expert = routing_map.sum(dim=0)
            save_moe_activation_metrics(
                layer_number=self.layer_number,
                num_layers=self.config.num_layers,
                routing_map=routing_map,
                tokens_per_expert=current_tokens_per_expert,
                num_experts=self.num_experts,
                routing_probs=scores,
                sequence_partition_group=sequence_partition_group,
            )

            save_moe_routing_metrics(
                layer_number=self.layer_number,
                num_layers=self.config.num_layers,
                routing_probs=scores,
                routing_map=routing_map,
                sequence_partition_group=sequence_partition_group,
            )
            
            return scores, routing_map
        else:
            # 训练时确保两个router都参与计算
            train_logits = self.gating_with_router(input, self.router_train)
            train_logits = train_logits.view(-1, self.config.num_moe_experts)
            
            if self.config.moe_token_dispatcher_type == "alltoall_seq":
                train_logits = gather_from_sequence_parallel_region(train_logits)
            
            # 确保router_infer也参与计算，即使只用于正则化
            # 这样可以确保其参数获得梯度
            infer_logits = self.gating_with_router(input, self.router_infer)
            infer_logits = infer_logits.view(-1, self.config.num_moe_experts)
            
            if self.config.moe_token_dispatcher_type == "alltoall_seq":
                infer_logits = gather_from_sequence_parallel_region(infer_logits)
            
            # 计算两个router的输出
            train_scores, train_routing_map = self.compute_relu_outputs(train_logits, "train")
            infer_probs, infer_routing_map = self.compute_relu_outputs(infer_logits, "infer")
            
            # 在训练时应用L1正则化到router_infer的输出
            if torch.is_grad_enabled():
                num_local_tokens_per_expert = infer_routing_map.sum(dim=0)
                # 应用l1正则化到infer_probs，确保梯度回传
                infer_probs = self.apply_l1_reg(infer_probs, num_local_tokens_per_expert, activation=infer_probs)
                # 记录稀疏度
                sparsity = 1 - infer_routing_map.sum().float() / infer_routing_map.numel()
                self.config.moe_relu_sparsity += sparsity
                
                # 确保router_infer的参数参与梯度计算，但只通过正则化损失更新
                # 使用detach()来阻止主要梯度流，只保留正则化梯度
                if infer_probs.requires_grad:
                    # 将infer_probs添加到计算图中，但使用detach()阻止主要梯度流
                    # 这样infer_probs只通过正则化损失更新
                    train_scores = train_scores + 0.0 * infer_probs
            
            # 保存指标
            sequence_partition_group = None
            if self.config.moe_token_dispatcher_type == "alltoall_seq":
                sequence_partition_group = parallel_state.get_context_parallel_group()
            elif parallel_state.get_tensor_and_context_parallel_world_size() > 1:
                sequence_partition_group = parallel_state.get_tensor_and_context_parallel_group()

            current_tokens_per_expert = train_routing_map.sum(dim=0)
            save_moe_activation_metrics(
                layer_number=self.layer_number,
                num_layers=self.config.num_layers,
                routing_map=train_routing_map,
                tokens_per_expert=current_tokens_per_expert,
                num_experts=self.num_experts,
                routing_probs=train_scores,
                sequence_partition_group=sequence_partition_group,
            )

            save_moe_routing_metrics(
                layer_number=self.layer_number,
                num_layers=self.config.num_layers,
                routing_probs=train_scores,
                routing_map=train_routing_map,
                sequence_partition_group=sequence_partition_group,
            )

            # 返回train的输出，infer的输出用于内部正则化计算
            return train_scores, train_routing_map
