# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

from abc import ABC, abstractmethod

import torch


from megatron.core import parallel_state, tensor_parallel
from megatron.core.transformer.mlp import MLPSubmodules
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.moe.experts import GroupedMLP, SequentialMLP, TEGroupedMLP
from megatron.core.transformer.moe.legacy_a2a_token_dispatcher import MoEAlltoAllSEQTokenDispatcher
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.moe.token_dispatcher import (
    MoEAllGatherTokenDispatcher,
    MoEAlltoAllTokenDispatcher,
)
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.custom_layers.transformer_engine import (
    TEDotProductAttention,
    TELayerNormColumnParallelLinear,
    TERowParallelLinear,
    TERowParallelGroupedLinear,
    TEColumnParallelGroupedLinear,

)
from megatron.core.transformer.spec_utils import build_module
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.custom_layers import transformer_engine
# from megatron.training import print_rank_0

class BaseMoELayer(MegatronModule, ABC):
    """Base class for a mixture of experts layer.

    Args:
        config (TransformerConfig): Configuration object for the transformer model.
    """

    def __init__(self, config: TransformerConfig, layer_number: int = None):
        super(BaseMoELayer, self).__init__(config)
        self.config = config
        self.expert_parallel_size = parallel_state.get_expert_model_parallel_world_size()
        print("############# self.expert_parallel_size", self.expert_parallel_size) # 1
        assert self.expert_parallel_size > 0, "Expected non-negative expert parallel size"

        if self.config.moe_extended_tp:
            self.num_local_experts = self.config.num_moe_experts
            local_expert_indices_offset = 0
        else:
            assert self.config.num_moe_experts % self.expert_parallel_size == 0
            self.num_local_experts = self.config.num_moe_experts // self.expert_parallel_size
            print("############# self.num_local_experts", self.num_local_experts) # 8
            local_expert_indices_offset = (
                parallel_state.get_expert_model_parallel_rank() * self.num_local_experts
            )

        self.local_expert_indices = [
            local_expert_indices_offset + i for i in range(self.num_local_experts)
        ]
        assert all(map(lambda x: x < self.config.num_moe_experts, self.local_expert_indices))
        self.router = None
        self.experts = None
        self.token_dispatcher = None
        self.layer_number = layer_number

    @abstractmethod
    def forward(self, hidden_states):
        """Forward method for the MoE layer."""
        pass

    def set_layer_number(self, layer_number: int):
        """Set the layer number for the MoE layer."""
        self.layer_number = layer_number
        self.router.set_layer_number(layer_number)


class MoELayer(BaseMoELayer):
    """Mixture of experts Layer **currently only supports no token dropping**.

    Args:
        BaseMoELayer (MegatronModule): Base class for MoE layers
    """

    def __init__(
        self, config: TransformerConfig, submodules: MLPSubmodules, layer_number: int = None
    ):
        # print("1. Checking imports:")
        # print("TEColumnParallelGroupedLinear:", TEColumnParallelGroupedLinear)
        # print("TERowParallelGroupedLinear:", TERowParallelGroupedLinear)
        # if config.moe_grouped_gemm:
        #     print("2. Creating new MLPSubmodules")
        #     new_submodules = MLPSubmodules(
        #         linear_fc1=TEColumnParallelGroupedLinear,
        #         linear_fc2=TERowParallelGroupedLinear
        #     )
            # print("3. New submodules created:")
            # print(f"Type of linear_fc1: {type(new_submodules.linear_fc1)}")
            # print(f"Value of linear_fc1: {new_submodules.linear_fc1}")
            # print(f"Type of linear_fc2: {type(new_submodules.linear_fc2)}")
            # print(f"Value of linear_fc2: {new_submodules.linear_fc2}")
            # self.submodules = new_submodules
            # print("4. After assignment:")
            # print(f"Type of self.submodules.linear_fc1: {type(self.submodules.linear_fc1)}")
            # print(f"Value of self.submodules.linear_fc1: {self.submodules.linear_fc1}")
        # else:
        #     self.submodules = submodules

        # print("4. Final submodules:")
        # print("   linear_fc1:", self.submodules.linear_fc1)
        # print("   linear_fc2:", self.submodules.linear_fc2)
        self.submodules = submodules
        
        super(MoELayer, self).__init__(config=config, layer_number=layer_number)
        print("config in MoE layer init", config)
        print("moe_grouped_gemm:", self.config.moe_grouped_gemm)
        self.router = TopKRouter(config=self.config)
        if self.config.moe_grouped_gemm:
            if isinstance(self.submodules, MLPSubmodules):
                
                # print("AAAAAAAAAAAAAAAAAAAAAAAAAAAA")
                print("##################### self.submodules", self.submodules)
                # print("@@@@@@@@@@@@@@@@@@@@@@@ submodules", submodules)
                self.experts = TEGroupedMLP(self.num_local_experts, self.config, self.submodules)
            else:
                # print("BBBBBBBBBBBBBBBBBBBBB")
                self.experts = GroupedMLP(self.num_local_experts, self.config)
        else:
            assert isinstance(self.submodules, MLPSubmodules)
            self.experts = SequentialMLP(self.num_local_experts, self.config, self.submodules)
        # print("############# self.experts", self.experts)
        if config.moe_token_dispatcher_type == "allgather":
            self.token_dispatcher = MoEAllGatherTokenDispatcher(
                self.num_local_experts, self.local_expert_indices, config=self.config
            )
        elif config.moe_token_dispatcher_type == "alltoall":
            self.token_dispatcher = MoEAlltoAllTokenDispatcher(
                self.num_local_experts, self.local_expert_indices, config=self.config
            )
        elif config.moe_token_dispatcher_type == "alltoall_seq":
            self.token_dispatcher = MoEAlltoAllSEQTokenDispatcher(
                self.num_local_experts, self.local_expert_indices, config=self.config
            )
        else:
            raise ValueError(
                f"Unsupported token dispatcher type: {config.moe_token_dispatcher_type}"
            )
        self.moe_layer_recompute = config.moe_layer_recompute

    def forward(self, hidden_states: torch.Tensor):
        if (
            self.training
            and self.config.tensor_model_parallel_size > 1
            and not self.config.sequence_parallel
        ):
            raise ValueError(
                "During training, performance may degrade if MoE and tensor parallelism"
                "are enabled without also enabling sequence parallelism."
            )

        # process MoE
        def custom_forward(hidden_states):
            probs, indices = self.router(hidden_states)
            # TODO add experts routing here
            # Count expert activations
            # expert_counts = torch.zeros(self.config.num_moe_experts, dtype=torch.long, device=indices.device)
            # for b in range(batch_size):
            #     for k in range(num_selected):
            #         expert_counts[indices[b, k]] += 1
                    
            # # Log the results
            # active_experts = (expert_counts > 0).sum().item()
            # total_experts = self.config.num_moe_experts
            # print_rank_0(f"Layer {self.layer_number}: {active_experts}/{total_experts} experts activated")
            # print_rank_0(f"Expert activation counts: {expert_counts.tolist()}")
            (dispatched_input, tokens_per_expert) = self.token_dispatcher.token_permutation(
                hidden_states, probs, indices
            )
            expert_output, mlp_bias = self.experts(dispatched_input, tokens_per_expert)
            output, mlp_bias = self.token_dispatcher.token_unpermutation(expert_output, mlp_bias)
            return output, mlp_bias

        if self.moe_layer_recompute:
            output, mlp_bias = tensor_parallel.checkpoint(custom_forward, False, hidden_states)
        else:
            output, mlp_bias = custom_forward(hidden_states)

        return output, mlp_bias
