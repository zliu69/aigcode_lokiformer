# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Union

import torch

from megatron.core import parallel_state, tensor_parallel
from megatron.core.transformer.mlp import MLPSubmodules
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.moe.legacy_a2a_token_dispatcher import MoEAlltoAllSEQTokenDispatcher
from megatron.core.transformer.moe.router import TopKRouter, ReLURouter, DualReLURouter
from megatron.core.transformer.moe.topany_router import TopAnyRouter
from megatron.core.transformer.moe.token_dispatcher import (
    MoEAllGatherTokenDispatcher,
    MoEAlltoAllTokenDispatcher,
)
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import TransformerConfig


@dataclass
class MoESubmodules:
    """MoE Layer Submodule spec"""

    experts: Union[ModuleSpec, type] = None
    shared_experts: Union[ModuleSpec, type] = None


class BaseMoELayer(MegatronModule, ABC):
    """Base class for a mixture of experts layer.

    Args:
        config (TransformerConfig): Configuration object for the transformer model.
    """

    def __init__(self, config: TransformerConfig, layer_number: int = None):
        super(BaseMoELayer, self).__init__(config)
        self.config = config
        self.expert_parallel_size = parallel_state.get_expert_model_parallel_world_size()
        assert self.expert_parallel_size > 0, "Expected non-negative expert parallel size"

        assert self.config.num_moe_experts % self.expert_parallel_size == 0
        self.num_local_experts = self.config.num_moe_experts // self.expert_parallel_size
        local_expert_indices_offset = (
            parallel_state.get_expert_model_parallel_rank() * self.num_local_experts
        )
        print("### self.num_local_experts: {}\n".format(self.num_local_experts))
        self.use_shared_expert = self.config.moe_shared_expert_intermediate_size is not None
        self.shared_expert_overlap = self.config.moe_shared_expert_overlap

        self.local_expert_indices = [
            local_expert_indices_offset + i for i in range(self.num_local_experts)
        ]
        assert all(map(lambda x: x < self.config.num_moe_experts, self.local_expert_indices))
        self.router = None
        self.experts = None
        self.shared_experts = None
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
        self, config: TransformerConfig, submodules: MLPSubmodules = None, layer_number: int = None
    ):
        self.submodules = submodules
        super(MoELayer, self).__init__(config=config, layer_number=layer_number)
        self.moe_layer_recompute = config.moe_layer_recompute

        # Initialize router based on configuration
        router_type = getattr(self.config, 'moe_router_type', 'topk')
        if router_type == 'topany':
            self.router = TopAnyRouter(config=self.config)
        elif router_type == 'topk':
            self.router = TopKRouter(config=self.config)
        elif router_type == 'relu':
            self.router = ReLURouter(config=self.config)
        elif router_type == 'dual':
            self.router = DualReLURouter(config=self.config)


        # Initialize token dispatcher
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

        # Initialize experts
        self.experts = build_module(self.submodules.experts, self.num_local_experts, self.config)

        # Initialize shared experts
        if self.use_shared_expert:
            self.shared_experts = build_module(self.submodules.shared_experts, config=self.config)
            if self.shared_expert_overlap:
                self.token_dispatcher.set_shared_experts(self.shared_experts)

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

        # # === OURS: 动态专家调整逻辑 ===
        # # 每隔一定步数进行专家调整
        # if self.training and hasattr(self, '_step_count'):
        #     self._step_count += 1
        # else:
        #     self._step_count = 0
            
        # # 参考代码的路由记录周期逻辑
        # if_begin_record_routing = False
        # if_end_record_routing = False
        
        # # 每300步为一个周期，其中第1个阶段记录路由，第2个阶段进行专家调整
        # if self._step_count % 200 == 0 and (self._step_count // 200) % 3 == 1:
        #     if_begin_record_routing = True
        #     if_end_record_routing = False
        #     #print('Start record routing at {}'.format(self._step_count))
        # elif self._step_count % 200 == 0 and (self._step_count // 200) % 3 == 2:
        #     if_begin_record_routing = False
        #     if_end_record_routing = True
        #     #print('Update experts at {}'.format(self._step_count))
        # else:
        #     if_begin_record_routing = False
        #     if_end_record_routing = False
            
        # # 开始记录路由
        # if if_begin_record_routing:
        #     self.begin_record_routing()
            
        # # 结束记录路由并进行专家调整
        # if if_end_record_routing:
        #     self.adaptive_update_experts()
        #     self.end_record_routing()

        # # process MoE
        def custom_forward(hidden_states):
            probs, routing_map = self.router(hidden_states)
            (dispatched_input, tokens_per_expert) = self.token_dispatcher.token_permutation(
                hidden_states, probs, routing_map
            )
            expert_output, mlp_bias = self.experts(dispatched_input, tokens_per_expert)
            output, mlp_bias = self.token_dispatcher.token_unpermutation(expert_output, mlp_bias)
            if self.use_shared_expert and not self.shared_expert_overlap:
                # if shared_expert_overlap is True, the expert calculation happens in
                # the token_dispatcher to overlap communications and computations
                output += self.shared_experts(hidden_states)
            return output, mlp_bias

        if self.moe_layer_recompute:
            output, mlp_bias = tensor_parallel.checkpoint(custom_forward, False, hidden_states)
        else:
            output, mlp_bias = custom_forward(hidden_states)

        return output, mlp_bias

    # # === OURS: 动态专家调整功能 ===
    # def begin_record_routing(self):
    #     """开始记录路由信息，用于动态专家调整"""
    #     if hasattr(self.router, 'begin_record_routing'):
    #         self.router.begin_record_routing()

    # def end_record_routing(self):
    #     """结束记录路由信息"""
    #     if hasattr(self.router, 'end_record_routing'):
    #         self.router.end_record_routing()

    # def remove_experts(self):
    #     """
    #     移除使用率低的专家
    #     基于路由记录，将使用率低于阈值的专家标记为非活跃状态
    #     """
    #     if hasattr(self.router, 'remove_experts'):
    #         self.router.remove_experts()

    # def add_experts(self):
    #     """
    #     添加新的专家
    #     基于未路由样本的特征，激活新的专家来处理这些样本
    #     """
    #     if hasattr(self.router, 'add_experts'):
    #         self.router.add_experts()

    # def adaptive_update_experts(self):
    #     """
    #     自适应更新专家数量
    #     结合移除和添加操作，实现动态专家数量调整
    #     """
    #     if hasattr(self.router, 'adaptive_update_experts'):
    #         self.router.adaptive_update_experts()