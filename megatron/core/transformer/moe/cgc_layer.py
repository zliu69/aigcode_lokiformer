# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

from abc import ABC, abstractmethod

import torch

from dataclasses import dataclass
from typing import Optional, Tuple, Union

from megatron.core import parallel_state, tensor_parallel
from megatron.core.transformer.mlp import MLPSubmodules
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.moe.experts import GroupedMLP, SequentialMLP, TEGroupedMLP
from megatron.core.transformer.moe.legacy_a2a_token_dispatcher import MoEAlltoAllSEQTokenDispatcher
from megatron.core.transformer.moe.router import TopKRouter, CGCTopKRouter, SharedTopKRouter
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
from megatron.core.transformer.moe.moe_utils import (
    save_to_aux_losses_tracker,
)
from megatron.core.transformer.identity_op import IdentityFuncOp, IdentityOp
from megatron.core.tensor_parallel import (
    get_cuda_rng_tracker,
    get_data_parallel_rng_tracker_name,
)

@dataclass
class CGCSubmodules:
    experts: Union[ModuleSpec, type] = None
    share_mlp: Union[ModuleSpec, type] = None
    # expert_output_layernorm: Union[ModuleSpec, type] = IdentityOp


class BaseCGCLayer(MegatronModule, ABC):
    """Base class for a mixture of experts layer.

    Args:
        config (TransformerConfig): Configuration object for the transformer model.
    """

    def __init__(self, config: TransformerConfig, layer_number: int = None):
        super(BaseCGCLayer, self).__init__(config)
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
        self.routers_dict = None
        self.cgc_router = None
        self.experts = None
        self.token_dispatcher = None
        self.layer_norm = None
        self.layer_number = layer_number

    @abstractmethod
    def forward(self, hidden_states):
        """Forward method for the MoE layer."""
        pass

    def set_layer_number(self, layer_number: int):
        """Set the layer number for the MoE layer."""
        self.layer_number = layer_number
        for router in self.routers_dict.values():
            router.set_layer_number(layer_number)
        # self.router.set_layer_number(layer_number)
        self.cgc_router.set_layer_number(layer_number)


class CGCLayer(BaseCGCLayer):
    """Mixture of experts Layer **currently only supports no token dropping**.

    Args:
        BaseCGCLayer (MegatronModule): Base class for MoE layers
    """

    def __init__(
        self, config: TransformerConfig, submodules: CGCSubmodules, layer_number: int = None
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
        
        super(CGCLayer, self).__init__(config=config, layer_number=layer_number)
        # print("config in MoE layer init", config)
        # print("moe_grouped_gemm:", self.config.moe_grouped_gemm)
        self.num_experts_per_group = self.config.num_moe_experts // self.config.cgc_experts_groups
        # print("cgc num exps per group: {}\n".format(self.num_experts_per_group))
        # self.router = CGCTopKRouter(config=self.config, level='experts', num_experts=self.num_experts_per_group)
        self.routers_dict = torch.nn.ModuleDict( {
                        "groups_{}".format(idx): SharedTopKRouter(
                            config=self.config, 
                            # level='experts', 
                            num_experts=self.num_experts_per_group + self.config.shared_experts_num) for idx in range(self.config.cgc_experts_groups)
                        }  
                    ) 
        self.group_name_map = {}
        for idx in range(self.config.cgc_experts_groups + 1):
            self.group_name_map["groups_{}".format(idx)] = idx 
        self.cgc_router = CGCTopKRouter(config=self.config, level='groups', num_experts=self.config.cgc_experts_groups)
        if self.config.moe_grouped_gemm:
            if isinstance(self.submodules.experts, MLPSubmodules):
                
                # print("AAAAAAAAAAAAAAAAAAAAAAAAAAAA")
                print("##################### self.submodules", self.submodules.experts)
                # print("@@@@@@@@@@@@@@@@@@@@@@@ submodules", submodules)
                self.experts = TEGroupedMLP(self.num_local_experts, self.config, self.submodules.experts)
            else:
                # print("BBBBBBBBBBBBBBBBBBBBB")
                self.experts = GroupedMLP(self.num_local_experts, self.config)
        else:
            assert isinstance(self.submodules, MLPSubmodules)
            self.experts = SequentialMLP(self.num_local_experts, self.config, self.submodules.experts)
        self.shared_experts_dict = torch.nn.ModuleDict( {
                        "shared_experts_{}".format(idx): build_module(
                            submodules.share_mlp,
                            config=self.config,
                            # is_expert=False, input_size=self.config.hidden_size
                            ) for idx in range(self.config.shared_experts_num)
                        }  
                    )
        # if self.config.moe_grouped_gemm:
        #     if isinstance(self.submodules.experts, MLPSubmodules):
                
        #         # print("AAAAAAAAAAAAAAAAAAAAAAAAAAAA")
        #         print("##################### self.submodules", self.submodules.experts)
        #         # print("@@@@@@@@@@@@@@@@@@@@@@@ submodules", submodules)
        #         self.experts = TEGroupedMLP(self.num_local_experts, self.config, self.submodules.experts)
        #     else:
        #         # print("BBBBBBBBBBBBBBBBBBBBB")
        #         self.experts = GroupedMLP(self.num_local_experts, self.config)
        # else:
        #     assert isinstance(self.submodules.experts, MLPSubmodules)
        #     self.experts = SequentialMLP(self.num_local_experts, self.config, self.submodules.experts)
        # ### share expert
        # self.share_expert = build_module(self.submodules.share_mlp, self.config, is_expert=False)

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
        # self.layer_norm = build_module(
        #     submodules.expert_output_layernorm,
        #     config=self.config,
        #     hidden_size=self.config.hidden_size,
        #     eps=self.config.layernorm_epsilon,
        # )
        if self.config.moe_output_connection_type == "cat":
            # Initialize the gate weights.
            self.weight = torch.nn.Parameter(
                torch.empty((self.config.hidden_size, (self.config.moe_router_topk + self.config.shared_experts_num) * self.config.hidden_size), dtype=torch.float32)
            )
            if config.perform_initialization:
                if get_cuda_rng_tracker().is_initialized():
                    with get_cuda_rng_tracker().fork(get_data_parallel_rng_tracker_name()):
                        config.init_method(self.weight)
            else:
                config.init_method(self.weight)
            self.weight.data = self.weight.data.to(dtype=config.params_dtype)
            setattr(self.weight, 'sequence_parallel', config.sequence_parallel)
        if self.config.experts_output_selector:
            # Initialize the gate weights.
            self.experts_output_selector_weight = torch.nn.Parameter(
                torch.empty((self.config.hidden_size, self.config.hidden_size), dtype=torch.float32)
            )
            if config.perform_initialization:
                if get_cuda_rng_tracker().is_initialized():
                    with get_cuda_rng_tracker().fork(get_data_parallel_rng_tracker_name()):
                        config.init_method(self.experts_output_selector_weight)
            else:
                config.init_method(self.experts_output_selector_weight)
            self.experts_output_selector_weight.data = self.experts_output_selector_weight.data.to(dtype=config.params_dtype)
            setattr(self.experts_output_selector_weight, 'sequence_parallel', config.sequence_parallel)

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

        # process CGC
        B, T, D = hidden_states.size()
        group_probs, group_indices = self.cgc_router(hidden_states)
        # print("### cgc layer group_probs shape: {},\n group_indices shape: {}".format(group_probs.size(), group_indices.size()))
        # print("### cgc layer group_probs: {},\n group_indices: {}".format(group_probs, group_indices))
        mask = torch.zeros((group_probs.size(0), self.config.cgc_experts_groups), device=group_probs.device, dtype=group_probs.dtype)
        # print("### cgc layer mask shape: {}\n".format(mask.shape))
        combine_weights = mask.scatter_(1, group_indices, group_probs)
        # print("### cgc layer combine_weights shape: {}\n combine_weights: {}\n".format(combine_weights.shape,combine_weights))
        combine_weights_lst = combine_weights.permute(1, 0).chunk(self.config.cgc_experts_groups, dim=0)
        probs_result = []
        for group_name, router in self.routers_dict.items():
            probs, _ = router(hidden_states)
            group_weight = combine_weights_lst[self.group_name_map[group_name]].permute(1, 0)
            # print("### cgc layer group_name: {}\n group_weight shape: {},\n cgroup_weight: {}\n".format(group_name, group_weight.shape, group_weight))
            # print("### cgc layer group_name: {}\n probs shape: {},\n probs: {}\n".format(group_name, probs.shape, probs))
            # probs_result.append(torch.sqrt(group_weight * probs))
            # probs_result.append(group_weight * probs)
            # probs_result.append(group_weight * probs)
            probs_result.append((group_weight + probs) / 2)
        # cgc_probs = torch.sqrt(probs * group_probs)
        # cgc_probs = probs * group_probs
        cgc_probs = torch.stack(probs_result).sum(0) # (num_groups, tokens, topk) -> (tokens, topk)
        experts_probs, shared_probs = torch.tensor_split(cgc_probs, (self.config.moe_router_topk,), dim=-1)
        
        # print("### moe v2 experts_probs: {}\n experts_probs shape: {},\n".format(experts_probs, experts_probs.shape))

        # print("### moe v2 shared_probs: {}\n shared_probs shape: {},\n".format(shared_probs, shared_probs.shape))

        shared_probs_chunks = shared_probs.permute(1, 0).chunk(self.config.shared_experts_num, dim=0)
        # print("### moe v2 shared_probs_chunks: {}\n shared_probs_chunks shape: {},\n".format(shared_probs_chunks, len(shared_probs_chunks)))

        shared_experts_result = []
        for share_expert_prob, share_expert in zip(shared_probs_chunks, self.shared_experts_dict.values()):
            # probs, _ = router(hidden_states)
            # group_weight = combine_weights_lst[self.group_name_map[group_name]]
            # print("### moe v2 layer hidden_states: {}\n hidden_states shape: {},\n".format(hidden_states, hidden_states.shape))
            # print("### moe v2 share_expert {}\n".format(share_expert))

            share_exp_output = share_expert(hidden_states)[0]
            # print("### moe v2 layer share exp output: {}\n share exp output shape: {},\n".format(share_exp_output, share_exp_output.shape))
            res = share_exp_output.view(-1, self.config.hidden_size) * share_expert_prob.permute(1, 0)
            # print("### share_exp_output.view(-1, self.config.hidden_size) * share_expert_prob.permute(1, 0) : {}\n".format(res.shape))
            shared_experts_result.append(res)

        # print("### moe v2 layer shared_experts_result: {}\n shared_experts_result[0] shape: {},\n shared_experts_result len : {}\n".format(shared_experts_result, shared_experts_result[0].shape, len(shared_experts_result)))

        indices = torch.arange(0, self.num_experts_per_group, 1, device=experts_probs.device, dtype=torch.int64).expand(group_probs.size(0), self.num_experts_per_group).contiguous()
        cgc_indices = group_indices * self.num_experts_per_group + indices
        # print("### cgc layer cgc probs: {},\n cgc indices: {}".format(cgc_probs, cgc_indices))
        def custom_forward(probs, indices):
            
            # print("### cgc layer cgc probs shape: {},\n cgc indices shape: {}".format(cgc_probs.size(), cgc_indices.size()))
            
            # sequence_partition_group = None
            # # if self.config.moe_token_dispatcher_type == "alltoall_seq":
            # #     sequence_partition_group = parallel_state.get_context_parallel_group()
            # #     moe_aux_loss_coeff /= parallel_state.get_tensor_model_parallel_world_size()
            # # else:
            # sequence_partition_group = parallel_state.get_tensor_and_context_parallel_group()
            # tokens_per_expert_local = torch.bincount(cgc_indices.view(-1), minlength=self.config.num_moe_experts)
            # for exp_id in range(self.config.num_moe_experts):
            #     save_to_aux_losses_tracker(
            #         name="cgc_expert_{}_tokens_num".format(exp_id),
            #         loss=tokens_per_expert_local[exp_id],
            #         layer_number=self.layer_number,
            #         num_layers=self.config.num_layers,
            #         avg_group=sequence_partition_group,
            #     )
            # print("### cgc layer cgc_probs shape: {},\n cgc_indices shape: {}".format(cgc_probs.size(), cgc_indices.size()))
            # print("### cgc layer cgc_probs: {},\n cgc_indices: {}".format(cgc_probs, cgc_indices))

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
            output, mlp_bias = tensor_parallel.checkpoint(custom_forward, False, experts_probs, cgc_indices)
        else:
            output, mlp_bias = custom_forward(experts_probs, cgc_indices)

        shared_experts_ouput = torch.stack(shared_experts_result).sum(0).reshape(output.size(0), output.size(1), -1) 
        # print("### moe v2 layer shared_experts_ouput: {}\n shared_experts_ouput shape: {},\n".format(shared_experts_ouput, shared_experts_ouput.shape))
        
        if self.config.moe_output_connection_type == "stack":
            output = output + shared_experts_ouput
        else:
            output = torch.cat((output, shared_experts_ouput), dim=-1)
            # output = self.layer_norm(output.view(B, T, -1, D)).view(B, T, D * (self.config.moe_router_topk + self.config.shared_experts_num))
            if self.weight.device.type == 'cpu':
            # move weights to GPU
                self.weight.data = self.weight.data.to(device=torch.cuda.current_device())
            output = torch.nn.functional.linear(output, self.weight)
            if self.config.experts_output_selector:
                if self.experts_output_selector_weight.device.type == 'cpu':
                    # move weights to GPU
                    self.experts_output_selector_weight.data = self.experts_output_selector_weight.data.to(device=torch.cuda.current_device())
                output = output * torch.sigmoid(torch.nn.functional.linear(hidden_states, self.experts_output_selector_weight))
        

        return output, mlp_bias
    

# class CGCLayerV2(BaseCGCLayer):
#     """Mixture of experts Layer **currently only supports no token dropping**.

#     Args:
#         BaseCGCLayer (MegatronModule): Base class for MoE layers
#     """

#     def __init__(
#         self, config: TransformerConfig, submodules: CGCSubmodules, layer_number: int = None
#     ):
#         # print("1. Checking imports:")
#         # print("TEColumnParallelGroupedLinear:", TEColumnParallelGroupedLinear)
#         # print("TERowParallelGroupedLinear:", TERowParallelGroupedLinear)
#         # if config.moe_grouped_gemm:
#         #     print("2. Creating new MLPSubmodules")
#         #     new_submodules = MLPSubmodules(
#         #         linear_fc1=TEColumnParallelGroupedLinear,
#         #         linear_fc2=TERowParallelGroupedLinear
#         #     )
#             # print("3. New submodules created:")
#             # print(f"Type of linear_fc1: {type(new_submodules.linear_fc1)}")
#             # print(f"Value of linear_fc1: {new_submodules.linear_fc1}")
#             # print(f"Type of linear_fc2: {type(new_submodules.linear_fc2)}")
#             # print(f"Value of linear_fc2: {new_submodules.linear_fc2}")
#             # self.submodules = new_submodules
#             # print("4. After assignment:")
#             # print(f"Type of self.submodules.linear_fc1: {type(self.submodules.linear_fc1)}")
#             # print(f"Value of self.submodules.linear_fc1: {self.submodules.linear_fc1}")
#         # else:
#         #     self.submodules = submodules

#         # print("4. Final submodules:")
#         # print("   linear_fc1:", self.submodules.linear_fc1)
#         # print("   linear_fc2:", self.submodules.linear_fc2)
#         self.submodules = submodules
        
#         super(CGCLayerV2, self).__init__(config=config, layer_number=layer_number)
#         # print("config in MoE layer init", config)
#         # print("moe_grouped_gemm:", self.config.moe_grouped_gemm)
#         self.num_experts_per_group = self.config.num_moe_experts // self.config.cgc_experts_groups
#         # print("cgc num exps per group: {}\n".format(self.num_experts_per_group))
#         # self.router = CGCTopKRouter(config=self.config, level='experts', num_experts=self.num_experts_per_group)
#         if self.config.shared_experts_num > 1: 
#             self.routers_dict = torch.nn.ModuleDict( {
#                             "groups_{}".format(idx) if idx < self.config.cgc_experts_groups else  "groups_shared": SharedTopKRouter(
#                                 config=self.config, 
#                                 # level='experts', 
#                                 num_experts=self.num_experts_per_group if idx < self.config.cgc_experts_groups else self.config.shared_experts_num,
#                                 topk=self.num_experts_per_group if idx < self.config.cgc_experts_groups else self.config.shared_experts_num,
#                                 ) for idx in range(self.config.cgc_experts_groups + 1)
#                             }  
#                         )
#         else:
#             self.routers_dict = torch.nn.ModuleDict( {
#                             "groups_{}".format(idx): SharedTopKRouter(
#                                 config=self.config, 
#                                 # level='experts', 
#                                 num_experts=self.num_experts_per_group,
#                                 topk=self.num_experts_per_group,
#                                 ) for idx in range(self.config.cgc_experts_groups)
#                             }  
#                         )
#         self.group_name_map = {}
#         for idx in range(self.config.cgc_experts_groups):
#             self.group_name_map["groups_{}".format(idx)] = idx 
#         self.cgc_router = SharedTopKRouter(
#             config=self.config, 
#             # level='experts', 
#             num_experts=self.config.cgc_experts_groups + 1,
#             topk=self.config.cgc_router_topk,
#         )
#         # CGCTopKRouter(config=self.config, level='groups', num_experts=self.config.cgc_experts_groups)
#         if self.config.moe_grouped_gemm:
#             if isinstance(self.submodules.experts, MLPSubmodules):
                
#                 # print("AAAAAAAAAAAAAAAAAAAAAAAAAAAA")
#                 print("##################### self.submodules", self.submodules.experts)
#                 # print("@@@@@@@@@@@@@@@@@@@@@@@ submodules", submodules)
#                 self.experts = TEGroupedMLP(self.num_local_experts, self.config, self.submodules.experts)
#             else:
#                 # print("BBBBBBBBBBBBBBBBBBBBB")
#                 self.experts = GroupedMLP(self.num_local_experts, self.config)
#         else:
#             assert isinstance(self.submodules, MLPSubmodules)
#             self.experts = SequentialMLP(self.num_local_experts, self.config, self.submodules.experts)
        
#         self.shared_experts_dict = torch.nn.ModuleDict( {
#                         "shared_experts_{}".format(idx): build_module(
#                             submodules.share_mlp,
#                             config=self.config,
#                             # is_expert=False, input_size=self.config.hidden_size
#                             ) for idx in range(self.config.shared_experts_num)
#                         }  
#                     )
#         # if self.config.moe_grouped_gemm:
#         #     if isinstance(self.submodules.experts, MLPSubmodules):
                
#         #         # print("AAAAAAAAAAAAAAAAAAAAAAAAAAAA")
#         #         print("##################### self.submodules", self.submodules.experts)
#         #         # print("@@@@@@@@@@@@@@@@@@@@@@@ submodules", submodules)
#         #         self.experts = TEGroupedMLP(self.num_local_experts, self.config, self.submodules.experts)
#         #     else:
#         #         # print("BBBBBBBBBBBBBBBBBBBBB")
#         #         self.experts = GroupedMLP(self.num_local_experts, self.config)
#         # else:
#         #     assert isinstance(self.submodules.experts, MLPSubmodules)
#         #     self.experts = SequentialMLP(self.num_local_experts, self.config, self.submodules.experts)
#         # ### share expert
#         # self.share_expert = build_module(self.submodules.share_mlp, self.config, is_expert=False)

#         # print("############# self.experts", self.experts)
#         if config.moe_token_dispatcher_type == "allgather":
#             self.token_dispatcher = MoEAllGatherTokenDispatcher(
#                 self.num_local_experts, self.local_expert_indices, config=self.config
#             )
#         elif config.moe_token_dispatcher_type == "alltoall":
#             self.token_dispatcher = MoEAlltoAllTokenDispatcher(
#                 self.num_local_experts, self.local_expert_indices, config=self.config
#             )
#         elif config.moe_token_dispatcher_type == "alltoall_seq":
#             self.token_dispatcher = MoEAlltoAllSEQTokenDispatcher(
#                 self.num_local_experts, self.local_expert_indices, config=self.config
#             )
#         else:
#             raise ValueError(
#                 f"Unsupported token dispatcher type: {config.moe_token_dispatcher_type}"
#             )
#         self.moe_layer_recompute = config.moe_layer_recompute
#         self.layer_norm = build_module(
#             submodules.expert_output_layernorm,
#             config=self.config,
#             hidden_size=self.config.hidden_size,
#             eps=self.config.layernorm_epsilon,
#         )
#         if self.config.moe_output_connection_type == "cat":
#             # Initialize the gate weights.
#             self.weight = torch.nn.Parameter(
#                 torch.empty((self.config.hidden_size, (self.config.moe_router_topk + self.config.shared_experts_num) * self.config.hidden_size), dtype=torch.float32)
#             )
#             if config.perform_initialization:
#                 if get_cuda_rng_tracker().is_initialized():
#                     with get_cuda_rng_tracker().fork(get_data_parallel_rng_tracker_name()):
#                         config.init_method(self.weight)
#             else:
#                 config.init_method(self.weight)
#             self.weight.data = self.weight.data.to(dtype=config.params_dtype)
#             setattr(self.weight, 'sequence_parallel', config.sequence_parallel)
#         if self.config.experts_output_selector:
#             # Initialize the gate weights.
#             self.experts_output_selector_weight = torch.nn.Parameter(
#                 torch.empty((self.config.hidden_size, self.config.hidden_size), dtype=torch.float32)
#             )
#             if config.perform_initialization:
#                 if get_cuda_rng_tracker().is_initialized():
#                     with get_cuda_rng_tracker().fork(get_data_parallel_rng_tracker_name()):
#                         config.init_method(self.experts_output_selector_weight)
#             else:
#                 config.init_method(self.experts_output_selector_weight)
#             self.experts_output_selector_weight.data = self.experts_output_selector_weight.data.to(dtype=config.params_dtype)
#             setattr(self.experts_output_selector_weight, 'sequence_parallel', config.sequence_parallel)

#     def forward(self, hidden_states: torch.Tensor):
#         if (
#             self.training
#             and self.config.tensor_model_parallel_size > 1
#             and not self.config.sequence_parallel
#         ):
#             raise ValueError(
#                 "During training, performance may degrade if MoE and tensor parallelism"
#                 "are enabled without also enabling sequence parallelism."
#             )

#         # process CGC
#         B, T, D = hidden_states.size()
#         if self.config.shared_experts_num == 1:
#             group_probs, group_indices = self.cgc_router(hidden_states)
#             experts_groups_probs, shared_probs = torch.tensor_split(group_probs, (self.config.cgc_router_topk,), dim=-1)
            
#             # print("### cgc layer group_probs shape: {},\n group_indices shape: {}".format(group_probs.size(), group_indices.size()))
#             # print("### cgc layer group_probs: {},\n group_indices: {}".format(group_probs, group_indices))
#             mask = torch.zeros((experts_groups_probs.size(0), self.config.cgc_experts_groups), device=experts_groups_probs.device, dtype=experts_groups_probs.dtype)
#             # print("### cgc layer mask shape: {}\n".format(mask.shape))
#             combine_weights = mask.scatter_(1, group_indices, experts_groups_probs)
#             # print("### cgc layer combine_weights shape: {}\n combine_weights: {}\n".format(combine_weights.shape,combine_weights))
#             combine_weights_lst = combine_weights.permute(1, 0).chunk(self.config.cgc_experts_groups, dim=0)
#             probs_result = []
#             # if self.config.shared_experts_num > 1: 
#             for group_name, router in self.routers_dict.items():
#                 # if "shared" not in group_name:
#                 probs, _ = router(hidden_states)
            
#                 group_weight = combine_weights_lst[self.group_name_map[group_name]].permute(1, 0)
#             # else:

#             # print("### cgc layer group_name: {}\n group_weight shape: {},\n cgroup_weight: {}\n".format(group_name, group_weight.shape, group_weight))
#             # print("### cgc layer group_name: {}\n probs shape: {},\n probs: {}\n".format(group_name, probs.shape, probs))
#             # probs_result.append(torch.sqrt(group_weight * probs))
#             # probs_result.append(group_weight * probs)
#                 probs_result.append(group_weight * probs)
#                     # probs_result.append((group_weight + probs) / 2)
#             # else:
#             #     for group_name, router in self.routers_dict.items():
#             #         probs, _ = router(hidden_states)
#             #         if self.group_name_map[group_name] < len(combine_weights_lst):
#             #             group_weight = combine_weights_lst[self.group_name_map[group_name]].permute(1, 0)
#             #         # print("### cgc layer group_name: {}\n group_weight shape: {},\n cgroup_weight: {}\n".format(group_name, group_weight.shape, group_weight))
#             #         # print("### cgc layer group_name: {}\n probs shape: {},\n probs: {}\n".format(group_name, probs.shape, probs))
#             #         # probs_result.append(torch.sqrt(group_weight * probs))
#             #         # probs_result.append(group_weight * probs)
#             #         # probs_result.append(group_weight * probs)
#             #         probs_result.append((group_weight + probs) / 2)
#             # cgc_probs = torch.sqrt(probs * group_probs)
#             # cgc_probs = probs * group_probs
#             experts_probs = torch.stack(probs_result).sum(0) # (num_groups, tokens, topk) -> (tokens, topk)
#             # experts_probs, shared_probs = torch.tensor_split(cgc_probs, (self.num_experts_per_group,), dim=-1)
            
#             # print("### moe v2 experts_probs: {}\n experts_probs shape: {},\n".format(experts_probs, experts_probs.shape))

#             # print("### moe v2 shared_probs: {}\n shared_probs shape: {},\n".format(shared_probs, shared_probs.shape))

#             shared_probs_chunks = shared_probs.permute(1, 0).chunk(self.config.shared_experts_num, dim=0)
#             # print("### moe v2 shared_probs_chunks: {}\n shared_probs_chunks shape: {},\n".format(shared_probs_chunks, len(shared_probs_chunks)))

#             shared_experts_result = []
#             for share_expert_prob, share_expert in zip(shared_probs_chunks, self.shared_experts_dict.values()):
#                 # probs, _ = router(hidden_states)
#                 # group_weight = combine_weights_lst[self.group_name_map[group_name]]
#                 # print("### moe v2 layer hidden_states: {}\n hidden_states shape: {},\n".format(hidden_states, hidden_states.shape))
#                 # print("### moe v2 share_expert {}\n".format(share_expert))

#                 share_exp_output = share_expert(hidden_states)[0]
#                 # print("### moe v2 layer share exp output: {}\n share exp output shape: {},\n".format(share_exp_output, share_exp_output.shape))
#                 res = share_exp_output.view(-1, self.config.hidden_size) * share_expert_prob.permute(1, 0)
#                 # print("### share_exp_output.view(-1, self.config.hidden_size) * share_expert_prob.permute(1, 0) : {}\n".format(res.shape))
#                 shared_experts_result.append(res)
        
#         else:
#             group_probs, group_indices = self.cgc_router(hidden_states)
#             experts_groups_probs, shared_probs = torch.tensor_split(group_probs, (self.config.cgc_router_topk,), dim=-1)
            
#             # print("### cgc layer group_probs shape: {},\n group_indices shape: {}".format(group_probs.size(), group_indices.size()))
#             # print("### cgc layer group_probs: {},\n group_indices: {}".format(group_probs, group_indices))
#             mask = torch.zeros((experts_groups_probs.size(0), self.config.cgc_experts_groups), device=experts_groups_probs.device, dtype=experts_groups_probs.dtype)
#             # print("### cgc layer mask shape: {}\n".format(mask.shape))
#             combine_weights = mask.scatter_(1, group_indices, experts_groups_probs)
#             # print("### cgc layer combine_weights shape: {}\n combine_weights: {}\n".format(combine_weights.shape,combine_weights))
#             combine_weights_lst = combine_weights.permute(1, 0).chunk(self.config.cgc_experts_groups, dim=0)
#             probs_result = []
#             # if self.config.shared_experts_num > 1: 
#             for group_name, router in self.routers_dict.items():
#                 if "shared" not in group_name:
#                     probs, _ = router(hidden_states)
                
#                     group_weight = combine_weights_lst[self.group_name_map[group_name]].permute(1, 0)
#                 # else:

#                 # print("### cgc layer group_name: {}\n group_weight shape: {},\n cgroup_weight: {}\n".format(group_name, group_weight.shape, group_weight))
#                 # print("### cgc layer group_name: {}\n probs shape: {},\n probs: {}\n".format(group_name, probs.shape, probs))
#                 # probs_result.append(torch.sqrt(group_weight * probs))
#                 # probs_result.append(group_weight * probs)
#                     probs_result.append(group_weight * probs)
#                     # probs_result.append((group_weight + probs) / 2)
#             # else:
#             #     for group_name, router in self.routers_dict.items():
#             #         probs, _ = router(hidden_states)
#             #         if self.group_name_map[group_name] < len(combine_weights_lst):
#             #             group_weight = combine_weights_lst[self.group_name_map[group_name]].permute(1, 0)
#             #         # print("### cgc layer group_name: {}\n group_weight shape: {},\n cgroup_weight: {}\n".format(group_name, group_weight.shape, group_weight))
#             #         # print("### cgc layer group_name: {}\n probs shape: {},\n probs: {}\n".format(group_name, probs.shape, probs))
#             #         # probs_result.append(torch.sqrt(group_weight * probs))
#             #         # probs_result.append(group_weight * probs)
#             #         # probs_result.append(group_weight * probs)
#             #         probs_result.append((group_weight + probs) / 2)
#             # cgc_probs = torch.sqrt(probs * group_probs)
#             # cgc_probs = probs * group_probs
#             experts_probs = torch.stack(probs_result).sum(0) # (num_groups, tokens, topk) -> (tokens, topk)
#             # experts_probs, shared_probs = torch.tensor_split(cgc_probs, (self.num_experts_per_group,), dim=-1)
            
#             # print("### moe v2 experts_probs: {}\n experts_probs shape: {},\n".format(experts_probs, experts_probs.shape))

#             # print("### moe v2 shared_probs: {}\n shared_probs shape: {},\n".format(shared_probs, shared_probs.shape))

#             shared_probs_chunks = shared_probs.permute(1, 0).chunk(self.config.shared_experts_num, dim=0)
#             # print("### moe v2 shared_probs_chunks: {}\n shared_probs_chunks shape: {},\n".format(shared_probs_chunks, len(shared_probs_chunks)))
#             shared_experts_probs, _ = self.routers_dict["groups_shared"](hidden_states)
#             shared_experts_probs_chunks = shared_experts_probs.permute(1, 0).chunk(self.config.shared_experts_num, dim=0)
            
#             shared_experts_result = []
#             for share_expert_prob, share_expert in zip(shared_experts_probs_chunks, self.shared_experts_dict.values()):
#                 # probs, _ = router(hidden_states)
#                 # group_weight = combine_weights_lst[self.group_name_map[group_name]]
#                 # print("### moe v2 layer hidden_states: {}\n hidden_states shape: {},\n".format(hidden_states, hidden_states.shape))
#                 # print("### moe v2 share_expert {}\n".format(share_expert))

#                 share_exp_output = share_expert(hidden_states)[0]
#                 # print("### moe v2 layer share exp output: {}\n share exp output shape: {},\n".format(share_exp_output, share_exp_output.shape))
#                 res = share_exp_output.view(-1, self.config.hidden_size) * shared_probs_chunks[0].permute(1, 0) * share_expert_prob.permute(1, 0)
#                 # print("### share_exp_output.view(-1, self.config.hidden_size) * share_expert_prob.permute(1, 0) : {}\n".format(res.shape))
#                 shared_experts_result.append(res)

#         # print("### moe v2 layer shared_experts_result: {}\n shared_experts_result[0] shape: {},\n shared_experts_result len : {}\n".format(shared_experts_result, shared_experts_result[0].shape, len(shared_experts_result)))

#         indices = torch.arange(0, self.num_experts_per_group, 1, device=experts_probs.device, dtype=torch.int64).expand(group_probs.size(0), self.num_experts_per_group).contiguous()
#         cgc_indices = group_indices * self.num_experts_per_group + indices
#         # print("### cgc layer cgc probs: {},\n cgc indices: {}".format(cgc_probs, cgc_indices))
#         def custom_forward(probs, indices):
            
#             # print("### cgc layer cgc probs shape: {},\n cgc indices shape: {}".format(cgc_probs.size(), cgc_indices.size()))
            
#             # sequence_partition_group = None
#             # # if self.config.moe_token_dispatcher_type == "alltoall_seq":
#             # #     sequence_partition_group = parallel_state.get_context_parallel_group()
#             # #     moe_aux_loss_coeff /= parallel_state.get_tensor_model_parallel_world_size()
#             # # else:
#             # sequence_partition_group = parallel_state.get_tensor_and_context_parallel_group()
#             # tokens_per_expert_local = torch.bincount(cgc_indices.view(-1), minlength=self.config.num_moe_experts)
#             # for exp_id in range(self.config.num_moe_experts):
#             #     save_to_aux_losses_tracker(
#             #         name="cgc_expert_{}_tokens_num".format(exp_id),
#             #         loss=tokens_per_expert_local[exp_id],
#             #         layer_number=self.layer_number,
#             #         num_layers=self.config.num_layers,
#             #         avg_group=sequence_partition_group,
#             #     )
#             # print("### cgc layer cgc_probs shape: {},\n cgc_indices shape: {}".format(cgc_probs.size(), cgc_indices.size()))
#             # print("### cgc layer cgc_probs: {},\n cgc_indices: {}".format(cgc_probs, cgc_indices))

#             # TODO add experts routing here
#             # Count expert activations
#             # expert_counts = torch.zeros(self.config.num_moe_experts, dtype=torch.long, device=indices.device)
#             # for b in range(batch_size):
#             #     for k in range(num_selected):
#             #         expert_counts[indices[b, k]] += 1
                    
#             # # Log the results
#             # active_experts = (expert_counts > 0).sum().item()
#             # total_experts = self.config.num_moe_experts
#             # print_rank_0(f"Layer {self.layer_number}: {active_experts}/{total_experts} experts activated")
#             # print_rank_0(f"Expert activation counts: {expert_counts.tolist()}")
#             (dispatched_input, tokens_per_expert) = self.token_dispatcher.token_permutation(
#                 hidden_states, probs, indices
#             )
#             expert_output, mlp_bias = self.experts(dispatched_input, tokens_per_expert)
#             output, mlp_bias = self.token_dispatcher.token_unpermutation(expert_output, mlp_bias)
#             return output, mlp_bias

#         if self.moe_layer_recompute:
#             output, mlp_bias = tensor_parallel.checkpoint(custom_forward, False, experts_probs, cgc_indices)
#         else:
#             output, mlp_bias = custom_forward(experts_probs, cgc_indices)

#         shared_experts_ouput = torch.stack(shared_experts_result).sum(0).reshape(output.size(0), output.size(1), -1) 
#         # print("### moe v2 layer shared_experts_ouput: {}\n shared_experts_ouput shape: {},\n".format(shared_experts_ouput, shared_experts_ouput.shape))
        
#         if self.config.moe_output_connection_type == "stack":
#             output = output + shared_experts_ouput
#         else:
#             output = torch.cat((output, shared_experts_ouput), dim=-1)
#             output = self.layer_norm(output.view(B, T, -1, D)).view(B, T, D * (self.config.moe_router_topk + self.config.shared_experts_num))
#             if self.weight.device.type == 'cpu':
#             # move weights to GPU
#                 self.weight.data = self.weight.data.to(device=torch.cuda.current_device())
#             output = torch.nn.functional.linear(output, self.weight)
#             if self.config.experts_output_selector:
#                 if self.experts_output_selector_weight.device.type == 'cpu':
#                     # move weights to GPU
#                     self.experts_output_selector_weight.data = self.experts_output_selector_weight.data.to(device=torch.cuda.current_device())
#                 output = output * torch.sigmoid(torch.nn.functional.linear(hidden_states, self.experts_output_selector_weight))
        

#         return output, mlp_bias
