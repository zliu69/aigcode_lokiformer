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
class CGCSubmodulesV3:
    first_level_moe: Union[ModuleSpec, type] = None
    second_level_moe: Union[ModuleSpec, type] = None
    share_mlp: Union[ModuleSpec, type] = None
    # first_level_input_layernorm: Union[ModuleSpec, type] = IdentityOp
    # second_level_input_layernorm: Union[ModuleSpec, type] = IdentityOp
    # # mlp: Union[ModuleSpec, type] = IdentityOp
    # first_level_output_bda: Union[ModuleSpec, type] = IdentityFuncOp
    # second_level_output_bda: Union[ModuleSpec, type] = IdentityFuncOp
    # expert_output_layernorm: Union[ModuleSpec, type] = IdentityOp


class BaseCGCLayerV3(MegatronModule, ABC):
    """Base class for a mixture of experts layer.

    Args:
        config (TransformerConfig): Configuration object for the transformer model.
    """

    def __init__(self, config: TransformerConfig, layer_number: int = None):
        super(BaseCGCLayerV3, self).__init__(config)
        self.config = config
        self.expert_parallel_size = parallel_state.get_expert_model_parallel_world_size()
        print("############# self.expert_parallel_size", self.expert_parallel_size) # 1
        assert self.expert_parallel_size > 0, "Expected non-negative expert parallel size"

        if self.config.moe_extended_tp:
            self.first_level_num_local_experts = self.config.cgc_first_level_experts_num
            self.second_level_num_local_experts = self.config.cgc_second_level_experts_num
            first_level_local_expert_indices_offset = 0
            second_level_local_expert_indices_offset = 0

        else:
            assert self.config.cgc_first_level_experts_num % self.expert_parallel_size == 0 and self.config.cgc_second_level_experts_num % self.expert_parallel_size == 0
            self.first_level_num_local_experts = self.config.cgc_first_level_experts_num // self.expert_parallel_size
            self.second_level_num_local_experts = self.config.cgc_second_level_experts_num // self.expert_parallel_size

            print("############# self.first_level_num_local_experts", self.first_level_num_local_experts) # 8
            print("############# self.second_level_num_local_experts", self.second_level_num_local_experts) # 8

            first_level_local_expert_indices_offset = (
                parallel_state.get_expert_model_parallel_rank() * self.first_level_num_local_experts
            )

            second_level_local_expert_indices_offset = (
                parallel_state.get_expert_model_parallel_rank() * self.second_level_num_local_experts
            )

        self.first_level_local_expert_indices = [
            first_level_local_expert_indices_offset + i for i in range(self.first_level_num_local_experts)
        ]
        self.second_level_local_expert_indices = [
            second_level_local_expert_indices_offset + i for i in range(self.second_level_num_local_experts)
        ]
        assert all(map(lambda x: x < self.config.cgc_first_level_experts_num, self.first_level_local_expert_indices))
        assert all(map(lambda x: x < self.config.cgc_second_level_experts_num, self.second_level_local_expert_indices))

        
        self.first_level_router = None
        self.first_level_moe = None
        self.first_level_token_dispatcher = None
        

        self.second_level_routers_dict = None
        self.second_level_moe = None
        self.second_level_token_dispatcher = None
        
        self.first_level_input_layernorm = None
        self.first_level_output_bda = None

        self.second_level_input_layernorm = None
        self.second_level_output_bda = None

        self.layer_number = layer_number

    @abstractmethod
    def forward(self, hidden_states):
        """Forward method for the MoE layer."""
        pass

    def set_layer_number(self, layer_number: int):
        """Set the layer number for the MoE layer."""
        self.layer_number = layer_number
        for router in self.second_level_routers_dict.values():
            router.set_layer_number(layer_number)
        # self.router.set_layer_number(layer_number)
        self.first_level_router.set_layer_number(layer_number)


class CGCLayerV3(BaseCGCLayerV3):
    """Mixture of experts Layer **currently only supports no token dropping**.

    Args:
        BaseCGCLayer (MegatronModule): Base class for MoE layers
    """

    def __init__(
        self, config: TransformerConfig, submodules: CGCSubmodulesV3, layer_number: int = None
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
        
        super(CGCLayerV3, self).__init__(config=config, layer_number=layer_number)
        # print("config in MoE layer init", config)
        # print("moe_grouped_gemm:", self.config.moe_grouped_gemm)
        assert self.config.cgc_experts_groups == self.config.cgc_first_level_experts_num and self.config.num_moe_experts == self.config.cgc_second_level_experts_num
        self.num_experts_per_group = self.config.num_moe_experts // self.config.cgc_experts_groups
        self.shared_experts_num = self.config.shared_experts_num
        # print("cgc num exps per group: {}\n".format(self.num_experts_per_group))
        # self.router = CGCTopKRouter(config=self.config, level='experts', num_experts=self.num_experts_per_group)
        # self.first_level_input_layernorm = build_module(
        #     submodules.first_level_input_layernorm,
        #     config=self.config,
        #     hidden_size=self.config.hidden_size,
        #     eps=self.config.layernorm_epsilon,
        # )
        # self.second_level_input_layernorm = build_module(
        #     submodules.second_level_input_layernorm,
        #     config=self.config,
        #     hidden_size=self.config.hidden_size,
        #     eps=self.config.layernorm_epsilon,
        # )
        # self.first_level_output_bda = build_module(submodules.first_level_output_bda)
        # self.second_level_output_bda = build_module(submodules.second_level_output_bda)
        self.second_level_routers_dict = torch.nn.ModuleDict({
                        "groups_{}".format(idx): SharedTopKRouter(
                            config=self.config, 
                            topk=1, 
                            num_experts=self.num_experts_per_group + self.shared_experts_num) for idx in range(self.config.cgc_experts_groups)
                        }  
                    ) 
        # self.group_name_map = {}
        # for idx in range(self.config.cgc_experts_groups + 1):
        #     self.group_name_map["groups_{}".format(idx)] = idx 
        self.first_level_router = SharedTopKRouter(
            config=self.config, 
            topk=1, 
            num_experts=self.config.cgc_first_level_experts_num + self.shared_experts_num)
        
        if self.config.moe_grouped_gemm:
            if isinstance(self.submodules.first_level_moe, MLPSubmodules):
                
                # print("AAAAAAAAAAAAAAAAAAAAAAAAAAAA")
                print("##################### self.submodules", self.submodules.first_level_moe)
                print("##################### self.submodules", self.submodules.second_level_moe)
                # print("@@@@@@@@@@@@@@@@@@@@@@@ submodules", submodules)
                self.first_level_experts = TEGroupedMLP(self.first_level_num_local_experts, self.config, self.submodules.first_level_moe)
                self.second_level_experts = TEGroupedMLP(self.second_level_num_local_experts, self.config, self.submodules.second_level_moe)

            else:
                # print("BBBBBBBBBBBBBBBBBBBBB")
                self.first_level_experts = GroupedMLP(self.first_level_num_local_experts, self.config)
                self.second_level_experts = GroupedMLP(self.second_level_num_local_experts, self.config)
        else:
            assert isinstance(self.submodules.first_level_moe, MLPSubmodules)
            self.first_level_experts = SequentialMLP(self.first_level_num_local_experts, self.config, self.submodules.first_level_moe)
            self.second_level_experts = SequentialMLP(self.second_level_num_local_experts, self.config, self.submodules.second_level_moe)

        self.first_level_shared_experts_dict = torch.nn.ModuleDict( {
                        "firs_level_shared_experts_{}".format(idx): build_module(
                            submodules.share_mlp,
                            config=self.config,
                            # is_expert=False, input_size=self.config.hidden_size
                            ) for idx in range(self.config.shared_experts_num)
                        }  
                    )
        self.second_level_shared_experts_dict = torch.nn.ModuleDict( {
                        "second_level_shared_experts_{}".format(idx): build_module(
                            submodules.share_mlp,
                            config=self.config,
                            # is_expert=False, input_size=self.config.hidden_size
                            ) for idx in range(self.config.shared_experts_num)
                        }  
                    )
       
        # print("############# self.experts", self.experts)
        if config.moe_token_dispatcher_type == "allgather":
            self.first_level_token_dispatcher = MoEAllGatherTokenDispatcher(
                self.first_level_num_local_experts, self.first_level_local_expert_indices, config=self.config
            )
            self.second_level_token_dispatcher = MoEAllGatherTokenDispatcher(
                self.second_level_num_local_experts, self.second_level_local_expert_indices, config=self.config
            )
        elif config.moe_token_dispatcher_type == "alltoall":
            self.first_level_token_dispatcher = MoEAlltoAllTokenDispatcher(
                self.first_level_num_local_experts, self.first_level_local_expert_indices, config=self.config, num_experts=self.config.cgc_first_level_experts_num,
            )
            self.second_level_token_dispatcher = MoEAlltoAllTokenDispatcher(
                self.second_level_num_local_experts, self.second_level_local_expert_indices, config=self.config, num_experts=self.config.cgc_second_level_experts_num,
            )
        elif config.moe_token_dispatcher_type == "alltoall_seq":
            self.first_level_token_dispatcher = MoEAlltoAllSEQTokenDispatcher(
                self.first_level_num_local_experts, self.first_level_local_expert_indices, config=self.config
            )
            self.second_level_token_dispatcher = MoEAlltoAllSEQTokenDispatcher(
                self.second_level_num_local_experts, self.second_level_local_expert_indices, config=self.config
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
        # if self.config.moe_output_connection_type == "cat":
        #     # Initialize the gate weights.
        #     self.weight = torch.nn.Parameter(
        #         torch.empty((self.config.hidden_size, (self.config.moe_router_topk + self.config.shared_experts_num) * self.config.hidden_size), dtype=torch.float32)
        #     )
        #     if config.perform_initialization:
        #         if get_cuda_rng_tracker().is_initialized():
        #             with get_cuda_rng_tracker().fork(get_data_parallel_rng_tracker_name()):
        #                 config.init_method(self.weight)
        #     else:
        #         config.init_method(self.weight)
        #     self.weight.data = self.weight.data.to(dtype=config.params_dtype)
        #     setattr(self.weight, 'sequence_parallel', config.sequence_parallel)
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
        
        # self.bias_dropout_add_exec_handler = torch.enable_grad

        # self.hidden_dropout = config.hidden_dropout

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
        ### first level
        # first_level_residual = hidden_states
        # hidden_states = self.first_level_input_layernorm(hidden_states)

        B, T, D = hidden_states.size()
        first_level_group_probs, first_level_group_indices = self.first_level_router(hidden_states)
        first_level_experts_groups_probs, first_level_shared_probs = torch.tensor_split(first_level_group_probs, (self.config.cgc_router_topk,), dim=-1)
        # print("### cgc layer group_probs shape: {},\n group_indices shape: {}".format(group_probs.size(), group_indices.size()))
        # print("### cgc layer group_probs: {},\n group_indices: {}".format(group_probs, group_indices))
        first_level_mask = torch.zeros((first_level_experts_groups_probs.size(0), self.config.cgc_first_level_experts_num), device=first_level_experts_groups_probs.device, dtype=first_level_experts_groups_probs.dtype)
        # # print("### cgc layer mask shape: {}\n".format(mask.shape))
        first_level_combine_weights = first_level_mask.scatter_(1, first_level_group_indices, torch.ones_like(first_level_experts_groups_probs))
        # # print("### cgc layer combine_weights shape: {}\n combine_weights: {}\n".format(combine_weights.shape,combine_weights))
        first_level_combine_weights_lst = first_level_combine_weights.permute(1, 0).chunk(self.config.cgc_experts_groups, dim=0)
        # probs_result = []
        # for group_name, router in self.routers_dict.items():
        #     probs, _ = router(hidden_states)
        #     group_weight = combine_weights_lst[self.group_name_map[group_name]].permute(1, 0)
        #     # print("### cgc layer group_name: {}\n group_weight shape: {},\n cgroup_weight: {}\n".format(group_name, group_weight.shape, group_weight))
        #     # print("### cgc layer group_name: {}\n probs shape: {},\n probs: {}\n".format(group_name, probs.shape, probs))
        #     # probs_result.append(torch.sqrt(group_weight * probs))
        #     # probs_result.append(group_weight * probs)
        #     # probs_result.append(group_weight * probs)
        #     probs_result.append((group_weight + probs) / 2)
        # # cgc_probs = torch.sqrt(probs * group_probs)
        # # cgc_probs = probs * group_probs
        # cgc_probs = torch.stack(probs_result).sum(0) # (num_groups, tokens, topk) -> (tokens, topk)
        # experts_probs, shared_probs = torch.tensor_split(cgc_probs, (self.config.moe_router_topk,), dim=-1)
        
        # print("### moe v2 experts_probs: {}\n experts_probs shape: {},\n".format(experts_probs, experts_probs.shape))

        # print("### moe v2 shared_probs: {}\n shared_probs shape: {},\n".format(shared_probs, shared_probs.shape))

        first_level_shared_probs_chunks = first_level_shared_probs.permute(1, 0).chunk(self.config.shared_experts_num, dim=0)
        # print("### moe v2 shared_probs_chunks: {}\n shared_probs_chunks shape: {},\n".format(shared_probs_chunks, len(shared_probs_chunks)))

        first_level_shared_experts_result = []
        for share_expert_prob, share_expert in zip(first_level_shared_probs_chunks, self.first_level_shared_experts_dict.values()):
            # probs, _ = router(hidden_states)
            # group_weight = combine_weights_lst[self.group_name_map[group_name]]
            # print("### moe v2 layer hidden_states: {}\n hidden_states shape: {},\n".format(hidden_states, hidden_states.shape))
            # print("### moe v2 share_expert {}\n".format(share_expert))

            share_exp_output = share_expert(hidden_states)[0]
            # print("### moe v2 layer share exp output: {}\n share exp output shape: {},\n".format(share_exp_output, share_exp_output.shape))
            res = share_exp_output.view(-1, self.config.hidden_size) * share_expert_prob.permute(1, 0)
            # print("### share_exp_output.view(-1, self.config.hidden_size) * share_expert_prob.permute(1, 0) : {}\n".format(res.shape))
            first_level_shared_experts_result.append(res)

        def custom_forward(probs, indices, token_dispatcher, experts):
            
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
            (dispatched_input, tokens_per_expert) = token_dispatcher.token_permutation(
                hidden_states, probs, indices
            )
            expert_output, mlp_bias = experts(dispatched_input, tokens_per_expert)
            output, mlp_bias = token_dispatcher.token_unpermutation(expert_output, mlp_bias)
            return output, mlp_bias
        # print("### moe v2 layer shared_experts_result: {}\n shared_experts_result[0] shape: {},\n shared_experts_result len : {}\n".format(shared_experts_result, shared_experts_result[0].shape, len(shared_experts_result)))

        if self.moe_layer_recompute:
            first_level_output, _ = tensor_parallel.checkpoint(custom_forward, False, first_level_experts_groups_probs, first_level_group_indices, self.first_level_token_dispatcher, self.first_level_experts)
        else:
            first_level_output, _ = custom_forward(first_level_experts_groups_probs, first_level_group_indices, self.first_level_token_dispatcher, self.first_level_experts)
        
        first_level_shared_experts_ouput = torch.stack(first_level_shared_experts_result).sum(0).reshape(first_level_output.size(0), first_level_output.size(1), -1) 
        # print("### moe v2 layer shared_experts_ouput: {}\n shared_experts_ouput shape: {},\n".format(shared_experts_ouput, shared_experts_ouput.shape))
        
        first_level_output = first_level_output + first_level_shared_experts_ouput

        # with self.bias_dropout_add_exec_handler():
        #     hidden_states = self.first_level_output_bda(self.training, self.config.bias_dropout_fusion)(
        #        (first_level_output, first_level_mlp_bias), first_level_residual, self.hidden_dropout
        #     )

        ### seond level
        # second_level_residual = hidden_states
        # hidden_states = self.second_level_input_layernorm(hidden_states)

        second_level_probs_result_lst = []
        second_level_indices_result_lst = []
        for idx, first_level_combine_weight in zip(range(self.config.cgc_first_level_experts_num), first_level_combine_weights_lst):
            second_level_probs, seond_level_indices = self.second_level_routers_dict["groups_{}".format(idx)](first_level_output)
            probs_res = second_level_probs * first_level_combine_weight.permute(1, 0)
            indice_res = (seond_level_indices * first_level_combine_weight.permute(1, 0)).to(dtype=seond_level_indices.dtype)
            second_level_probs_result_lst.append(probs_res)
            second_level_indices_result_lst.append(indice_res)


        second_level_probs_result = torch.stack(second_level_probs_result_lst).sum(0)
        second_level_indices_result = torch.stack(second_level_indices_result_lst).sum(0)

        second_level_indices_final_result = first_level_group_indices * self.num_experts_per_group + second_level_indices_result
        second_level_experts_probs, second_level_shared_probs = torch.tensor_split(second_level_probs_result, (self.config.moe_router_topk,), dim=-1)

        second_level_shared_probs_chunks = second_level_shared_probs.permute(1, 0).chunk(self.config.shared_experts_num, dim=0)
        
        second_level_shared_experts_result = []
        for share_expert_prob, share_expert in zip(second_level_shared_probs_chunks, self.second_level_shared_experts_dict.values()):
            # probs, _ = router(hidden_states)
            # group_weight = combine_weights_lst[self.group_name_map[group_name]]
            # print("### moe v2 layer hidden_states: {}\n hidden_states shape: {},\n".format(hidden_states, hidden_states.shape))
            # print("### moe v2 share_expert {}\n".format(share_expert))

            share_exp_output = share_expert(first_level_output)[0]
            # print("### moe v2 layer share exp output: {}\n share exp output shape: {},\n".format(share_exp_output, share_exp_output.shape))
            res = share_exp_output.view(-1, self.config.hidden_size) * share_expert_prob.permute(1, 0)
            # print("### share_exp_output.view(-1, self.config.hidden_size) * share_expert_prob.permute(1, 0) : {}\n".format(res.shape))
            second_level_shared_experts_result.append(res)

        if self.moe_layer_recompute:
            second_level_output, second_level_mlp_bias = tensor_parallel.checkpoint(custom_forward, False, second_level_experts_probs, second_level_indices_final_result, self.second_level_token_dispatcher, self.second_level_experts)
        else:
            second_level_output, second_level_mlp_bias = custom_forward(second_level_experts_probs, second_level_indices_final_result, self.second_level_token_dispatcher, self.second_level_experts)
        
        second_level_shared_experts_ouput = torch.stack(second_level_shared_experts_result).sum(0).reshape(second_level_output.size(0), second_level_output.size(1), -1) 
        second_level_output = second_level_output + second_level_shared_experts_ouput


        # with self.bias_dropout_add_exec_handler():
        #     hidden_states = self.second_level_output_bda(self.training, self.config.bias_dropout_fusion)(
        #        (second_level_output, second_level_mlp_bias), second_level_residual, self.hidden_dropout
        #     )
        
        #     output = torch.cat((output, shared_experts_ouput), dim=-1)
        #     # output = self.layer_norm(output.view(B, T, -1, D)).view(B, T, D * (self.config.moe_router_topk + self.config.shared_experts_num))
        #     if self.weight.device.type == 'cpu':
        #     # move weights to GPU
        #         self.weight.data = self.weight.data.to(device=torch.cuda.current_device())
        #     output = torch.nn.functional.linear(output, self.weight)
        #     if self.config.experts_output_selector:
        #         if self.experts_output_selector_weight.device.type == 'cpu':
        #             # move weights to GPU
        #             self.experts_output_selector_weight.data = self.experts_output_selector_weight.data.to(device=torch.cuda.current_device())
        #         output = output * torch.sigmoid(torch.nn.functional.linear(hidden_states, self.experts_output_selector_weight))
        

        return second_level_output, second_level_mlp_bias
    
