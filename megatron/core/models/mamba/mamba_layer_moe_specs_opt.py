# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
from typing import Optional
from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
from megatron.core.ssm.mamba_block_v2 import MambaStack, MambaMoEStack, MambaStackSubmodules, MambaMoEStackSubmodules
from megatron.core.ssm.mamba_layer import MambaLayer, MambaLayerSubmodules
from megatron.core.ssm.mamba_mixer import MambaMixer, MambaMixerSubmodules
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.attention import SelfAttention, SelfAttentionSubmodules
from megatron.core.transformer.custom_layers.transformer_engine import (
    TEDotProductAttention,
    TELayerNormColumnParallelLinear,
    TERowParallelLinear,
    TERowParallelGroupedLinear,
    TEColumnParallelGroupedLinear,

)
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_layer import TransformerLayer, TransformerLayerSubmodules
from megatron.core.transformer.moe.experts import GroupedMLP, SequentialMLP, TEGroupedMLP

# def _get_mlp_module_spec(
#     use_te: Optional[bool] = True,
#     num_experts: Optional[int] = None,
#     moe_grouped_gemm: Optional[bool] = False,
# ) -> ModuleSpec:
#     """Helper function to get module spec for MLP/MoE"""
#     if num_experts is None:
#         # Dense MLP w/ or w/o TE modules.
#         return ModuleSpec(
#             module=MLP,
#             submodules=MLPSubmodules(
#                 linear_fc1=TELayerNormColumnParallelLinear if use_te else ColumnParallelLinear,
#                 linear_fc2=TERowParallelLinear if use_te else RowParallelLinear,
#             ),
#         )
#     else:
#         # Mixture of experts with modules in megatron core.
#         if use_te and moe_grouped_gemm:
#             linear_fc1 = TEColumnParallelGroupedLinear
#             linear_fc2 = TERowParallelGroupedLinear
#         else:
#             linear_fc1 = ColumnParallelLinear
#             linear_fc2 = RowParallelLinear

#         use_te_grouped_gemm = use_te and TEColumnParallelGroupedLinear is not None

#         return ModuleSpec(
#             module=MoELayer,
#             submodules=(
#                 MLPSubmodules(linear_fc1=linear_fc1, linear_fc2=linear_fc2)
#                 if not moe_grouped_gemm or use_te_grouped_gemm
#                 else None
#             ),
#         )
# te_grouped_mlp_spec = ModuleSpec(
#     module=TEGroupedMLP,
#     submodules=MLPSubmodules(
#         linear_fc1=TEColumnParallelGroupedLinear,
#         linear_fc2=TERowParallelGroupedLinear,
#     ),
# )
# te_grouped_mlp_spec = ModuleSpec(
#     module=TEGroupedMLP,
#     submodules=MLPSubmodules(
#         linear_fc1=ModuleSpec(
#             module=TEColumnParallelGroupedLinear,
#             params={
#                 'is_expert': True,
#                 'bias': True,
#                 'skip_bias_add': True,
#                 'tp_comm_buffer_name': 'fc1',
#             }
#         ),
#         linear_fc2=ModuleSpec(
#             module=TERowParallelGroupedLinear,
#             params={
#                 'is_expert': True,
#                 'bias': True,
#                 'skip_bias_add': True,
#                 'tp_comm_buffer_name': 'fc2',
#             }
#         ),
#     ),
# )

# moe setting 
# self.config.num_moe_experts = 8
# self.config.moe_router_topk = 2
# self.config.moe_router_load_balancing_type = "aux_loss"
# self.config.moe_grouped_gemm = True
# self.config.moe_aux_loss_coeff = 1e-2
# self.config.moe_token_dispatcher_type = 'alltoall'
# moe_config = {
#     "num_moe_experts": 8,
#     "moe_router_topk": 2,
#     "moe_router_load_balancing_type": "aux_loss",
#     "moe_grouped_gemm": True,
#     "moe_aux_loss_coeff": 1e-2,
#     "moe_token_dispatcher_type": "alltoall",
# }
mamba_moe_stack_spec_opt = ModuleSpec(
    module=MambaMoEStack,
    submodules=MambaMoEStackSubmodules(
        mamba_layer=ModuleSpec(
            module=MambaLayer,
            submodules=MambaLayerSubmodules(
                mixer=ModuleSpec(
                    module=MambaMixer,
                    submodules=MambaMixerSubmodules(
                        in_proj=TELayerNormColumnParallelLinear, out_proj=TERowParallelLinear
                    ),
                ),
                mamba_bda=get_bias_dropout_add,
            ),
        ),
        # Started with spec from gpt_layer_specs.py (with MLP removed)
        # Using the TE spec because we had problems getting the non-TE spec
        # working
        attention_layer=ModuleSpec(
            module=TransformerLayer,
            submodules=TransformerLayerSubmodules(
                self_attention=ModuleSpec(
                    module=SelfAttention,
                    params={"attn_mask_type": AttnMaskType.causal},
                    submodules=SelfAttentionSubmodules(
                        linear_qkv=TELayerNormColumnParallelLinear,
                        core_attention=TEDotProductAttention,
                        linear_proj=TERowParallelLinear,
                    ),
                ),
                self_attn_bda=get_bias_dropout_add,
            ),
        ),
        # Started with spec from gpt_layer_specs.py
        # Using the TE spec because we had problems getting the non-TE spec
        # working
        mlp_layer=ModuleSpec(
            module=TransformerLayer,
            submodules=TransformerLayerSubmodules(
                mlp=ModuleSpec(
                    module=MLP,
                    submodules=MLPSubmodules(
                        linear_fc1=TELayerNormColumnParallelLinear, linear_fc2=TERowParallelLinear
                    ),
                ),
                mlp_bda=get_bias_dropout_add,
            ),
        ),
        moe_layer=ModuleSpec(
            module=TransformerLayer,
            # params={
            #     "num_moe_experts": 8,
            #     "moe_router_topk": 2,
            #     "moe_router_load_balancing_type": "aux_loss",
            #     "moe_grouped_gemm": True,
            #     "moe_aux_loss_coeff": 1e-2,
            #     "moe_token_dispatcher_type": "alltoall",
            # },
            submodules=TransformerLayerSubmodules(
                mlp=ModuleSpec(
                    module=MoELayer,
                    submodules=MLPSubmodules(  # Direct MLPSubmodules instance
                        linear_fc1=TEColumnParallelGroupedLinear,
                        linear_fc2=TERowParallelGroupedLinear,
                    ),
                    # params={
                    #     "num_experts": 8,
                    #     "moe_router_topk": 2,
                    #     "moe_router_load_balancing_type": "aux_loss",
                    #     "moe_grouped_gemm": True,
                    #     "moe_aux_loss_coeff": 1e-2,
                    #     "moe_token_dispatcher_type": "alltoall",
                    # }
                ),
                mlp_bda=get_bias_dropout_add,
            ),
        ),
        # moe_layer=ModuleSpec(
        #     module=TransformerLayer,
        #     submodules=TransformerLayerSubmodules(
        #         mlp=ModuleSpec(
        #             module=MoELayer,
        #             submodules=ModuleSpec(
        #                 module=TEGroupedMLP,
        #                 submodules=MLPSubmodules(
        #                     linear_fc1=ModuleSpec(
        #                         module=TEColumnParallelGroupedLinear,
        #                         params={
        #                             'is_expert': True,
        #                             'bias': True,
        #                             'skip_bias_add': True,
        #                             'tp_comm_buffer_name': 'fc1',
        #                         }
        #                     ),
        #                     linear_fc2=ModuleSpec(
        #                         module=TERowParallelGroupedLinear,
        #                         params={
        #                             'is_expert': True,
        #                             'bias': True,
        #                             'skip_bias_add': True,
        #                             'tp_comm_buffer_name': 'fc2',
        #                         }
        #                     ),
        #                 ),
        #             ),
        #         ),
        #         mlp_bda=get_bias_dropout_add,
        #     ),
        # ),
        # moe_layer=ModuleSpec(
        #     module=TransformerLayer,
        #     submodules=TransformerLayerSubmodules(
        #         mlp=ModuleSpec(
        #             module=MoELayer,
        #             submodules=te_grouped_mlp_spec,  # Use the TEGroupedMLP spec here
        #         ),
        #         mlp_bda=get_bias_dropout_add,
        #     ),
        # ),
        # moe_layer=ModuleSpec(
        #     module=TransformerLayer,
        #     submodules=TransformerLayerSubmodules(
        #         mlp=ModuleSpec(
        #             module=MoELayer,
        #             submodules=MLPSubmodules(
        #                 linear_fc1=ModuleSpec(
        #                     module=TEColumnParallelGroupedLinear,
        #                     params={
        #                         'is_expert': True,
        #                         'bias': True,
        #                         'skip_bias_add': True,
        #                         'tp_comm_buffer_name': 'fc1',
        #                     }
        #                 ),
        #                 linear_fc2=ModuleSpec(
        #                     module=TERowParallelGroupedLinear,
        #                     params={
        #                         'is_expert': True,
        #                         'bias': True,
        #                         'skip_bias_add': True,
        #                         'tp_comm_buffer_name': 'fc2',
        #                     }
        #                 ),
        #             ),
        #         ),
        #         mlp_bda=get_bias_dropout_add,
        #     ),
        # ),
        # moe_layer=ModuleSpec(
        #     module=TransformerLayer,
        #     submodules=TransformerLayerSubmodules(
        #         mlp=ModuleSpec(
        #             module=MoELayer,
        #             submodules=MLPSubmodules(
        #                 linear_fc1=TEColumnParallelGroupedLinear,  # Direct class reference
        #                 linear_fc2=TERowParallelGroupedLinear,     # Direct class reference
        #             ),
        #         ),
        #         mlp_bda=get_bias_dropout_add,
        #     ),
        # ),
        # moe_layer=ModuleSpec(
        #     module=TransformerLayer,
        #     submodules=TransformerLayerSubmodules(
        #         mlp=ModuleSpec(
        #             module=MoELayer,
        #             submodules=MLPSubmodules(
        #                 linear_fc1=TEColumnParallelGroupedLinear,
        #                 linear_fc2=TERowParallelGroupedLinear,
        #             ),
        #         ),
        #         mlp_bda=get_bias_dropout_add,
        #     ),
        # ),
        # moe_layer=ModuleSpec(
        #     module=MoELayer,
        #     submodules=MLPSubmodules(
        #         linear_fc1=TEColumnParallelGroupedLinear,
        #         linear_fc2=TERowParallelGroupedLinear,
        #     ),
        # ),
        # moe_layer=ModuleSpec(
        #     module=TransformerLayer,
        #     submodules=TransformerLayerSubmodules(
        #         mlp=ModuleSpec(
        #             module=MoELayer,
        #             submodules=MLPSubmodules(
        #                 linear_fc1=TEColumnParallelGroupedLinear,
        #                 linear_fc2=TERowParallelGroupedLinear,
        #             ),
        #             # Remove params since MoELayer doesn't accept them directly
        #             # These should be set in the TransformerConfig instead
        #         ),
        #         mlp_bda=get_bias_dropout_add,
        #     ),
        # ),
        # moe_layer=ModuleSpec(
        #     module=TransformerLayer,
        #     submodules=TransformerLayerSubmodules(
        #         mlp=ModuleSpec(
        #             module=MoELayer,
        #             # The submodules need to be properly specified for TEGroupedMLP
        #             submodules=MLPSubmodules(
        #                 linear_fc1=ModuleSpec(
        #                     module=TEColumnParallelGroupedLinear,
        #                     params={},  # Add any specific params if needed
        #                 ),
        #                 linear_fc2=ModuleSpec(
        #                     module=TERowParallelGroupedLinear,
        #                     params={},  # Add any specific params if needed
        #                 ),
        #             ),
        #         ),
        #         mlp_bda=get_bias_dropout_add,
        #     ),
        # ),
        # moe_layer=ModuleSpec(
        #     module=TransformerLayer,
        #     submodules=TransformerLayerSubmodules(
        #         mlp=ModuleSpec(
        #             module=MoELayer,
        #             # Provide the actual classes directly for TEGroupedMLP
        #             submodules=MLPSubmodules(
        #                 linear_fc1=TEColumnParallelGroupedLinear,  # Direct class reference
        #                 linear_fc2=TERowParallelGroupedLinear,     # Direct class reference
        #             ),
        #         ),
        #         mlp_bda=get_bias_dropout_add,
        #     ),
        # ),
        # moe_layer=ModuleSpec(
        #     module=TransformerLayer,
        #     submodules=TransformerLayerSubmodules(
        #         mlp=ModuleSpec(
        #             module=MoELayer,
        #             # Set submodules to None since TEGroupedMLP will create its own experts
        #             submodules=None,
        #         ),
        #         mlp_bda=get_bias_dropout_add,
        #     ),
        # ),
        #  use_te and moe_grouped_gemm
        # moe_layer=ModuleSpec(
        #     module=MoELayer,
        #     submodules=MLPSubmodules(
        #         linear_fc1=TEColumnParallelGroupedLinear,
        #         linear_fc2=TERowParallelGroupedLinear,
        #     ),
        # )
        # moe_layer=ModuleSpec(
        #     module=TransformerLayer,
        #     submodules=TransformerLayerSubmodules(
        #         mlp=ModuleSpec(
        #             module=MoELayer,
        #             submodules=MLPSubmodules(
        #                 linear_fc1=TEColumnParallelGroupedLinear, linear_fc2=TERowParallelGroupedLinear
        #             ),
        #         ),
        #         mlp_bda=get_bias_dropout_add,
        #     ),
        # ),
        # moe_layer=ModuleSpec(
        #     module=TransformerLayer,
        #     submodules=TransformerLayerSubmodules(
        #         mlp=ModuleSpec(
        #             module=MoELayer,
        #             submodules=MLPSubmodules(
        #                 linear_fc1=ModuleSpec(module=TEColumnParallelGroupedLinear, params={}),
        #                 linear_fc2=ModuleSpec(module=TERowParallelGroupedLinear, params={}),
        #             ),
        #         ),
        #         mlp_bda=get_bias_dropout_add,
        #     ),
        # ),
        # moe_layer=ModuleSpec(
        #     module=TransformerLayer,
        #     submodules=TransformerLayerSubmodules(
        #         mlp=ModuleSpec(
        #             module=MoELayer,
        #             submodules=MLPSubmodules(
        #                 linear_fc1=TEColumnParallelGroupedLinear,  # Direct class reference
        #                 linear_fc2=TERowParallelGroupedLinear,     # Direct class reference
        #             ),
        #         ),
        #         mlp_bda=get_bias_dropout_add,
        #     ),
        # ),
        # moe_layer=ModuleSpec(
        #     module=TransformerLayer,
        #     submodules=TransformerLayerSubmodules(
        #         mlp=ModuleSpec(
        #             module=MoELayer,
        #             submodules=te_grouped_mlp_spec,  # Use the TEGroupedMLP spec instead of MLPSubmodules
        #         ),
        #         mlp_bda=get_bias_dropout_add,
        #     ),
        # )
#        moe_layer=ModuleSpec(
#     module=TransformerLayer,
#     submodules=TransformerLayerSubmodules(
#         mlp=ModuleSpec(
#             module=MoELayer,
#             submodules=MLPSubmodules(
#                 linear_fc1=ModuleSpec(
#                     module=('megatron.core.transformer.custom_layers.transformer_engine', 'TEColumnParallelGroupedLinear'),
#                     params={},
#                 ),
#                 linear_fc2=ModuleSpec(
#                     module=('megatron.core.transformer.custom_layers.transformer_engine', 'TERowParallelGroupedLinear'),
#                     params={},
#                 ),
#             ),
#         ),
#         mlp_bda=get_bias_dropout_add,
#     ),
# )
        
    ),
)
