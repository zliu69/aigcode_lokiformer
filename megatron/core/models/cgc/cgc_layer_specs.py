# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

from typing import Optional

from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
from megatron.core.transformer.attention import SelfAttention, SelfAttentionSubmodules
from megatron.core.transformer.dot_product_attention import DotProductAttention
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.mlp import MLP, MLPSubmodules, CGC_MLP
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.moe.moe_layer_v2 import MoELayerV2, MOESubmodules
from megatron.core.transformer.moe.cgc_layer import CGCLayer, CGCSubmodules
from megatron.core.transformer.moe.cgc_layer_v2 import CGCLayerV2, CGCSubmodulesV2
from megatron.core.transformer.moe.cgc_layer_v3 import CGCLayerV3, CGCSubmodulesV3
# , CGCLayerV2
# , CGCSubmodules
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_cgc_layer import (
    TransformerCGCLayer, 
    TransformerCGCLayerSubmodules, 
    TransformerCGCLayer_v2, 
    TransformerCGCLayerSubmodules_v2,
    TransformerCGCLayer_v3, 
    TransformerCGCLayerSubmodules_v3,
    TransformerCGCLayer_v4, 
    TransformerCGCLayerSubmodules_v4,
)

try:
    from megatron.core.transformer.custom_layers.transformer_engine import (
        TEColumnParallelLinear,
        TEColumnParallelGroupedLinear,
        TEDotProductAttention,
        TELayerNormColumnParallelLinear,
        TENorm,
        TERowParallelGroupedLinear,
        TERowParallelLinear,
    )

    HAVE_TE = True
except ImportError:
    HAVE_TE = False

try:
    import apex  # pylint: disable=unused-import

    from megatron.core.fusions.fused_layer_norm import FusedLayerNorm

    HAVE_APEX = True
    LNImpl = FusedLayerNorm
except ImportError:
    import warnings

    from megatron.core.transformer.torch_layer_norm import WrappedTorchLayerNorm

    warnings.warn('Apex is not installed. Falling back to Torch LayerNorm')
    LNImpl = WrappedTorchLayerNorm


def get_cgc_layer_with_transformer_engine_spec(
    num_experts: Optional[int] = None,
    moe_grouped_gemm: Optional[bool] = False,
    qk_layernorm: Optional[bool] = False,
) -> ModuleSpec:
    """Use this spec to use lower-level Transformer Engine modules (required for fp8 training).


    Args:
        num_experts (int, optional): Number of experts. Defaults to None.
        moe_grouped_gemm (bool, optional): To use Grouped GEMM. Defaults to False.
        qk_layernorm (bool, optional): To use layernorm for queries/keys. Defaults to False.

    Returns:
        ModuleSpec: Module specification with TE modules
    """
    print("### get_gpt_layer_with_transformer_engine_spec num_experts: {}\n moe_grouped_gemm: {}\n qk_layernorm: {}\n".format(num_experts, moe_grouped_gemm, qk_layernorm))
    moe = _get_mlp_module_spec(
        use_te=True, num_experts=num_experts, moe_grouped_gemm=moe_grouped_gemm
    )
    # print("### get_gpt_layer_with_transformer_engine_spec moe: {}\n".format(moe))
    # mlp = _get_mlp_module_spec(
    #     use_te=True, num_experts=None, moe_grouped_gemm=moe_grouped_gemm
    # )
    # print("### get_gpt_layer_with_transformer_engine_spec mlp: {}\n".format(mlp))
    # return ModuleSpec(
    #     module=TransformerCGCLayer_v2,
    #     submodules=TransformerCGCLayerSubmodules_v2(
    #         self_attention=ModuleSpec(
    #             module=SelfAttention,
    #             params={"attn_mask_type": AttnMaskType.causal},
    #             submodules=SelfAttentionSubmodules(
    #                 linear_qkv=TELayerNormColumnParallelLinear,
    #                 core_attention=TEDotProductAttention,
    #                 linear_proj=TERowParallelLinear,
    #                 # TENorm significantly harms convergence when used
    #                 # for QKLayerNorm; we instead use the Apex implementation.
    #                 q_layernorm=FusedLayerNorm if qk_layernorm else IdentityOp,
    #                 k_layernorm=FusedLayerNorm if qk_layernorm else IdentityOp,
    #             ),
    #         ),
    #         self_attn_bda=get_bias_dropout_add,
    #         pre_moe_layernorm=TENorm,
    #         moe=moe,
    #         moe_bda=get_bias_dropout_add,
    #         # pre_mlp_layernorm=IdentityOp,
    #         # mlp=IdentityOp,
    #         # mlp_bda=IdentityOp,
    #         # pre_mlp_layernorm=TENorm,
    #         # mlp=mlp,
    #         # mlp_bda=get_bias_dropout_add,
    #     ),
    # )
    # return ModuleSpec(
    #         module=TransformerCGCLayer_v4,
    #         submodules=TransformerCGCLayerSubmodules_v4(
    #             self_attention=ModuleSpec(
    #                 module=SelfAttention,
    #                 params={"attn_mask_type": AttnMaskType.causal},
    #                 submodules=SelfAttentionSubmodules(
    #                     linear_qkv=TELayerNormColumnParallelLinear,
    #                     core_attention=TEDotProductAttention,
    #                     linear_proj=TERowParallelLinear,
    #                     # TENorm significantly harms convergence when used
    #                     # for QKLayerNorm; we instead use the Apex implementation.
    #                     q_layernorm=FusedLayerNorm if qk_layernorm else IdentityOp,
    #                     k_layernorm=FusedLayerNorm if qk_layernorm else IdentityOp,
    #                 ),
    #             ),
    #             self_attn_bda=get_bias_dropout_add,
    #             # pre_moe_layernorm=TENorm,
    #             moe=moe,
    #             # moe_bda=get_bias_dropout_add,
    #             # pre_mlp_layernorm=IdentityOp,
    #             # mlp=IdentityOp,
    #             # mlp_bda=IdentityOp,
    #             # pre_mlp_layernorm=TENorm,
    #             # mlp=mlp,
    #             # mlp_bda=get_bias_dropout_add,
    #         ),
    #     )

    # print("### get_gpt_layer_with_transformer_engine_spec num_experts: {}\n moe_grouped_gemm: {}\n qk_layernorm: {}\n".format(num_experts, moe_grouped_gemm, qk_layernorm))
    moe = _get_mlp_module_spec(
        use_te=True, num_experts=num_experts, moe_grouped_gemm=moe_grouped_gemm
    )
    print("### get_gpt_layer_with_transformer_engine_spec moe: {}\n".format(moe))
    # mlp = _get_mlp_module_spec(
    #     use_te=True, num_experts=None, moe_grouped_gemm=moe_grouped_gemm
    # )
    # print("### get_gpt_layer_with_transformer_engine_spec mlp: {}\n".format(mlp))
    return ModuleSpec(
        module=TransformerCGCLayer_v3,
        submodules=TransformerCGCLayerSubmodules_v3(
            self_attention=ModuleSpec(
                module=SelfAttention,
                params={"attn_mask_type": AttnMaskType.causal},
                submodules=SelfAttentionSubmodules(
                    linear_qkv=TELayerNormColumnParallelLinear,
                    core_attention=TEDotProductAttention,
                    linear_proj=TERowParallelLinear,
                    # TENorm significantly harms convergence when used
                    # for QKLayerNorm; we instead use the Apex implementation.
                    q_layernorm=FusedLayerNorm if qk_layernorm else IdentityOp,
                    k_layernorm=FusedLayerNorm if qk_layernorm else IdentityOp,
                ),
            ),
            self_attn_bda=get_bias_dropout_add,
            pre_moe_layernorm=TENorm,
            moe=moe,
            moe_bda=get_bias_dropout_add,
            # pre_mlp_layernorm=TENorm,
            # mlp=mlp,
            # mlp_bda=get_bias_dropout_add,
        ),
    )




    # ModuleSpec(
    #     module=TransformerCGCLayer,
    #     submodules=TransformerCGCLayerSubmodules(
    #         self_attention=ModuleSpec(
    #             module=SelfAttention,
    #             params={"attn_mask_type": AttnMaskType.causal},
    #             submodules=SelfAttentionSubmodules(
    #                 linear_qkv=TELayerNormColumnParallelLinear,
    #                 core_attention=TEDotProductAttention,
    #                 linear_proj=TERowParallelLinear,
    #                 # TENorm significantly harms convergence when used
    #                 # for QKLayerNorm; we instead use the Apex implementation.
    #                 q_layernorm=FusedLayerNorm if qk_layernorm else IdentityOp,
    #                 k_layernorm=FusedLayerNorm if qk_layernorm else IdentityOp,
    #             ),
    #         ),
    #         self_attn_bda=get_bias_dropout_add,
    #         pre_mlp_layernorm=TENorm if num_experts else IdentityOp,
    #         moe=moe,
    #         mlp=mlp,
    #         mlp_bda=get_bias_dropout_add,
    #     ),
    # )


# def get_gpt_layer_local_spec(
#     num_experts: Optional[int] = None,
#     moe_grouped_gemm: Optional[bool] = False,
#     qk_layernorm: Optional[bool] = False,
# ) -> ModuleSpec:
#     """Use this spec for an implementation using only modules in Megatron-Core.


#     Args:
#         num_experts (int, optional): Number of experts. Defaults to None.
#         moe_grouped_gemm (bool, optional): To use Grouped GEMM. Defaults to False.
#         qk_layernorm (bool, optional): To use layernorm for queries/keys. Defaults to False.

#     Returns:
#         ModuleSpec: Module specification with Megatron-Core modules
#     """
#     mlp = _get_mlp_module_spec(
#         use_te=False, num_experts=num_experts, moe_grouped_gemm=moe_grouped_gemm
#     )
#     return ModuleSpec(
#         module=TransformerLayer,
#         submodules=TransformerLayerSubmodules(
#             input_layernorm=LNImpl,
#             self_attention=ModuleSpec(
#                 module=SelfAttention,
#                 params={"attn_mask_type": AttnMaskType.causal},
#                 submodules=SelfAttentionSubmodules(
#                     linear_qkv=ColumnParallelLinear,
#                     core_attention=DotProductAttention,
#                     linear_proj=RowParallelLinear,
#                     q_layernorm=LNImpl if qk_layernorm else IdentityOp,
#                     k_layernorm=LNImpl if qk_layernorm else IdentityOp,
#                 ),
#             ),
#             self_attn_bda=get_bias_dropout_add,
#             pre_mlp_layernorm=LNImpl,
#             mlp=mlp,
#             mlp_bda=get_bias_dropout_add,
#             sharded_state_dict_keys_map={
#                 'input_layernorm.': 'self_attention.linear_qkv.layer_norm_',
#                 'pre_mlp_layernorm.': 'mlp.linear_fc1.layer_norm_',
#             },
#         ),
#     )
def _get_cgc_module_spec(
        use_te: Optional[bool] = True,
    num_experts: Optional[int] = None,
    moe_grouped_gemm: Optional[bool] = False,
) -> ModuleSpec:
    """Helper function to get module spec for MLP/MoE"""
    # Mixture of experts with modules in megatron core.
    if use_te and moe_grouped_gemm:
        linear_fc1 = TEColumnParallelGroupedLinear
        linear_fc2 = TERowParallelGroupedLinear
    else:
        linear_fc1 = ColumnParallelLinear
        linear_fc2 = RowParallelLinear

    use_te_grouped_gemm = use_te and TEColumnParallelGroupedLinear is not None

    return ModuleSpec(
        module=CGCLayer,
        submodules=(
            MLPSubmodules(linear_fc1=linear_fc1, linear_fc2=linear_fc2)
            if not moe_grouped_gemm or use_te_grouped_gemm
            else None
        ),
    )


def _get_mlp_module_spec(
    use_te: Optional[bool] = True,
    num_experts: Optional[int] = None,
    moe_grouped_gemm: Optional[bool] = False,
) -> ModuleSpec:
    """Helper function to get module spec for MLP/MoE"""
    if num_experts is None:
        # Dense MLP w/ or w/o TE modules.
        # return ModuleSpec(
        #     module=CGC_MLP,
        #     submodules=MLPSubmodules(
        #         linear_fc1=TEColumnParallelLinear if use_te else ColumnParallelLinear,
        #         linear_fc2=TERowParallelLinear if use_te else RowParallelLinear,
        #     ),
        # )
        return ModuleSpec(
            module=MLP,
            submodules=MLPSubmodules(
                linear_fc1=TEColumnParallelLinear if use_te else ColumnParallelLinear,
                linear_fc2=TERowParallelLinear if use_te else RowParallelLinear,
            ),
        )
    else:
        # Mixture of experts with modules in megatron core.
        if use_te and moe_grouped_gemm:
            linear_fc1 = TEColumnParallelGroupedLinear
            linear_fc2 = TERowParallelGroupedLinear
        else:
            linear_fc1 = ColumnParallelLinear
            linear_fc2 = RowParallelLinear

        use_te_grouped_gemm = use_te and TEColumnParallelGroupedLinear is not None

        # return ModuleSpec(
        #     module=MoELayer,
        #     submodules=(
        #         MLPSubmodules(linear_fc1=linear_fc1, linear_fc2=linear_fc2)
        #         if not moe_grouped_gemm or use_te_grouped_gemm
        #         else None
        #     ),
        # )
        return ModuleSpec(
                module=MoELayerV2,
                submodules=MOESubmodules(
                    experts=MLPSubmodules(linear_fc1=linear_fc1, linear_fc2=linear_fc2)
                        if not moe_grouped_gemm or use_te_grouped_gemm
                        else None,
                    share_mlp=ModuleSpec(
                                module=MLP,
                                submodules=MLPSubmodules(
                                    linear_fc1=TEColumnParallelLinear if use_te else ColumnParallelLinear,
                                    linear_fc2=TERowParallelLinear if use_te else RowParallelLinear,
                                ),
                            ),
                ),
            )
        # return ModuleSpec(
        #         module=CGCLayer,
        #         submodules=CGCSubmodules(
        #             experts=MLPSubmodules(linear_fc1=linear_fc1, linear_fc2=linear_fc2)
        #                 if not moe_grouped_gemm or use_te_grouped_gemm
        #                 else None,
        #             share_mlp=ModuleSpec(
        #                         module=MLP,
        #                         submodules=MLPSubmodules(
        #                             linear_fc1=TEColumnParallelLinear if use_te else ColumnParallelLinear,
        #                             linear_fc2=TERowParallelLinear if use_te else RowParallelLinear,
        #                         ),
        #                     ),
        #             # expert_output_layernorm=TENorm,
        #         ),
        #     )
        # return ModuleSpec(
        #         module=CGCLayerV2,
        #         submodules=CGCSubmodulesV2(
        #             first_level_moe=MLPSubmodules(linear_fc1=linear_fc1, linear_fc2=linear_fc2)
        #                 if not moe_grouped_gemm or use_te_grouped_gemm
        #                 else None,
        #             second_level_moe=MLPSubmodules(linear_fc1=linear_fc1, linear_fc2=linear_fc2)
        #                 if not moe_grouped_gemm or use_te_grouped_gemm
        #                 else None,
        #             share_mlp=ModuleSpec(
        #                         module=MLP,
        #                         submodules=MLPSubmodules(
        #                             linear_fc1=TEColumnParallelLinear if use_te else ColumnParallelLinear,
        #                             linear_fc2=TERowParallelLinear if use_te else RowParallelLinear,
        #                         ),
        #                     ),
        #             first_level_input_layernorm=TENorm,
        #             first_level_output_bda=get_bias_dropout_add,
        #             second_level_input_layernorm=TENorm,
        #             second_level_output_bda=get_bias_dropout_add,
        #             # expert_output_layernorm=TENorm,
        #         ),
        #     )
        # return ModuleSpec(
        #         module=CGCLayerV3,
        #         submodules=CGCSubmodulesV3(
        #             first_level_moe=MLPSubmodules(linear_fc1=linear_fc1, linear_fc2=linear_fc2)
        #                 if not moe_grouped_gemm or use_te_grouped_gemm
        #                 else None,
        #             second_level_moe=MLPSubmodules(linear_fc1=linear_fc1, linear_fc2=linear_fc2)
        #                 if not moe_grouped_gemm or use_te_grouped_gemm
        #                 else None,
        #             share_mlp=ModuleSpec(
        #                         module=MLP,
        #                         submodules=MLPSubmodules(
        #                             linear_fc1=TEColumnParallelLinear if use_te else ColumnParallelLinear,
        #                             linear_fc2=TERowParallelLinear if use_te else RowParallelLinear,
        #                         ),
        #                     ),
        #             # first_level_input_layernorm=TENorm,
        #             # first_level_output_bda=get_bias_dropout_add,
        #             # second_level_input_layernorm=TENorm,
        #             # second_level_output_bda=get_bias_dropout_add,
        #             # expert_output_layernorm=TENorm,
        #         ),
        #     )
        # return ModuleSpec(
        #     module=CGCLayer,
        #     submodules=(
        #         MLPSubmodules(linear_fc1=linear_fc1, linear_fc2=linear_fc2)
        #         if not moe_grouped_gemm or use_te_grouped_gemm
        #         else None
        #     ),
        # )
        # return ModuleSpec(
        #         module=CGCLayerV2,
        #         submodules=CGCSubmodules(
        #             experts=MLPSubmodules(linear_fc1=linear_fc1, linear_fc2=linear_fc2)
        #                 if not moe_grouped_gemm or use_te_grouped_gemm
        #                 else None,
        #             share_mlp=ModuleSpec(
        #                         module=MLP,
        #                         submodules=MLPSubmodules(
        #                             linear_fc1=TEColumnParallelLinear if use_te else ColumnParallelLinear,
        #                             linear_fc2=TERowParallelLinear if use_te else RowParallelLinear,
        #                         ),
        #                     ),
        #             expert_output_layernorm=IdentityOp,
        #         ),
        #     )