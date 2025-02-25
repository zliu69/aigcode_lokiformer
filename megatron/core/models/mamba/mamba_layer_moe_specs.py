# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
from typing import Optional
from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
from megatron.core.ssm.mamba_block import (
    MambaStack, 
    MambaMoEStack, 
    MambaStackSubmodules, 
    MambaMoEStackSubmodules,
    MambaMoEStackV2, 
    MambaMoEStackSubmodulesV2,
)
from megatron.core.ssm.mamba_layer import MambaLayer, MambaLayerSubmodules
from megatron.core.ssm.mamba_mixer import MambaMixer, MambaMixerSubmodules
from megatron.core.transformer.moe.moe_layer import MoELayer, MoESubmodules
from megatron.core.transformer.attention import SelfAttention, SelfAttentionSubmodules
from megatron.core.transformer.custom_layers.transformer_engine import (
    TEDotProductAttention,
    TELayerNormColumnParallelLinear,
    TERowParallelLinear,
    TERowParallelGroupedLinear,
    TEColumnParallelGroupedLinear,

)
try:
    from megatron.core.extensions.transformer_engine import (
        TEColumnParallelLinear,
        TEDotProductAttention,
        TELayerNormColumnParallelLinear,
        TELinear,
        TENorm,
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
    from megatron.core.transformer.torch_norm import WrappedTorchNorm

    warnings.warn('Apex is not installed. Falling back to Torch Norm')
    LNImpl = WrappedTorchNorm

from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer, TransformerLayerSubmodules
from megatron.core.transformer.moe.experts import GroupedMLP, SequentialMLP, TEGroupedMLP
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_local_spec,
    get_gpt_layer_with_transformer_engine_spec,
    get_gpt_layer_with_transformer_engine_spec_mamba,
    get_gpt_layer_local_spec_mamba,
)
# mamba_moe_stack_spec = ModuleSpec(
#     module=MambaMoEStack,
#     submodules=MambaMoEStackSubmodules(
#         mamba_layer=ModuleSpec(
#             module=MambaLayer,
#             submodules=MambaLayerSubmodules(
#                 mixer=ModuleSpec(
#                     module=MambaMixer,
#                     submodules=MambaMixerSubmodules(
#                         in_proj=TELayerNormColumnParallelLinear, out_proj=TERowParallelLinear
#                     ),
#                 ),
#                 mamba_bda=get_bias_dropout_add,
#             ),
#         ),
#         # Started with spec from gpt_layer_specs.py (with MLP removed)
#         # Using the TE spec because we had problems getting the non-TE spec
#         # working
#         attention_layer=ModuleSpec(
#             module=TransformerLayer,
#             submodules=TransformerLayerSubmodules(
#                 self_attention=ModuleSpec(
#                     module=SelfAttention,
#                     params={"attn_mask_type": AttnMaskType.causal},
#                     submodules=SelfAttentionSubmodules(
#                         linear_qkv=TELayerNormColumnParallelLinear,
#                         core_attention=TEDotProductAttention,
#                         linear_proj=TERowParallelLinear,
#                     ),
#                 ),
#                 self_attn_bda=get_bias_dropout_add,
#             ),
#         ),
#         # Started with spec from gpt_layer_specs.py
#         # Using the TE spec because we had problems getting the non-TE spec
#         # working
#         mlp_layer=ModuleSpec(
#             module=TransformerLayer,
#             submodules=TransformerLayerSubmodules(
#                 mlp=ModuleSpec(
#                     module=MLP,
#                     submodules=MLPSubmodules(
#                         linear_fc1=TELayerNormColumnParallelLinear, linear_fc2=TERowParallelLinear
#                     ),
#                 ),
#                 mlp_bda=get_bias_dropout_add,
#             ),
#         ),
#         moe_layer=ModuleSpec(
#             module=TransformerLayer,
#             submodules=TransformerLayerSubmodules(
#                 mlp=ModuleSpec(
#                     module=MoELayer,
#                     submodules=MoESubmodules(  # Direct MLPSubmodules instance
#                         linear_fc1=TEColumnParallelGroupedLinear,
#                         linear_fc2=TERowParallelGroupedLinear,
#                     ),
#                 ),
#                 mlp_bda=get_bias_dropout_add,
#             ),
#         ),
        
#     ),
# )
def get_mamba_moe_stack_spec(config: TransformerConfig, use_transformer_engine: bool = True):
    """Get the mamba moe stack spec based on config and transformer engine flag."""
    
    if use_transformer_engine:
        base_spec_func = get_gpt_layer_with_transformer_engine_spec_mamba
    else:
        base_spec_func = get_gpt_layer_local_spec_mamba

    # Define the mamba layer spec
    mamba_layer_spec = ModuleSpec(
        module=MambaLayer,
        submodules=MambaLayerSubmodules(
            mixer=ModuleSpec(
                module=MambaMixer,
                submodules=MambaMixerSubmodules(
                    in_proj=TELayerNormColumnParallelLinear if use_transformer_engine else ColumnParallelLinear,
                    out_proj=TERowParallelLinear if use_transformer_engine else RowParallelLinear,
                ),
            ),
            mamba_bda=get_bias_dropout_add,
        ),
    )
    attention_layer_spec = base_spec_func(
        layer_type='attention',
        num_experts=None,
        qk_layernorm=config.qk_layernorm,
        multi_latent_attention=config.multi_latent_attention,
        fp8=getattr(config, 'fp8', None),
    )

    attention_moe_layer_spec = base_spec_func(
        layer_type='attention_moe',
        num_experts=config.num_moe_experts,
        qk_layernorm=config.qk_layernorm,
        multi_latent_attention=config.multi_latent_attention,
        moe_grouped_gemm=config.moe_grouped_gemm,
        moe_use_legacy_grouped_gemm=config.moe_use_legacy_grouped_gemm,
        fp8=getattr(config, 'fp8', None),
    )

    mlp_layer_spec = base_spec_func(
        layer_type='mlp',
        num_experts=None,
        qk_layernorm=config.qk_layernorm,
        fp8=getattr(config, 'fp8', None),
    )

    moe_layer_spec = base_spec_func(
        layer_type='moe',
        num_experts=config.num_moe_experts,
        moe_grouped_gemm=config.moe_grouped_gemm,
        moe_use_legacy_grouped_gemm=config.moe_use_legacy_grouped_gemm,
        qk_layernorm=config.qk_layernorm,
        fp8=getattr(config, 'fp8', None),
    )

    # return ModuleSpec(
    #     module=MambaMoEStack,
    #     submodules=MambaMoEStackSubmodules(
    #         mamba_layer=mamba_layer_spec,
    #         attention_layer=attention_layer_spec,
    #         mlp_layer=mlp_layer_spec,
    #         moe_layer=moe_layer_spec,
    #     ),
    # )
    return ModuleSpec(
            module=MambaMoEStackV2,
            submodules=MambaMoEStackSubmodulesV2(
                mamba_layer=mamba_layer_spec,
                attention_layer=attention_layer_spec,
                attention_moe_layer=attention_moe_layer_spec,
                mlp_layer=mlp_layer_spec,
                moe_layer=moe_layer_spec,
            ),
        )