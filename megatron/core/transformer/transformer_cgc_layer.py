# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

from abc import ABC
from dataclasses import dataclass, field
from typing import Dict, Optional, Union

import torch

from megatron.core import parallel_state, tensor_parallel
from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.dist_checkpointing.utils import apply_prefix_mapping
from megatron.core.transformer.identity_op import IdentityFuncOp, IdentityOp
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import make_viewless_tensor
from megatron.core.transformer.transformer_layer import BaseTransformerLayer
# from megatron.core.tensor_parallel import get_cuda_rng_tracker
try:
    from causal_conv1d import (
        causal_conv1d_fn, 
        # causal_conv1d_update,
    )
except ImportError:
    causal_conv1d_fn = None
    # causal_conv1d_update = None
try:
    from einops import rearrange, repeat
except ImportError:
    raise ImportError("einops is required by the Mamba model but cannot be imported")



@dataclass
class TransformerCGCLayerSubmodules:
    input_layernorm: Union[ModuleSpec, type] = IdentityOp
    self_attention: Union[ModuleSpec, type] = IdentityOp
    self_attn_bda: Union[ModuleSpec, type] = IdentityFuncOp

    pre_cross_attn_layernorm: Union[ModuleSpec, type] = IdentityOp
    cross_attention: Union[ModuleSpec, type] = IdentityOp
    cross_attn_bda: Union[ModuleSpec, type] = IdentityFuncOp

    pre_mlp_layernorm: Union[ModuleSpec, type] = IdentityOp
    mlp: Union[ModuleSpec, type] = IdentityOp
    mlp_bda: Union[ModuleSpec, type] = IdentityFuncOp
    moe: Union[ModuleSpec, type] = IdentityOp
    # moe_bda: Union[ModuleSpec, type] = IdentityFuncOp

    # Mapping for sharded tensor keys to be applied in `sharded_state_dict` method
    sharded_state_dict_keys_map: Dict[str, str] = field(default_factory=dict)


class TransformerCGCLayer(MegatronModule, BaseTransformerLayer):
    """A single transformer layer.

    Transformer layer takes input with size [s, b, h] and returns an
    output of the same size.
    """

    def __init__(
        self,
        config: TransformerConfig,
        submodules: TransformerCGCLayerSubmodules,
        layer_number: int = 1,
        hidden_dropout: float = None,
    ):
        super().__init__(config=config)
        self.submodules_config = submodules

        self.layer_number = layer_number + self._get_layer_offset()
        self.hidden_dropout = config.hidden_dropout if hidden_dropout is None else hidden_dropout

        # [Module 1: Input Layernorm] Optional Layernorm on the input data
        # TODO: add pytorch only layernorm
        self.input_layernorm = build_module(
            submodules.input_layernorm,
            config=self.config,
            hidden_size=self.config.hidden_size,
            eps=self.config.layernorm_epsilon,
        )

        # [Module 2: SelfAttention]
        self.self_attention = build_module(
            submodules.self_attention, config=self.config, layer_number=layer_number
        )

        # [Module 3: BiasDropoutFusion]
        self.self_attn_bda = build_module(submodules.self_attn_bda)

        # [Module 4: Post SelfAttention] Optional Layernorm after self-attn
        self.pre_cross_attn_layernorm = build_module(
            submodules.pre_cross_attn_layernorm,
            config=self.config,
            hidden_size=self.config.hidden_size,
            eps=self.config.layernorm_epsilon,
        )

        # [Module 5: CrossAttention]
        self.cross_attention = build_module(
            submodules.cross_attention, config=self.config, layer_number=layer_number
        )

        # [Module 6: BiasDropoutFusion]
        self.cross_attn_bda = build_module(submodules.cross_attn_bda, config=self.config)

        # [Module 7: Pre MLP] Optional Layernorm before MLP
        self.pre_mlp_layernorm = build_module(
            submodules.pre_mlp_layernorm,
            config=self.config,
            hidden_size=self.config.hidden_size,
            eps=self.config.layernorm_epsilon,
        )

        # [Module 8: MOE block]
        # TODO how to set the gpt_layer_spec.py when we have moe_frequency > 1,
        #      where MLP and MoE layer both appear alternately?
        self.moe = build_module(submodules.moe, config=self.config)
        if hasattr(self.moe, 'set_layer_number'):
            self.moe.set_layer_number(self.layer_number)

        # [Module 9: MLP block]
        # TODO how to set the gpt_layer_spec.py when we have moe_frequency > 1,
        #      where MLP and MoE layer both appear alternately?
        self.mlp = build_module(submodules.mlp, config=self.config)
        if hasattr(self.mlp, 'set_layer_number'):
            self.mlp.set_layer_number(self.layer_number)

        # [Module 10: BiasDropoutFusion]
        self.mlp_bda = build_module(submodules.mlp_bda)

        # @jcasper how should we handle nvfuser?
        # Set bias+dropout+add fusion grad_enable execution handler.
        # TORCH_MAJOR = int(torch.__version__.split('.')[0])
        # TORCH_MINOR = int(torch.__version__.split('.')[1])
        # use_nvfuser = TORCH_MAJOR > 1 or (TORCH_MAJOR == 1 and TORCH_MINOR >= 10)
        # self.bias_dropout_add_exec_handler = nullcontext if use_nvfuser else torch.enable_grad
        self.bias_dropout_add_exec_handler = torch.enable_grad

    def _get_layer_offset(self):

        pipeline_rank = parallel_state.get_pipeline_model_parallel_rank()

        num_layers_per_pipeline_rank = (
            self.config.num_layers // parallel_state.get_pipeline_model_parallel_world_size()
        )

        if parallel_state.get_virtual_pipeline_model_parallel_world_size() is not None:
            vp_rank = parallel_state.get_virtual_pipeline_model_parallel_rank()
            vp_size = parallel_state.get_virtual_pipeline_model_parallel_world_size()

            total_num_layers = self.config.num_layers
            num_layers_per_virtual_rank = num_layers_per_pipeline_rank // vp_size
            total_virtual_chunks = total_num_layers // vp_size
            offset = vp_rank * total_virtual_chunks + (pipeline_rank * num_layers_per_virtual_rank)

        else:
            # Each stage gets a contiguous set of layers.
            if parallel_state.get_pipeline_model_parallel_world_size() > 1:
                offset = pipeline_rank * num_layers_per_pipeline_rank
            else:
                offset = 0

        return offset

    def forward(
        self,
        hidden_states,
        attention_mask,
        context=None,
        context_mask=None,
        rotary_pos_emb=None,
        inference_params=None,
        packed_seq_params=None,
    ):
        # hidden_states: [s, b, h]

        # Residual connection.
        residual = hidden_states

        # Optional Input Layer norm
        input_layernorm_output = self.input_layernorm(hidden_states)

        # Self attention.
        attention_output_with_bias = self.self_attention(
            input_layernorm_output,
            attention_mask=attention_mask,
            inference_params=inference_params,
            rotary_pos_emb=rotary_pos_emb,
            packed_seq_params=packed_seq_params,
        )

        # TODO: could we move `bias_dropout_add_exec_handler` itself
        # inside the module provided in the `bias_dropout_add_spec` module?
        with self.bias_dropout_add_exec_handler():
            hidden_states = self.self_attn_bda(self.training, self.config.bias_dropout_fusion)(
                attention_output_with_bias, residual, self.hidden_dropout
            )

        # Residual connection.
        residual = hidden_states

        # Optional Layer norm after self-attention
        pre_cross_attn_layernorm_output = self.pre_cross_attn_layernorm(hidden_states)

        # Cross attention.
        attention_output_with_bias = self.cross_attention(
            pre_cross_attn_layernorm_output,
            attention_mask=context_mask,
            key_value_states=context,
            inference_params=inference_params,
        )

        if isinstance(attention_output_with_bias, dict) and "context" in attention_output_with_bias:
            context = attention_output_with_bias["context"]

        # TODO: could we move `bias_dropout_add_exec_handler` itself
        # inside the module provided in the `bias_dropout_add_spec` module?
        with self.bias_dropout_add_exec_handler():
            hidden_states = self.cross_attn_bda(self.training, self.config.bias_dropout_fusion)(
                attention_output_with_bias, residual, self.hidden_dropout
            )

        # Residual connection.
        residual = hidden_states

        # Optional Layer norm post the cross-attention.
        pre_mlp_layernorm_output = self.pre_mlp_layernorm(hidden_states)
        
        # MOE.
        moe_output_wo_bias, _ = self.moe(pre_mlp_layernorm_output)
        # print("CGC transformer shape: {}".format(moe_output_wo_bias.shape))

        # MLP.
        mlp_output_with_bias = self.mlp(moe_output_wo_bias)
        # print("mlp_output_with_bias shape: {}".format(mlp_output_with_bias[0].shape))


        # TODO: could we move `bias_dropout_add_exec_handler` itself
        # inside the module provided in the `bias_dropout_add_spec` module?
        with self.bias_dropout_add_exec_handler():
            hidden_states = self.mlp_bda(self.training, self.config.bias_dropout_fusion)(
                mlp_output_with_bias, residual, self.hidden_dropout
            )

        # Jit compiled function creates 'view' tensor. This tensor
        # potentially gets saved in the MPU checkpoint function context,
        # which rejects view tensors. While making a viewless tensor here
        # won't result in memory savings (like the data loader, or
        # p2p_communication), it serves to document the origin of this
        # 'view' tensor.
        output = make_viewless_tensor(
            inp=hidden_states, requires_grad=hidden_states.requires_grad, keep_graph=True
        )

        return output, context

    def sharded_state_dict(
        self, prefix: str = '', sharded_offsets: tuple = (), metadata: Optional[dict] = None
    ) -> ShardedStateDict:
        sharded_state_dict = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        prefixed_map = {
            f'{prefix}{k}': f'{prefix}{v}'
            for k, v in self.submodules_config.sharded_state_dict_keys_map.items()
        }
        if prefixed_map:
            apply_prefix_mapping(sharded_state_dict, prefixed_map)
        return sharded_state_dict
    
@dataclass
class TransformerCGCLayerSubmodules_v2:
    input_layernorm: Union[ModuleSpec, type] = IdentityOp
    self_attention: Union[ModuleSpec, type] = IdentityOp
    self_attn_bda: Union[ModuleSpec, type] = IdentityFuncOp

    pre_cross_attn_layernorm: Union[ModuleSpec, type] = IdentityOp
    cross_attention: Union[ModuleSpec, type] = IdentityOp
    cross_attn_bda: Union[ModuleSpec, type] = IdentityFuncOp

    # pre_mlp_layernorm: Union[ModuleSpec, type] = IdentityOp
    # mlp: Union[ModuleSpec, type] = IdentityOp
    # mlp_bda: Union[ModuleSpec, type] = IdentityFuncOp
    pre_moe_layernorm: Union[ModuleSpec, type] = IdentityOp
    moe: Union[ModuleSpec, type] = IdentityOp
    moe_bda: Union[ModuleSpec, type] = IdentityFuncOp

    # Mapping for sharded tensor keys to be applied in `sharded_state_dict` method
    sharded_state_dict_keys_map: Dict[str, str] = field(default_factory=dict)
    

class TransformerCGCLayer_v2(MegatronModule, BaseTransformerLayer):
    """A single transformer layer.

    Transformer layer takes input with size [s, b, h] and returns an
    output of the same size.
    """

    def __init__(
        self,
        config: TransformerConfig,
        submodules: TransformerCGCLayerSubmodules_v2,
        layer_number: int = 1,
        hidden_dropout: float = None,
    ):
        super().__init__(config=config)
        self.submodules_config = submodules

        self.layer_number = layer_number + self._get_layer_offset()
        self.hidden_dropout = config.hidden_dropout if hidden_dropout is None else hidden_dropout

        # [Module 1: Input Layernorm] Optional Layernorm on the input data
        # TODO: add pytorch only layernorm
        self.input_layernorm = build_module(
            submodules.input_layernorm,
            config=self.config,
            hidden_size=self.config.hidden_size,
            eps=self.config.layernorm_epsilon,
        )

        # [Module 2: SelfAttention]
        self.self_attention = build_module(
            submodules.self_attention, config=self.config, layer_number=layer_number
        )

        # [Module 3: BiasDropoutFusion]
        self.self_attn_bda = build_module(submodules.self_attn_bda)

        # [Module 4: Post SelfAttention] Optional Layernorm after self-attn
        self.pre_cross_attn_layernorm = build_module(
            submodules.pre_cross_attn_layernorm,
            config=self.config,
            hidden_size=self.config.hidden_size,
            eps=self.config.layernorm_epsilon,
        )

        # [Module 5: CrossAttention]
        self.cross_attention = build_module(
            submodules.cross_attention, config=self.config, layer_number=layer_number
        )

        # [Module 6: BiasDropoutFusion]
        self.cross_attn_bda = build_module(submodules.cross_attn_bda, config=self.config)

        # [Module 7: Pre MLP] Optional Layernorm before MLP
        self.pre_moe_layernorm = build_module(
            submodules.pre_moe_layernorm,
            config=self.config,
            hidden_size=self.config.hidden_size,
            eps=self.config.layernorm_epsilon,
        )

        # [Module 8: MOE block]
        # TODO how to set the gpt_layer_spec.py when we have moe_frequency > 1,
        #      where MLP and MoE layer both appear alternately?
        self.moe = build_module(submodules.moe, config=self.config)
        if hasattr(self.moe, 'set_layer_number'):
            self.moe.set_layer_number(self.layer_number)

         # [Module 9: BiasDropoutFusion]
        self.moe_bda = build_module(submodules.moe_bda)

        # # [Module 10: Pre MLP] Optional Layernorm before MLP
        # self.pre_mlp_layernorm = build_module(
        #     submodules.pre_mlp_layernorm,
        #     config=self.config,
        #     hidden_size=self.config.hidden_size, 
        #     # if self.config.moe_output_connection_type == "stack" else self.config.hidden_size * (self.config.moe_router_topk + self.config.shared_experts_num),
        #     eps=self.config.layernorm_epsilon,
        # )

        # # [Module 11: MLP block]
        # # TODO how to set the gpt_layer_spec.py when we have moe_frequency > 1,
        # #      where MLP and MoE layer both appear alternately?
        # self.mlp = build_module(submodules.mlp, config=self.config)
        # if hasattr(self.mlp, 'set_layer_number'):
        #     self.mlp.set_layer_number(self.layer_number)

        # # [Module 12: BiasDropoutFusion]
        # self.mlp_bda = build_module(submodules.mlp_bda)

        # @jcasper how should we handle nvfuser?
        # Set bias+dropout+add fusion grad_enable execution handler.
        # TORCH_MAJOR = int(torch.__version__.split('.')[0])
        # TORCH_MINOR = int(torch.__version__.split('.')[1])
        # use_nvfuser = TORCH_MAJOR > 1 or (TORCH_MAJOR == 1 and TORCH_MINOR >= 10)
        # self.bias_dropout_add_exec_handler = nullcontext if use_nvfuser else torch.enable_grad
        self.bias_dropout_add_exec_handler = torch.enable_grad

    def _get_layer_offset(self):

        pipeline_rank = parallel_state.get_pipeline_model_parallel_rank()

        num_layers_per_pipeline_rank = (
            self.config.num_layers // parallel_state.get_pipeline_model_parallel_world_size()
        )

        if parallel_state.get_virtual_pipeline_model_parallel_world_size() is not None:
            vp_rank = parallel_state.get_virtual_pipeline_model_parallel_rank()
            vp_size = parallel_state.get_virtual_pipeline_model_parallel_world_size()

            total_num_layers = self.config.num_layers
            num_layers_per_virtual_rank = num_layers_per_pipeline_rank // vp_size
            total_virtual_chunks = total_num_layers // vp_size
            offset = vp_rank * total_virtual_chunks + (pipeline_rank * num_layers_per_virtual_rank)

        else:
            # Each stage gets a contiguous set of layers.
            if parallel_state.get_pipeline_model_parallel_world_size() > 1:
                offset = pipeline_rank * num_layers_per_pipeline_rank
            else:
                offset = 0

        return offset

    def forward(
        self,
        hidden_states,
        attention_mask,
        context=None,
        context_mask=None,
        rotary_pos_emb=None,
        inference_params=None,
        packed_seq_params=None,
    ):
        # hidden_states: [s, b, h]

        # Residual connection.
        residual = hidden_states

        # Optional Input Layer norm
        input_layernorm_output = self.input_layernorm(hidden_states)

        # Self attention.
        attention_output_with_bias = self.self_attention(
            input_layernorm_output,
            attention_mask=attention_mask,
            inference_params=inference_params,
            rotary_pos_emb=rotary_pos_emb,
            packed_seq_params=packed_seq_params,
        )

        # TODO: could we move `bias_dropout_add_exec_handler` itself
        # inside the module provided in the `bias_dropout_add_spec` module?
        with self.bias_dropout_add_exec_handler():
            hidden_states = self.self_attn_bda(self.training, self.config.bias_dropout_fusion)(
                attention_output_with_bias, residual, self.hidden_dropout
            )

        # Residual connection.
        residual = hidden_states

        # Optional Layer norm after self-attention
        pre_cross_attn_layernorm_output = self.pre_cross_attn_layernorm(hidden_states)

        # Cross attention.
        attention_output_with_bias = self.cross_attention(
            pre_cross_attn_layernorm_output,
            attention_mask=context_mask,
            key_value_states=context,
            inference_params=inference_params,
        )

        if isinstance(attention_output_with_bias, dict) and "context" in attention_output_with_bias:
            context = attention_output_with_bias["context"]

        # TODO: could we move `bias_dropout_add_exec_handler` itself
        # inside the module provided in the `bias_dropout_add_spec` module?
        with self.bias_dropout_add_exec_handler():
            hidden_states = self.cross_attn_bda(self.training, self.config.bias_dropout_fusion)(
                attention_output_with_bias, residual, self.hidden_dropout
            )
        ### cgc v2
        # hidden_states = self.moe(hidden_states)
        # Residual connection.
        # cat
        # residual_moe = hidden_states.view(hidden_states.size(0), hidden_states.size(1), 1, hidden_states.size(2)).expand(-1,-1,self.config.moe_router_topk,-1).contiguous().view(hidden_states.size(0), hidden_states.size(1), self.config.moe_router_topk * hidden_states.size(2))
        #stack
        residual = hidden_states
        # Residual connection.
        # residual = hidden_states
        
        # Optional Layer norm post the cross-attention.
        pre_moe_layernorm_output = self.pre_moe_layernorm(hidden_states)
    
        # MOE.
        moe_output_with_bias = self.moe(pre_moe_layernorm_output)
        # print("### TransformerLayer_v2 moe_output_wo_bias shape: {}\n moe_output_wo_bias: {}\n".format(moe_output_wo_bias.shape, moe_output_wo_bias))

        # TODO: could we move `bias_dropout_add_exec_handler` itself
        # inside the module provided in the `bias_dropout_add_spec` module?
        with self.bias_dropout_add_exec_handler():
            hidden_states = self.moe_bda(self.training, self.config.bias_dropout_fusion)(
                moe_output_with_bias, residual, self.hidden_dropout
                # moe_output_with_bias, residual_moe, self.hidden_dropout
            )

        
        # Residual connection.
        # residual = hidden_states
        # # Optional Layer norm post the cross-attention.
        # # pre_mlp_layernorm_output = self.pre_mlp_layernorm(moe_output_with_bias[0])
        # pre_mlp_layernorm_output = self.pre_mlp_layernorm(hidden_states)

        # # MLP.
        # mlp_output_with_bias = self.mlp(pre_mlp_layernorm_output)

        # # MLP.
        # # mlp_output_with_bias = self.mlp(pre_mlp_layernorm_output)

        # # TODO: could we move `bias_dropout_add_exec_handler` itself
        # # inside the module provided in the `bias_dropout_add_spec` module?
        # with self.bias_dropout_add_exec_handler():
        #     hidden_states = self.mlp_bda(self.training, self.config.bias_dropout_fusion)(
        #         mlp_output_with_bias, residual, self.hidden_dropout
        #     )
        # print("### TransformerLayer_v2 forward hidden_states: {}\n shape: {}\n".format(hidden_states,hidden_states.shape))
        # Jit compiled function creates 'view' tensor. This tensor
        # potentially gets saved in the MPU checkpoint function context,
        # which rejects view tensors. While making a viewless tensor here
        # won't result in memory savings (like the data loader, or
        # p2p_communication), it serves to document the origin of this
        # 'view' tensor.
        output = make_viewless_tensor(
            inp=hidden_states, requires_grad=hidden_states.requires_grad, keep_graph=True
        )
        # print("### TransformerLayer_v2 make_viewless_tensor output: {}\n shape: {}\n".format(output,output.shape))

        return output, context

    def sharded_state_dict(
        self, prefix: str = '', sharded_offsets: tuple = (), metadata: Optional[dict] = None
    ) -> ShardedStateDict:
        sharded_state_dict = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        prefixed_map = {
            f'{prefix}{k}': f'{prefix}{v}'
            for k, v in self.submodules_config.sharded_state_dict_keys_map.items()
        }
        if prefixed_map:
            apply_prefix_mapping(sharded_state_dict, prefixed_map)
        return sharded_state_dict
    
@dataclass
class TransformerCGCLayerSubmodules_v4:
    input_layernorm: Union[ModuleSpec, type] = IdentityOp
    self_attention: Union[ModuleSpec, type] = IdentityOp
    self_attn_bda: Union[ModuleSpec, type] = IdentityFuncOp

    pre_cross_attn_layernorm: Union[ModuleSpec, type] = IdentityOp
    cross_attention: Union[ModuleSpec, type] = IdentityOp
    cross_attn_bda: Union[ModuleSpec, type] = IdentityFuncOp

    # pre_mlp_layernorm: Union[ModuleSpec, type] = IdentityOp
    # mlp: Union[ModuleSpec, type] = IdentityOp
    # mlp_bda: Union[ModuleSpec, type] = IdentityFuncOp
    # pre_moe_layernorm: Union[ModuleSpec, type] = IdentityOp
    moe: Union[ModuleSpec, type] = IdentityOp
    # moe_bda: Union[ModuleSpec, type] = IdentityFuncOp

    # Mapping for sharded tensor keys to be applied in `sharded_state_dict` method
    sharded_state_dict_keys_map: Dict[str, str] = field(default_factory=dict)
    
class TransformerCGCLayer_v4(MegatronModule, BaseTransformerLayer):
    """A single transformer layer.

    Transformer layer takes input with size [s, b, h] and returns an
    output of the same size.
    """

    def __init__(
        self,
        config: TransformerConfig,
        submodules: TransformerCGCLayerSubmodules_v4,
        layer_number: int = 1,
        hidden_dropout: float = None,
    ):
        super().__init__(config=config)
        self.submodules_config = submodules

        self.layer_number = layer_number + self._get_layer_offset()
        self.hidden_dropout = config.hidden_dropout if hidden_dropout is None else hidden_dropout

        # [Module 1: Input Layernorm] Optional Layernorm on the input data
        # TODO: add pytorch only layernorm
        self.input_layernorm = build_module(
            submodules.input_layernorm,
            config=self.config,
            hidden_size=self.config.hidden_size,
            eps=self.config.layernorm_epsilon,
        )

        # [Module 2: SelfAttention]
        self.self_attention = build_module(
            submodules.self_attention, config=self.config, layer_number=layer_number
        )

        # [Module 3: BiasDropoutFusion]
        self.self_attn_bda = build_module(submodules.self_attn_bda)

        # [Module 4: Post SelfAttention] Optional Layernorm after self-attn
        self.pre_cross_attn_layernorm = build_module(
            submodules.pre_cross_attn_layernorm,
            config=self.config,
            hidden_size=self.config.hidden_size,
            eps=self.config.layernorm_epsilon,
        )

        # [Module 5: CrossAttention]
        self.cross_attention = build_module(
            submodules.cross_attention, config=self.config, layer_number=layer_number
        )

        # [Module 6: BiasDropoutFusion]
        self.cross_attn_bda = build_module(submodules.cross_attn_bda, config=self.config)

        # [Module 7: Pre MLP] Optional Layernorm before MLP
        # self.pre_moe_layernorm = build_module(
        #     submodules.pre_moe_layernorm,
        #     config=self.config,
        #     hidden_size=self.config.hidden_size,
        #     eps=self.config.layernorm_epsilon,
        # )

        # [Module 8: MOE block]
        # TODO how to set the gpt_layer_spec.py when we have moe_frequency > 1,
        #      where MLP and MoE layer both appear alternately?
        self.moe = build_module(submodules.moe, config=self.config)
        if hasattr(self.moe, 'set_layer_number'):
            self.moe.set_layer_number(self.layer_number)

         # [Module 9: BiasDropoutFusion]
        # self.moe_bda = build_module(submodules.moe_bda)

        # # [Module 10: Pre MLP] Optional Layernorm before MLP
        # self.pre_mlp_layernorm = build_module(
        #     submodules.pre_mlp_layernorm,
        #     config=self.config,
        #     hidden_size=self.config.hidden_size, 
        #     # if self.config.moe_output_connection_type == "stack" else self.config.hidden_size * (self.config.moe_router_topk + self.config.shared_experts_num),
        #     eps=self.config.layernorm_epsilon,
        # )

        # # [Module 11: MLP block]
        # # TODO how to set the gpt_layer_spec.py when we have moe_frequency > 1,
        # #      where MLP and MoE layer both appear alternately?
        # self.mlp = build_module(submodules.mlp, config=self.config)
        # if hasattr(self.mlp, 'set_layer_number'):
        #     self.mlp.set_layer_number(self.layer_number)

        # # [Module 12: BiasDropoutFusion]
        # self.mlp_bda = build_module(submodules.mlp_bda)

        # @jcasper how should we handle nvfuser?
        # Set bias+dropout+add fusion grad_enable execution handler.
        # TORCH_MAJOR = int(torch.__version__.split('.')[0])
        # TORCH_MINOR = int(torch.__version__.split('.')[1])
        # use_nvfuser = TORCH_MAJOR > 1 or (TORCH_MAJOR == 1 and TORCH_MINOR >= 10)
        # self.bias_dropout_add_exec_handler = nullcontext if use_nvfuser else torch.enable_grad
        self.bias_dropout_add_exec_handler = torch.enable_grad

    def _get_layer_offset(self):

        pipeline_rank = parallel_state.get_pipeline_model_parallel_rank()

        num_layers_per_pipeline_rank = (
            self.config.num_layers // parallel_state.get_pipeline_model_parallel_world_size()
        )

        if parallel_state.get_virtual_pipeline_model_parallel_world_size() is not None:
            vp_rank = parallel_state.get_virtual_pipeline_model_parallel_rank()
            vp_size = parallel_state.get_virtual_pipeline_model_parallel_world_size()

            total_num_layers = self.config.num_layers
            num_layers_per_virtual_rank = num_layers_per_pipeline_rank // vp_size
            total_virtual_chunks = total_num_layers // vp_size
            offset = vp_rank * total_virtual_chunks + (pipeline_rank * num_layers_per_virtual_rank)

        else:
            # Each stage gets a contiguous set of layers.
            if parallel_state.get_pipeline_model_parallel_world_size() > 1:
                offset = pipeline_rank * num_layers_per_pipeline_rank
            else:
                offset = 0

        return offset

    def forward(
        self,
        hidden_states,
        attention_mask,
        context=None,
        context_mask=None,
        rotary_pos_emb=None,
        inference_params=None,
        packed_seq_params=None,
    ):
        # hidden_states: [s, b, h]

        # Residual connection.
        residual = hidden_states

        # Optional Input Layer norm
        input_layernorm_output = self.input_layernorm(hidden_states)

        # Self attention.
        attention_output_with_bias = self.self_attention(
            input_layernorm_output,
            attention_mask=attention_mask,
            inference_params=inference_params,
            rotary_pos_emb=rotary_pos_emb,
            packed_seq_params=packed_seq_params,
        )

        # TODO: could we move `bias_dropout_add_exec_handler` itself
        # inside the module provided in the `bias_dropout_add_spec` module?
        with self.bias_dropout_add_exec_handler():
            hidden_states = self.self_attn_bda(self.training, self.config.bias_dropout_fusion)(
                attention_output_with_bias, residual, self.hidden_dropout
            )

        # Residual connection.
        residual = hidden_states

        # Optional Layer norm after self-attention
        pre_cross_attn_layernorm_output = self.pre_cross_attn_layernorm(hidden_states)

        # Cross attention.
        attention_output_with_bias = self.cross_attention(
            pre_cross_attn_layernorm_output,
            attention_mask=context_mask,
            key_value_states=context,
            inference_params=inference_params,
        )

        if isinstance(attention_output_with_bias, dict) and "context" in attention_output_with_bias:
            context = attention_output_with_bias["context"]

        # TODO: could we move `bias_dropout_add_exec_handler` itself
        # inside the module provided in the `bias_dropout_add_spec` module?
        with self.bias_dropout_add_exec_handler():
            hidden_states = self.cross_attn_bda(self.training, self.config.bias_dropout_fusion)(
                attention_output_with_bias, residual, self.hidden_dropout
            )
        ### cgc v2
        hidden_states = self.moe(hidden_states)
        # Residual connection.
        # cat
        # residual_moe = hidden_states.view(hidden_states.size(0), hidden_states.size(1), 1, hidden_states.size(2)).expand(-1,-1,self.config.moe_router_topk,-1).contiguous().view(hidden_states.size(0), hidden_states.size(1), self.config.moe_router_topk * hidden_states.size(2))
        # #stack
        # residual = hidden_states
        # # Residual connection.
        # # residual = hidden_states
        
        # # Optional Layer norm post the cross-attention.
        # pre_moe_layernorm_output = self.pre_moe_layernorm(hidden_states)
    
        # # MOE.
        # moe_output_with_bias = self.moe(pre_moe_layernorm_output)
        # # print("### TransformerLayer_v2 moe_output_wo_bias shape: {}\n moe_output_wo_bias: {}\n".format(moe_output_wo_bias.shape, moe_output_wo_bias))

        # # TODO: could we move `bias_dropout_add_exec_handler` itself
        # # inside the module provided in the `bias_dropout_add_spec` module?
        # with self.bias_dropout_add_exec_handler():
        #     hidden_states = self.moe_bda(self.training, self.config.bias_dropout_fusion)(
        #         moe_output_with_bias, residual, self.hidden_dropout
        #         # moe_output_with_bias, residual_moe, self.hidden_dropout
        #     )

        
        # Residual connection.
        # residual = hidden_states
        # # Optional Layer norm post the cross-attention.
        # # pre_mlp_layernorm_output = self.pre_mlp_layernorm(moe_output_with_bias[0])
        # pre_mlp_layernorm_output = self.pre_mlp_layernorm(hidden_states)

        # # MLP.
        # mlp_output_with_bias = self.mlp(pre_mlp_layernorm_output)

        # # MLP.
        # # mlp_output_with_bias = self.mlp(pre_mlp_layernorm_output)

        # # TODO: could we move `bias_dropout_add_exec_handler` itself
        # # inside the module provided in the `bias_dropout_add_spec` module?
        # with self.bias_dropout_add_exec_handler():
        #     hidden_states = self.mlp_bda(self.training, self.config.bias_dropout_fusion)(
        #         mlp_output_with_bias, residual, self.hidden_dropout
        #     )
        # print("### TransformerLayer_v2 forward hidden_states: {}\n shape: {}\n".format(hidden_states,hidden_states.shape))
        # Jit compiled function creates 'view' tensor. This tensor
        # potentially gets saved in the MPU checkpoint function context,
        # which rejects view tensors. While making a viewless tensor here
        # won't result in memory savings (like the data loader, or
        # p2p_communication), it serves to document the origin of this
        # 'view' tensor.
        output = make_viewless_tensor(
            inp=hidden_states, requires_grad=hidden_states.requires_grad, keep_graph=True
        )
        # print("### TransformerLayer_v2 make_viewless_tensor output: {}\n shape: {}\n".format(output,output.shape))

        return output, context

    def sharded_state_dict(
        self, prefix: str = '', sharded_offsets: tuple = (), metadata: Optional[dict] = None
    ) -> ShardedStateDict:
        sharded_state_dict = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        prefixed_map = {
            f'{prefix}{k}': f'{prefix}{v}'
            for k, v in self.submodules_config.sharded_state_dict_keys_map.items()
        }
        if prefixed_map:
            apply_prefix_mapping(sharded_state_dict, prefixed_map)
        return sharded_state_dict
    

@dataclass
class TransformerCGCLayerSubmodules_v3:
    input_layernorm: Union[ModuleSpec, type] = IdentityOp
    self_attention: Union[ModuleSpec, type] = IdentityOp
    self_attn_bda: Union[ModuleSpec, type] = IdentityFuncOp

    pre_cross_attn_layernorm: Union[ModuleSpec, type] = IdentityOp
    cross_attention: Union[ModuleSpec, type] = IdentityOp
    cross_attn_bda: Union[ModuleSpec, type] = IdentityFuncOp

    # pre_mlp_layernorm: Union[ModuleSpec, type] = IdentityOp
    # mlp: Union[ModuleSpec, type] = IdentityOp
    # mlp_bda: Union[ModuleSpec, type] = IdentityFuncOp
    pre_moe_layernorm: Union[ModuleSpec, type] = IdentityOp
    moe: Union[ModuleSpec, type] = IdentityOp
    moe_bda: Union[ModuleSpec, type] = IdentityFuncOp

    # Mapping for sharded tensor keys to be applied in `sharded_state_dict` method
    sharded_state_dict_keys_map: Dict[str, str] = field(default_factory=dict)
    

class TransformerCGCLayer_v3(MegatronModule, BaseTransformerLayer):
    """A single transformer layer.

    Transformer layer takes input with size [s, b, h] and returns an
    output of the same size.
    """

    def __init__(
        self,
        config: TransformerConfig,
        submodules: TransformerCGCLayerSubmodules_v3,
        layer_number: int = 1,
        hidden_dropout: float = None,
    ):
        super().__init__(config=config)
        self.submodules_config = submodules

        self.layer_number = layer_number + self._get_layer_offset()
        self.hidden_dropout = config.hidden_dropout if hidden_dropout is None else hidden_dropout

        # [Module 0: Input Conv] Optional Conv on the input data
        if self.config.input_conv_freq and self.layer_number % self.config.input_conv_freq == 0:
            with tensor_parallel.get_cuda_rng_tracker().fork():
                self.conv1d = torch.nn.Conv1d(
                    # in_channels=conv_dim,
                    # out_channels=conv_dim,
                    # bias=conv_bias,
                    # kernel_size=d_conv,
                    # groups=conv_dim,
                    # padding=d_conv - 1,
                    in_channels=self.config.hidden_size,
                    out_channels=self.config.hidden_size,
                    #   * self.config.n_heads,

                    bias=self.config.use_conv_bias,
                    kernel_size=self.config.conv_attention_kernel_size,
                    # groups=self.config.d_model,
                    groups = self.config.num_attention_heads,
                    padding=self.config.conv_attention_kernel_size - 1,
                    device=torch.cuda.current_device(),
                    dtype=config.params_dtype,
                )
                setattr(self.conv1d.weight, 'tensor_model_parallel', True)
                # if self.config.use_conv_bias:
                #     setattr(self.conv1d.bias, 'tensor_model_parallel', True)

                if self.config.input_conv_init is not None:
                    torch.nn.init.uniform_(self.conv1d.weight, -self.config.input_conv_init, self.config.input_conv_init)

        else:
            self.conv1d = None

        # [Module 1: Input Layernorm] Optional Layernorm on the input data
        # TODO: add pytorch only layernorm
        self.input_layernorm = build_module(
            submodules.input_layernorm,
            config=self.config,
            hidden_size=self.config.hidden_size,
            eps=self.config.layernorm_epsilon,
        )

        # [Module 2: SelfAttention]
        self.self_attention = build_module(
            submodules.self_attention, config=self.config, layer_number=layer_number
        )

        # [Module 3: BiasDropoutFusion]
        self.self_attn_bda = build_module(submodules.self_attn_bda)

        # [Module 4: Post SelfAttention] Optional Layernorm after self-attn
        self.pre_cross_attn_layernorm = build_module(
            submodules.pre_cross_attn_layernorm,
            config=self.config,
            hidden_size=self.config.hidden_size,
            eps=self.config.layernorm_epsilon,
        )

        # [Module 5: CrossAttention]
        self.cross_attention = build_module(
            submodules.cross_attention, config=self.config, layer_number=layer_number
        )

        # [Module 6: BiasDropoutFusion]
        self.cross_attn_bda = build_module(submodules.cross_attn_bda, config=self.config)

        # [Module 7: Pre MLP] Optional Layernorm before MLP
        self.pre_moe_layernorm = build_module(
            submodules.pre_moe_layernorm,
            config=self.config,
            hidden_size=self.config.hidden_size,
            eps=self.config.layernorm_epsilon,
        )

        # [Module 8: MOE block]
        # TODO how to set the gpt_layer_spec.py when we have moe_frequency > 1,
        #      where MLP and MoE layer both appear alternately?
        self.moe = build_module(submodules.moe, config=self.config)
        if hasattr(self.moe, 'set_layer_number'):
            self.moe.set_layer_number(self.layer_number)

         # [Module 9: BiasDropoutFusion]
        self.moe_bda = build_module(submodules.moe_bda)

        # # [Module 10: Pre MLP] Optional Layernorm before MLP
        # self.pre_mlp_layernorm = build_module(
        #     submodules.pre_mlp_layernorm,
        #     config=self.config,
        #     hidden_size=self.config.hidden_size, 
        #     # if self.config.moe_output_connection_type == "stack" else self.config.hidden_size * (self.config.moe_router_topk + self.config.shared_experts_num),
        #     eps=self.config.layernorm_epsilon,
        # )

        # # [Module 11: MLP block]
        # # TODO how to set the gpt_layer_spec.py when we have moe_frequency > 1,
        # #      where MLP and MoE layer both appear alternately?
        # self.mlp = build_module(submodules.mlp, config=self.config)
        # if hasattr(self.mlp, 'set_layer_number'):
        #     self.mlp.set_layer_number(self.layer_number)

        # # [Module 12: BiasDropoutFusion]
        # self.mlp_bda = build_module(submodules.mlp_bda)

        # @jcasper how should we handle nvfuser?
        # Set bias+dropout+add fusion grad_enable execution handler.
        # TORCH_MAJOR = int(torch.__version__.split('.')[0])
        # TORCH_MINOR = int(torch.__version__.split('.')[1])
        # use_nvfuser = TORCH_MAJOR > 1 or (TORCH_MAJOR == 1 and TORCH_MINOR >= 10)
        # self.bias_dropout_add_exec_handler = nullcontext if use_nvfuser else torch.enable_grad
        self.bias_dropout_add_exec_handler = torch.enable_grad

    def _get_layer_offset(self):

        pipeline_rank = parallel_state.get_pipeline_model_parallel_rank()

        num_layers_per_pipeline_rank = (
            self.config.num_layers // parallel_state.get_pipeline_model_parallel_world_size()
        )

        if parallel_state.get_virtual_pipeline_model_parallel_world_size() is not None:
            vp_rank = parallel_state.get_virtual_pipeline_model_parallel_rank()
            vp_size = parallel_state.get_virtual_pipeline_model_parallel_world_size()

            total_num_layers = self.config.num_layers
            num_layers_per_virtual_rank = num_layers_per_pipeline_rank // vp_size
            total_virtual_chunks = total_num_layers // vp_size
            offset = vp_rank * total_virtual_chunks + (pipeline_rank * num_layers_per_virtual_rank)

        else:
            # Each stage gets a contiguous set of layers.
            if parallel_state.get_pipeline_model_parallel_world_size() > 1:
                offset = pipeline_rank * num_layers_per_pipeline_rank
            else:
                offset = 0

        return offset

    def forward(
        self,
        hidden_states,
        attention_mask,
        context=None,
        context_mask=None,
        rotary_pos_emb=None,
        inference_params=None,
        packed_seq_params=None,
    ):
        # hidden_states: [s, b, h] -> [b, h, s] -> conv -> [s, b, h]
            # else:
            #     hidden_states = causal_conv1d_fn(
            #         x=hidden_states,
            #         weight=rearrange(self.conv1d.weight, "d 1 w -> d w"),
            #         bias=self.conv1d.bias,
            #         activation=None,
            #     )
        # Residual connection.
        residual = hidden_states

        if self.conv1d:
            # if causal_conv1d_fn is None:
            hidden_states = self.conv1d(hidden_states.permute(1, 2, 0))[:, :, :-(self.config.conv_attention_kernel_size - 1)].permute(2, 0, 1).contiguous()
        

        # Optional Input Layer norm
        input_layernorm_output = self.input_layernorm(hidden_states)

        # Self attention.
        attention_output_with_bias = self.self_attention(
            input_layernorm_output,
            attention_mask=attention_mask,
            inference_params=inference_params,
            rotary_pos_emb=rotary_pos_emb,
            packed_seq_params=packed_seq_params,
        )

        # TODO: could we move `bias_dropout_add_exec_handler` itself
        # inside the module provided in the `bias_dropout_add_spec` module?
        with self.bias_dropout_add_exec_handler():
            hidden_states = self.self_attn_bda(self.training, self.config.bias_dropout_fusion)(
                attention_output_with_bias, residual, self.hidden_dropout
            )

        # Residual connection.
        residual = hidden_states

        # Optional Layer norm after self-attention
        pre_cross_attn_layernorm_output = self.pre_cross_attn_layernorm(hidden_states)

        # Cross attention.
        attention_output_with_bias = self.cross_attention(
            pre_cross_attn_layernorm_output,
            attention_mask=context_mask,
            key_value_states=context,
            inference_params=inference_params,
        )

        if isinstance(attention_output_with_bias, dict) and "context" in attention_output_with_bias:
            context = attention_output_with_bias["context"]

        # TODO: could we move `bias_dropout_add_exec_handler` itself
        # inside the module provided in the `bias_dropout_add_spec` module?
        with self.bias_dropout_add_exec_handler():
            hidden_states = self.cross_attn_bda(self.training, self.config.bias_dropout_fusion)(
                attention_output_with_bias, residual, self.hidden_dropout
            )

        # Residual connection.
        # cat
        # residual_moe = hidden_states.view(hidden_states.size(0), hidden_states.size(1), 1, hidden_states.size(2)).expand(-1,-1,self.config.moe_router_topk,-1).contiguous().view(hidden_states.size(0), hidden_states.size(1), self.config.moe_router_topk * hidden_states.size(2))
        #stack
        residual = hidden_states
        # Residual connection.
        # residual = hidden_states
        
        # Optional Layer norm post the cross-attention.
        pre_moe_layernorm_output = self.pre_moe_layernorm(hidden_states)
    
        # MOE.
        moe_output_with_bias = self.moe(pre_moe_layernorm_output)
        # print("### TransformerLayer_v2 moe_output_wo_bias shape: {}\n moe_output_wo_bias: {}\n".format(moe_output_wo_bias.shape, moe_output_wo_bias))

        # TODO: could we move `bias_dropout_add_exec_handler` itself
        # inside the module provided in the `bias_dropout_add_spec` module?
        with self.bias_dropout_add_exec_handler():
            hidden_states = self.moe_bda(self.training, self.config.bias_dropout_fusion)(
                moe_output_with_bias, residual, self.hidden_dropout
                # moe_output_with_bias, residual_moe, self.hidden_dropout
            )

        
        # # Residual connection.
        # residual = hidden_states
        # # # Optional Layer norm post the cross-attention.
        # # # pre_mlp_layernorm_output = self.pre_mlp_layernorm(moe_output_with_bias[0])
        # pre_mlp_layernorm_output = self.pre_mlp_layernorm(hidden_states)

        # # # MLP.
        # mlp_output_with_bias = self.mlp(pre_mlp_layernorm_output)

        # # # MLP.
        # # mlp_output_with_bias = self.mlp(pre_mlp_layernorm_output)

        # # TODO: could we move `bias_dropout_add_exec_handler` itself
        # # inside the module provided in the `bias_dropout_add_spec` module?
        # with self.bias_dropout_add_exec_handler():
        #     hidden_states = self.mlp_bda(self.training, self.config.bias_dropout_fusion)(
        #         mlp_output_with_bias, residual, self.hidden_dropout
        #     )
        # Jit compiled function creates 'view' tensor. This tensor
        # potentially gets saved in the MPU checkpoint function context,
        # which rejects view tensors. While making a viewless tensor here
        # won't result in memory savings (like the data loader, or
        # p2p_communication), it serves to document the origin of this
        # 'view' tensor.
        output = make_viewless_tensor(
            inp=hidden_states, requires_grad=hidden_states.requires_grad, keep_graph=True
        )
        # print("### TransformerLayer_v2 make_viewless_tensor output: {}\n shape: {}\n".format(output,output.shape))

        return output, context

    def sharded_state_dict(
        self, prefix: str = '', sharded_offsets: tuple = (), metadata: Optional[dict] = None
    ) -> ShardedStateDict:
        sharded_state_dict = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        prefixed_map = {
            f'{prefix}{k}': f'{prefix}{v}'
            for k, v in self.submodules_config.sharded_state_dict_keys_map.items()
        }
        if prefixed_map:
            apply_prefix_mapping(sharded_state_dict, prefixed_map)
        return sharded_state_dict
