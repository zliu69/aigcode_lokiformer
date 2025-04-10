# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
# Copyright (c) 2024, Tri Dao, Albert Gu.

# Some of this code was adopted from https://github.com/state-spaces/mamba/
# This source code is licensed under the Apache license found in the
# LICENSE file in the root directory of this source tree.

import math
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from typing import Union

import torch
from torch import Tensor, nn
from megatron.training import print_rank_0

from megatron.core import InferenceParams, parallel_state, tensor_parallel
from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.dist_checkpointing.utils import replace_prefix_for_sharding
# from megatron.core.extensions.transformer_engine import TENorm
from megatron.core.ssm.mamba_hybrid_layer_allocation import Symbols as LayerSymbols
from megatron.core.ssm.mamba_hybrid_layer_allocation import allocate_layers, allocate_layers_moe
from megatron.core.tensor_parallel import get_cuda_rng_tracker
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.utils import sharded_state_dict_default
from megatron.core.utils import make_viewless_tensor
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.fusions.fused_layer_norm import FusedLayerNorm
from megatron.training.global_vars import get_args

try:
    from megatron.core.extensions.transformer_engine import (
        TEDelayedScaling,
        TENorm,
        get_cpu_offload_context,
        te_checkpoint,
    )

    HAVE_TE = True
    LayerNormImpl = TENorm
except ImportError:
    HAVE_TE = False
    get_cpu_offload_context = None

    try:
        import apex  # pylint: disable=unused-import

        LayerNormImpl = FusedLayerNorm

    except ImportError:
        from megatron.core.transformer.torch_norm import WrappedTorchNorm

        LayerNormImpl = WrappedTorchNorm



# https://github.com/huggingface/transformers/blob/c28d04e9e252a1a099944e325685f14d242ecdcd/src/transformers/models/gpt2/modeling_gpt2.py#L454
def _init_weights(
    module,
    n_layer,
    initializer_range=0.02,  # Now only used for embedding layer.
    rescale_prenorm_residual=True,
    n_residuals_per_layer=1,  # Change to 2 if we have MLP
):
    with get_cuda_rng_tracker().fork():
        if isinstance(module, nn.Linear):
            if not getattr(module.weight, "_no_reinit", False):
                nn.init.normal_(module.weight, std=initializer_range)
            if module.bias is not None:
                if not getattr(module.bias, "_no_reinit", False):
                    nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=initializer_range)

        for name, p in module.named_parameters():
            if name in ["in_proj.weight", "x_proj.weight", "conv1d.weight", "out_proj.weight"]:
                nn.init.kaiming_uniform_(p, a=math.sqrt(5))

        if rescale_prenorm_residual:
            # Reinitialize selected weights subject to the OpenAI GPT-2 Paper Scheme:
            #   > A modified initialization which accounts for the accumulation on the
            #   > residual path with model depth. Scale
            #   > the weights of residual layers at initialization by a factor of
            #   > 1/√N where N is the # of residual layers.
            #   >   -- GPT-2 :: https://openai.com/blog/better-language-models/
            #
            # Reference (Megatron-LM):
            # https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/model/gpt_model.py
            for name, p in module.named_parameters():
                if name in ["out_proj.weight", "fc2.weight"]:
                    # Special Scaled Initialization
                    nn.init.normal_(
                        p,
                        mean=0.0,
                        std=initializer_range / math.sqrt(n_residuals_per_layer * n_layer),
                    )


@dataclass
class MambaStackSubmodules:
    """
    A class for the module specs for the MambaStack.
    """

    mamba_layer: Union[ModuleSpec, type] = IdentityOp
    attention_layer: Union[ModuleSpec, type] = IdentityOp
    mlp_layer: Union[ModuleSpec, type] = IdentityOp


class MambaStack(MegatronModule):
    """
    Constructor for the MambaStack class.

    Args:
        config (TransformerConfig): the transformer configuration
        submodules (MambaStackSubmodules): the submodules for the stack
        mamba_ssm_ngroups (int, optional): the number of groups for the
            MAMBA SSM. Defaults to 8.
        residual_in_fp32 (bool, optional): whether to do residual connections
            in fp32. Defaults to False.
        pre_process (bool, optional): whether to include an embedding layer.
            Defaults to True.
        hybrid_attention_ratio (float, optional): the target ratio of attention layers to
            total layers. Defaults to 0.0.
        hybrid_mlp_ratio (float, optional): the target ratio of mlp layers to total
            layers. Defaults to 0.0.
        hybrid_override_pattern (str, optional): the hybrid layer pattern to override
             with. Defaults to None.
        post_layer_norm (bool, optional): whether to include a final layer norm.
            Defaults to True.
        post_process (bool, optional): whether to include an output layer.
            Defaults to True.
        device (optional): the device to use. Defaults to None.
        dtype (optional): the data type to use. Defaults to None.
    """

    def __init__(
        self,
        config: TransformerConfig,
        submodules: MambaStackSubmodules,
        mamba_ssm_ngroups: int = 8,
        residual_in_fp32=False,
        pre_process: bool = True,
        hybrid_attention_ratio: float = 0.0,
        hybrid_mlp_ratio: float = 0.0,
        hybrid_override_pattern: str = None,
        post_layer_norm: bool = True,
        post_process: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__(config=config)
        self.residual_in_fp32 = residual_in_fp32
        self.pre_process = pre_process
        self.post_layer_norm = post_layer_norm
        self.post_process = post_process

        # Required for pipeline parallel schedules
        self.input_tensor = None

        self.hybrid_attention_ratio = hybrid_attention_ratio
        self.hybrid_mlp_ratio = hybrid_mlp_ratio
        self.hybrid_override_pattern = hybrid_override_pattern

        layer_type_list = allocate_layers(
            self.config.num_layers,
            self.hybrid_attention_ratio,
            self.hybrid_mlp_ratio,
            self.hybrid_override_pattern,
        )

        pp_layer_offset = 0
        if parallel_state.get_pipeline_model_parallel_world_size() > 1:
            pp_layer_offset, layer_type_list = self._select_layers_for_pipeline_parallel(
                layer_type_list
            )

        self.layers = nn.ModuleList()
        for i, layer_type in enumerate(layer_type_list):
            if layer_type == LayerSymbols.MAMBA:
                layer = build_module(
                    submodules.mamba_layer,
                    config=self.config,
                    mamba_ssm_ngroups=mamba_ssm_ngroups,
                    residual_in_fp32=residual_in_fp32,
                    layer_number=i + 1 + pp_layer_offset,
                )
            elif layer_type == LayerSymbols.ATTENTION:
                # Transformer layers apply their own pp_layer_offset
                layer = build_module(
                    submodules.attention_layer, config=self.config, layer_number=i + 1
                )
            elif layer_type == LayerSymbols.MLP:
                # Transformer layers apply their own pp_layer_offset
                layer = build_module(submodules.mlp_layer, config=self.config, layer_number=i + 1)
            else:
                assert False, "unexpected layer_type"
            self.layers.append(layer)

        # Required for activation recomputation
        self.num_layers_per_pipeline_rank = len(self.layers)

        if self.post_process and self.post_layer_norm:
            # Final layer norm before output.
            self.final_norm = TENorm(
                config=self.config,
                hidden_size=self.config.hidden_size,
                eps=self.config.layernorm_epsilon,
            )

        self.apply(partial(_init_weights, n_layer=self.config.num_layers))

    def _select_layers_for_pipeline_parallel(self, layer_type_list):
        pipeline_rank = parallel_state.get_pipeline_model_parallel_rank()
        num_layers_per_pipeline_rank = (
            self.config.num_layers // parallel_state.get_pipeline_model_parallel_world_size()
        )

        assert parallel_state.get_virtual_pipeline_model_parallel_world_size() is None, (
            "The Mamba hybrid model does not currently support "
            "virtual/interleaved pipeline parallelism"
        )

        offset = pipeline_rank * num_layers_per_pipeline_rank
        selected_list = layer_type_list[offset : offset + num_layers_per_pipeline_rank]

        return offset, selected_list

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None):
        """
        Allocate inference cache for each layer.

        Args:
            batch_size (int): The batch size to use for inference.
            max_seqlen (int): The maximum sequence length to use
                for inference.
            dtype (optional): The data type to use for allocation.
                Defaults to the data type of the model.
        """
        return {
            i: layer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype)
            for i, layer in enumerate(self.layers)
        }

    def set_input_tensor(self, input_tensor: Tensor):
        """Set input tensor to be used instead of forward()'s input.

        When doing pipeline parallelism the input from the previous
        stage comes from communication, not from the input, so the
        model's forward_step_func won't have it. This function is thus
        used by internal code to bypass the input provided by the
        forward_step_func"""
        self.input_tensor = input_tensor

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor,
        inference_params=None,
        rotary_pos_emb: Tensor = None,
    ):
        """
        Forward function of the MambaStack class.

        It either returns the Loss values if labels are given or the
            final hidden units

        Args:
            hidden_states (Tensor): the input tensor.
            attention_mask (Tensor): the attention mask.
            inference_params (InferenceParams): the inference parameters.
            rotary_pos_emb (Tensor, optional): the rotary positional embeddings.
                Defaults to None.
        Returns:
            Tensor: the output tensor.
        """
        if not self.pre_process:
            # See set_input_tensor()
            hidden_states = self.input_tensor

        if inference_params:
            # NOTE(bnorick): match InferenceParams attributes for
            # mamba_ssm.utils.generation.InferenceParams,
            # this hack supports eval
            inference_params.max_seqlen = inference_params.max_sequence_length
            inference_params.seqlen_offset = inference_params.sequence_len_offset

        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                attention_mask,
                inference_params=inference_params,
                rotary_pos_emb=rotary_pos_emb,
            )

            # The attention layer (currently a simplified transformer layer)
            # outputs a tuple of (hidden_states, context). Context is intended
            # for cross-attention, and is not needed in our model.
            if isinstance(hidden_states, tuple):
                hidden_states = hidden_states[0]

        # Final layer norm.
        if self.post_process and self.post_layer_norm:
            hidden_states = self.final_norm(hidden_states)

        # Ensure that the tensor passed between pipeline parallel stages is
        # viewless. See related notes in TransformerBlock and TransformerLayer
        output = make_viewless_tensor(
            inp=hidden_states, requires_grad=hidden_states.requires_grad, keep_graph=True
        )

        return hidden_states

@dataclass
class MambaMoEStackSubmodules:
    mamba_layer: Union[ModuleSpec, type] = IdentityOp
    attention_layer: Union[ModuleSpec, type] = IdentityOp
    mlp_layer: Union[ModuleSpec, type] = IdentityOp
    moe_layer: Union[ModuleSpec, type] = IdentityOp


class MambaMoEStack(MegatronModule):
    def __init__(
        self,
        config: TransformerConfig,
        submodules: MambaMoEStackSubmodules,
        mamba_ssm_ngroups: int = 8,
        residual_in_fp32=False,
        pre_process: bool = True,
        hybrid_attention_ratio: float = 0.0,
        hybrid_mlp_ratio: float = 0.0,
        hybrid_override_pattern: str = None,
        post_layer_norm: bool = True,
        post_process: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__(config=config)
        self.residual_in_fp32 = residual_in_fp32
        self.pre_process = pre_process
        self.post_layer_norm = post_layer_norm
        self.post_process = post_process

        # Required for pipeline parallel schedules
        self.input_tensor = None

        self.hybrid_attention_ratio = hybrid_attention_ratio
        self.hybrid_mlp_ratio = hybrid_mlp_ratio
        self.hybrid_override_pattern = hybrid_override_pattern

        layer_type_list = allocate_layers_moe(
            self.config.num_layers,
            self.hybrid_attention_ratio,
            self.hybrid_mlp_ratio,
            self.hybrid_override_pattern,
        )
        # ['M', '-', 'M', '-', 'M', '-', '-', 'M', '-', '*', 'M', '-', 'M', '-', 'M', '-', 'M', '-', '-', '*', 'M', '-', 'M', '-', 'M', '-', 'M', '-', '*', 'M', '-', '-', 'M', '-', 'M', '-', 'M', '-', '*', 'M', '-', 'M', '-', '-', 'M', '-', 'M', '-']
        print_rank_0(f"########## layer_type_list: {layer_type_list}")
        print_rank_0(f"########## self.config: {self.config}")
        # manually set moe setting
        # self.config.num_moe_experts = 16
        # self.config.moe_router_topk = 2
        # self.config.moe_router_load_balancing_type = "aux_loss"
        # self.config.moe_grouped_gemm = True
        # self.config.moe_aux_loss_coeff = 1e-2
        # self.config.moe_token_dispatcher_type = 'alltoall'
        # self.config.moe_per_layer_logging = True

        
        pp_layer_offset = 0
        if parallel_state.get_pipeline_model_parallel_world_size() > 1:
            pp_layer_offset, layer_type_list = self._select_layers_for_pipeline_parallel(
                layer_type_list
            )

        self.layers = nn.ModuleList()
        for i, layer_type in enumerate(layer_type_list):
            if layer_type == LayerSymbols.MAMBA:
                layer = build_module(
                    submodules.mamba_layer,
                    config=self.config,
                    mamba_ssm_ngroups=mamba_ssm_ngroups,
                    residual_in_fp32=residual_in_fp32,
                    layer_number=i + 1 + pp_layer_offset,
                )
            elif layer_type == LayerSymbols.ATTENTION:
                # Transformer layers apply their own pp_layer_offset
                layer = build_module(
                    submodules.attention_layer, config=self.config, layer_number=i + 1
                )
            elif layer_type == LayerSymbols.MLP:
                print("submodules.mlp_layer", submodules.mlp_layer)
                # Transformer layers apply their own pp_layer_offset
                layer = build_module(submodules.mlp_layer, config=self.config, layer_number=i + 1)
            elif layer_type == LayerSymbols.MOE:
                # Transformer layers apply their own pp_layer_offset
                print("submodules.moe_layer", submodules.moe_layer)
                layer = build_module(submodules.moe_layer, config=self.config, layer_number=i + 1)
            else:
                assert True, "unexpected layer_type"
            self.layers.append(layer)

        # Required for activation recomputation
        self.num_layers_per_pipeline_rank = len(self.layers)

        if self.post_process and self.post_layer_norm:
            # Final layer norm before output.
            self.final_norm = TENorm(
                config=self.config,
                hidden_size=self.config.hidden_size,
                eps=self.config.layernorm_epsilon,
            )

        self.apply(partial(_init_weights, n_layer=self.config.num_layers))

    def _select_layers_for_pipeline_parallel(self, layer_type_list):
        pipeline_rank = parallel_state.get_pipeline_model_parallel_rank()
        num_layers_per_pipeline_rank = (
            self.config.num_layers // parallel_state.get_pipeline_model_parallel_world_size()
        )

        assert parallel_state.get_virtual_pipeline_model_parallel_world_size() is None, (
            "The Mamba hybrid model does not currently support "
            "virtual/interleaved pipeline parallelism"
        )

        offset = pipeline_rank * num_layers_per_pipeline_rank
        selected_list = layer_type_list[offset : offset + num_layers_per_pipeline_rank]

        return offset, selected_list

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None):
        return {
            i: layer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype)
            for i, layer in enumerate(self.layers)
        }

    def set_input_tensor(self, input_tensor: Tensor):
        """Set input tensor to be used instead of forward()'s input.

        When doing pipeline parallelism the input from the previous
        stage comes from communication, not from the input, so the
        model's forward_step_func won't have it. This function is thus
        used by internal code to bypass the input provided by the
        forward_step_func"""
        self.input_tensor = input_tensor

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor,
        inference_params=None,
        rotary_pos_emb: Tensor = None,
    ):
        if not self.pre_process:
            # See set_input_tensor()
            hidden_states = self.input_tensor

        if inference_params:
            # NOTE(bnorick): match InferenceParams attributes for mamba_ssm.utils.generation.InferenceParams,
            # this hack supports eval
            inference_params.max_seqlen = inference_params.max_sequence_length
            inference_params.seqlen_offset = inference_params.sequence_len_offset

        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                attention_mask,
                inference_params=inference_params,
                rotary_pos_emb=rotary_pos_emb,
            )

            # The attention layer (currently a simplified transformer layer)
            # outputs a tuple of (hidden_states, context). Context is intended
            # for cross-attention, and is not needed in our model.
            if isinstance(hidden_states, tuple):
                hidden_states = hidden_states[0]

        # Final layer norm.
        if self.post_process and self.post_layer_norm:
            hidden_states = self.final_norm(hidden_states)

        # Ensure that the tensor passed between pipeline parallel stages is
        # viewless. See related notes in TransformerBlock and TransformerLayer
        output = make_viewless_tensor(
            inp=hidden_states, requires_grad=hidden_states.requires_grad, keep_graph=True
        )

        return hidden_states
    def sharded_state_dict(
        self, prefix: str = '', sharded_offsets: tuple = (), metadata: dict = None
    ) -> ShardedStateDict:
        """
        Returns a sharded state dictionary for the current object.

        This function constructs a sharded state dictionary by iterating over the layers
        in the current object, computing the sharded state dictionary for each layer,
        and combining the results into a single dictionary.

        Parameters:
            prefix (str): The prefix to use for the state dictionary keys.
            sharded_offsets (tuple): The sharded offsets to use for the state dictionary.
            metadata (dict): Additional metadata to use when computing the sharded state dictionary.

        Returns:
            dict: The sharded state dictionary for the current object.
        """

        sharded_state_dict = {}
        layer_prefix = f'{prefix}layers.'

        for local_layer_idx, layer in enumerate(self.layers):

            global_layer_offset = layer.layer_number - 1  # self.layer_number starts at 1
            state_dict_prefix = (
                f'{layer_prefix}{local_layer_idx}.'  # module list index in MambaBlock
            )

            sharded_prefix = f'{layer_prefix}{global_layer_offset}.'
            sharded_pp_offset = []

            layer_sharded_state_dict = layer.sharded_state_dict(
                state_dict_prefix, sharded_pp_offset, metadata
            )

            replace_prefix_for_sharding(layer_sharded_state_dict, state_dict_prefix, sharded_prefix)

            sharded_state_dict.update(layer_sharded_state_dict)

        # Add modules other than self.layers
        for name, module in self.named_children():
            if not module is self.layers:
                sharded_state_dict.update(
                    sharded_state_dict_default(
                        module, f'{prefix}{name}.', sharded_offsets, metadata
                    )
                )

        return sharded_state_dict
    

@dataclass
class MambaMoEStackSubmodulesV2:
    mamba_layer: Union[ModuleSpec, type] = IdentityOp
    attention_layer: Union[ModuleSpec, type] = IdentityOp
    attention_moe_layer: Union[ModuleSpec, type] = IdentityOp
    mlp_layer: Union[ModuleSpec, type] = IdentityOp
    moe_layer: Union[ModuleSpec, type] = IdentityOp


class MambaMoEStackV2(MegatronModule):
    def __init__(
        self,
        config: TransformerConfig,
        submodules: MambaMoEStackSubmodulesV2,
        mamba_ssm_ngroups: int = 8,
        residual_in_fp32=False,
        pre_process: bool = True,
        hybrid_attention_ratio: float = 0.0,
        hybrid_mlp_ratio: float = 0.0,
        hybrid_override_pattern: str = None,
        post_layer_norm: bool = True,
        post_process: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__(config=config)
        self.residual_in_fp32 = residual_in_fp32
        self.pre_process = pre_process
        self.post_layer_norm = post_layer_norm
        self.post_process = post_process

        # Required for pipeline parallel schedules
        self.input_tensor = None

        self.hybrid_attention_ratio = hybrid_attention_ratio
        self.hybrid_mlp_ratio = hybrid_mlp_ratio
        self.hybrid_override_pattern = hybrid_override_pattern

        layer_type_list = allocate_layers_moe(
            self.config.num_layers,
            self.hybrid_attention_ratio,
            self.hybrid_mlp_ratio,
            self.hybrid_override_pattern,
            self.config.hybrid_mlp_moe,
        )
        # ['M', '-', 'M', '-', 'M', '-', '-', 'M', '-', '*', 'M', '-', 'M', '-', 'M', '-', 'M', '-', '-', '*', 'M', '-', 'M', '-', 'M', '-', 'M', '-', '*', 'M', '-', '-', 'M', '-', 'M', '-', 'M', '-', '*', 'M', '-', 'M', '-', '-', 'M', '-', 'M', '-']
        print_rank_0(f"########## layer_type_list: {layer_type_list}")
        print_rank_0(f"########## self.config: {self.config}")
        # manually set moe setting
        # self.config.num_moe_experts = 16
        # self.config.moe_router_topk = 2
        # self.config.moe_router_load_balancing_type = "aux_loss"
        # self.config.moe_grouped_gemm = True
        # self.config.moe_aux_loss_coeff = 1e-2
        # self.config.moe_token_dispatcher_type = 'alltoall'
        # self.config.moe_per_layer_logging = True

        
        pp_layer_offset = 0
        if parallel_state.get_pipeline_model_parallel_world_size() > 1:
            pp_layer_offset, layer_type_list = self._select_layers_for_pipeline_parallel(
                layer_type_list
            )

        self.layers = nn.ModuleList()
        skip_next = False
        self.layer_type_list = []
        for i, layer_type in enumerate(layer_type_list):
            if skip_next:
                skip_next = False
                continue
            if layer_type == LayerSymbols.MAMBA:
                layer = build_module(
                    submodules.mamba_layer,
                    config=self.config,
                    mamba_ssm_ngroups=mamba_ssm_ngroups,
                    residual_in_fp32=residual_in_fp32,
                    layer_number=i + 1 + pp_layer_offset,
                )
            elif layer_type == LayerSymbols.ATTENTION:
                # Transformer layers apply their own pp_layer_offset
                if (i + 1) % self.config.input_conv_freq == 1 and (i + 1) % self.config.knowledge_block_freq == 1:
                    layer = build_module(
                        submodules.attention_moe_layer, config=self.config, layer_number=i + 1
                    )
                    skip_next = True
                else:
                    layer = build_module(
                        submodules.attention_layer, config=self.config, layer_number=i + 1
                    )
            elif layer_type == LayerSymbols.MLP:
                print("submodules.mlp_layer", submodules.mlp_layer)
                # Transformer layers apply their own pp_layer_offset
                layer = build_module(submodules.mlp_layer, config=self.config, layer_number=i + 1)
            elif layer_type == LayerSymbols.MOE:
                # Transformer layers apply their own pp_layer_offset
                print("submodules.moe_layer", submodules.moe_layer)
                layer = build_module(submodules.moe_layer, config=self.config, layer_number=i + 1)
            else:
                assert True, "unexpected layer_type"
            self.layers.append(layer)
            self.layer_type_list.append(layer_type)

        # Required for activation recomputation
        self.num_layers_per_pipeline_rank = len(self.layers)

        if self.post_process and self.post_layer_norm:
            # Final layer norm before output.
            self.final_norm = TENorm(
                config=self.config,
                hidden_size=self.config.hidden_size,
                eps=self.config.layernorm_epsilon,
            )

        self.apply(partial(_init_weights, n_layer=self.config.num_layers))

    def _select_layers_for_pipeline_parallel(self, layer_type_list):
        pipeline_rank = parallel_state.get_pipeline_model_parallel_rank()
        num_layers_per_pipeline_rank = (
            self.config.num_layers // parallel_state.get_pipeline_model_parallel_world_size()
        )

        assert parallel_state.get_virtual_pipeline_model_parallel_world_size() is None, (
            "The Mamba hybrid model does not currently support "
            "virtual/interleaved pipeline parallelism"
        )

        offset = pipeline_rank * num_layers_per_pipeline_rank
        selected_list = layer_type_list[offset : offset + num_layers_per_pipeline_rank]

        return offset, selected_list

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None):
        return {
            i: layer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype)
            for i, layer in enumerate(self.layers)
        }

    def set_input_tensor(self, input_tensor: Tensor):
        """Set input tensor to be used instead of forward()'s input.

        When doing pipeline parallelism the input from the previous
        stage comes from communication, not from the input, so the
        model's forward_step_func won't have it. This function is thus
        used by internal code to bypass the input provided by the
        forward_step_func"""
        self.input_tensor = input_tensor

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor,
        inference_params=None,
        rotary_pos_emb: Tensor = None,
    ):
        if not self.pre_process:
            # See set_input_tensor()
            hidden_states = self.input_tensor

        if inference_params:
            # NOTE(bnorick): match InferenceParams attributes for mamba_ssm.utils.generation.InferenceParams,
            # this hack supports eval
            inference_params.max_seqlen = inference_params.max_sequence_length
            inference_params.seqlen_offset = inference_params.sequence_len_offset

        for layer, symbol, idx in zip(self.layers, self.layer_type_list, range(len(self.layer_type_list))):
            hidden_states = layer(
                hidden_states,
                attention_mask,
                inference_params=inference_params,
                rotary_pos_emb=rotary_pos_emb,
            )

            # The attention layer (currently a simplified transformer layer)
            # outputs a tuple of (hidden_states, context). Context is intended
            # for cross-attention, and is not needed in our model.
            if isinstance(hidden_states, tuple):
                hidden_states = hidden_states[0]

        # Final layer norm.
        if self.post_process and self.post_layer_norm:
            hidden_states = self.final_norm(hidden_states)

        # Ensure that the tensor passed between pipeline parallel stages is
        # viewless. See related notes in TransformerBlock and TransformerLayer
        output = make_viewless_tensor(
            inp=hidden_states, requires_grad=hidden_states.requires_grad, keep_graph=True
        )

        return hidden_states
    def sharded_state_dict(
        self, prefix: str = '', sharded_offsets: tuple = (), metadata: dict = None
    ) -> ShardedStateDict:
        """
        Returns a sharded state dictionary for the current object.

        This function constructs a sharded state dictionary by iterating over the layers
        in the current object, computing the sharded state dictionary for each layer,
        and combining the results into a single dictionary.

        Parameters:
            prefix (str): The prefix to use for the state dictionary keys.
            sharded_offsets (tuple): The sharded offsets to use for the state dictionary.
            metadata (dict): Additional metadata to use when computing the sharded state dictionary.

        Returns:
            dict: The sharded state dictionary for the current object.
        """

        sharded_state_dict = {}
        layer_prefix = f'{prefix}layers.'

        for local_layer_idx, layer in enumerate(self.layers):

            global_layer_offset = layer.layer_number - 1  # self.layer_number starts at 1
            state_dict_prefix = (
                f'{layer_prefix}{local_layer_idx}.'  # module list index in MambaBlock
            )

            sharded_prefix = f'{layer_prefix}{global_layer_offset}.'
            sharded_pp_offset = []

            layer_sharded_state_dict = layer.sharded_state_dict(
                state_dict_prefix, sharded_pp_offset, metadata
            )

            replace_prefix_for_sharding(layer_sharded_state_dict, state_dict_prefix, sharded_prefix)

            sharded_state_dict.update(layer_sharded_state_dict)

        # Add modules other than self.layers
        for name, module in self.named_children():
            if not module is self.layers:
                sharded_state_dict.update(
                    sharded_state_dict_default(
                        module, f'{prefix}{name}.', sharded_offsets, metadata
                    )
                )

        return sharded_state_dict


@dataclass
class MambaMoEStackSubmodulesV3:
    mamba_moe_layer: Union[ModuleSpec, type] = IdentityOp
    transformer_layer: Union[ModuleSpec, type] = IdentityOp

class MambaMoEStackV3(MegatronModule):
    def __init__(
        self,
        config: TransformerConfig,
        submodules: MambaMoEStackSubmodulesV3,
        mamba_ssm_ngroups: int = 8,
        residual_in_fp32=False,
        pre_process: bool = True,
        hybrid_attention_ratio: float = 0.0,
        hybrid_mlp_ratio: float = 0.0,
        hybrid_override_pattern: str = None,
        post_layer_norm: bool = True,
        post_process: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__(config=config)
        self.residual_in_fp32 = residual_in_fp32
        self.pre_process = pre_process
        self.post_layer_norm = post_layer_norm
        self.post_process = post_process

        # Required for pipeline parallel schedules
        self.input_tensor = None

        self.hybrid_attention_ratio = hybrid_attention_ratio
        self.hybrid_attention_freq = int(1 / self.hybrid_attention_ratio)
        # self.hybrid_mlp_ratio = hybrid_mlp_ratio
        # self.hybrid_override_pattern = hybrid_override_pattern
        layer_type_list = []
        for idx in range(self.config.num_layers):
            layer_id = idx+1
            if layer_id % self.hybrid_attention_freq == 0:
                layer_type_list.append("*#")
            else:
                layer_type_list.append("M#")
        # layer_type_list = allocate_layers_moe(
        #     self.config.num_layers,
        #     self.hybrid_attention_ratio,
        #     self.hybrid_mlp_ratio,
        #     self.hybrid_override_pattern,
        #     self.config.hybrid_mlp_moe,
        # )
        # ['M', '-', 'M', '-', 'M', '-', '-', 'M', '-', '*', 'M', '-', 'M', '-', 'M', '-', 'M', '-', '-', '*', 'M', '-', 'M', '-', 'M', '-', 'M', '-', '*', 'M', '-', '-', 'M', '-', 'M', '-', 'M', '-', '*', 'M', '-', 'M', '-', '-', 'M', '-', 'M', '-']
        print_rank_0(f"########## layer_type_list: {layer_type_list}")
        print_rank_0(f"########## self.config: {self.config}")

        
        pp_layer_offset = 0
        if parallel_state.get_pipeline_model_parallel_world_size() > 1:
            pp_layer_offset, layer_type_list = self._select_layers_for_pipeline_parallel(
                layer_type_list
            )
        print("### pp rank: {}, pp_layer_offset:{}, layer_type_list:{}\n".format(parallel_state.get_pipeline_model_parallel_rank(), pp_layer_offset, layer_type_list))
        self.layers = nn.ModuleList()
        self.layer_type_list = []
        for i, layer_type in enumerate(layer_type_list):

            if layer_type == LayerSymbols.MAMBA_MOE:
                layer = build_module(
                    submodules.mamba_moe_layer,
                    config=self.config,
                    mamba_ssm_ngroups=mamba_ssm_ngroups,
                    layer_number=i + 1 + pp_layer_offset,
                    residual_in_fp32=residual_in_fp32,
                )
            elif layer_type == LayerSymbols.TRANSFORMER_MOE:
                # Transformer layers apply their own pp_layer_offset
                # if (i + 1) % self.config.input_conv_freq == 1 and (i + 1) % self.config.knowledge_block_freq == 1:
                #     layer = build_module(
                #         submodules.attention_moe_layer, config=self.config, layer_number=i + 1
                #     )
                #     skip_next = True
                # else:
                layer = build_module(
                    submodules.transformer_layer, config=self.config, layer_number=i + 1 + pp_layer_offset,
                )
            # elif layer_type == LayerSymbols.MLP:
            #     print("submodules.mlp_layer", submodules.mlp_layer)
            #     # Transformer layers apply their own pp_layer_offset
            #     layer = build_module(submodules.mlp_layer, config=self.config, layer_number=i + 1)
            # elif layer_type == LayerSymbols.MOE:
            #     # Transformer layers apply their own pp_layer_offset
            #     print("submodules.moe_layer", submodules.moe_layer)
            #     layer = build_module(submodules.moe_layer, config=self.config, layer_number=i + 1)
            else:
                assert True, "unexpected layer_type"
            self.layers.append(layer)
            self.layer_type_list.append(layer_type)

        # Required for activation recomputation
        self.num_layers_per_pipeline_rank = len(self.layers)

        if self.post_process and self.post_layer_norm:
            # Final layer norm before output.
            self.final_norm = TENorm(
                config=self.config,
                hidden_size=self.config.hidden_size,
                eps=self.config.layernorm_epsilon,
            )
        # self.tp_only_amax_red = config.tp_only_amax_red

        self.apply(partial(_init_weights, n_layer=self.config.num_layers, n_residuals_per_layer=2))

    def _select_layers_for_pipeline_parallel(self, layer_type_list):
        if self.config.virtual_pipeline_model_parallel_size is not None and self.config.zero_bubble_v_schedule:
            assert self.config.virtual_pipeline_model_parallel_size == 2
            pipeline_rank = parallel_state.get_pipeline_model_parallel_rank()
            vp_rank = parallel_state.get_virtual_pipeline_model_parallel_rank()
            pipeline_rank_total = parallel_state.get_pipeline_model_parallel_world_size() 
            pipeline_stage_total = pipeline_rank_total * 2
            num_layers = self.config.num_layers
            num_layers_first_satge = 0
            num_layers_last_stage = 0
            if self.config.num_layers_in_first_pipeline_stage:
                num_layers = num_layers - self.config.num_layers_in_first_pipeline_stage
                pipeline_stage_total = pipeline_stage_total - 1
                # pipeline_rank = pipeline_rank -1
                num_layers_first_satge = self.config.num_layers_in_first_pipeline_stage
            if self.config.num_layers_in_last_pipeline_stage:
                num_layers = num_layers - self.config.num_layers_in_last_pipeline_stage
                pipeline_stage_total = pipeline_stage_total - 1

                num_layers_last_stage = self.config.num_layers_in_last_pipeline_stage

            num_layers_local_stage = 0
            if parallel_state.is_pipeline_last_stage() and num_layers_last_stage != 0:
                num_layers_local_stage = num_layers_last_stage
            elif parallel_state.is_pipeline_first_stage() and num_layers_first_satge != 0:
                num_layers_local_stage = num_layers_first_satge
            # else:
            assert num_layers % pipeline_stage_total == 0, "Number of layers excluded first and last stage must be divisible by pipeline stages except first and last stage."
            num_layers_per_pipeline_stage = (
                num_layers // pipeline_stage_total
            )

            # self.num_layers = self.num_layers // self.config.virtual_pipeline_model_parallel_size
            # With 8 layers, 2 stages, and 4 model chunks, we want an assignment of
            # layers to stages like (each list is a model chunk):
            # Stage 0: [0]  [2]  [4]  [6]
            # Stage 1: [1]  [3]  [5]  [7]
            # With 8 layers, 2 stages, and 2 virtual stages, we want an assignment of
            # layers to stages like (each list is a model chunk):
            # Stage 0: [0, 1]  [4, 5]
            # Stage 1: [2, 3]  [6, 7]
            # offset = parallel_state.get_virtual_pipeline_model_parallel_rank() * (
            #     self.config.num_layers // self.config.virtual_pipeline_model_parallel_size) + \
            #     (parallel_state.get_pipeline_model_parallel_rank() * self.num_layers)

            if parallel_state.is_pipeline_first_stage():
                offset = 0
                selected_list = layer_type_list[offset : offset + num_layers_local_stage if num_layers_local_stage != 0 else offset + num_layers_per_pipeline_stage]
            elif not parallel_state.is_pipeline_last_stage():
                if vp_rank == 0:
                    if num_layers_first_satge != 0:
                        offset = num_layers_per_pipeline_stage * (pipeline_rank - 1) + num_layers_first_satge
                    else:
                        offset = num_layers_per_pipeline_stage * pipeline_rank
                else:
                    if num_layers_first_satge != 0:
                        offset = num_layers_per_pipeline_stage * (pipeline_stage_total // 2 - 1) + num_layers_first_satge + (pipeline_rank_total - pipeline_rank) * num_layers_per_pipeline_stage
                    else:
                        offset = num_layers_per_pipeline_stage * (pipeline_stage_total // 2) + (pipeline_rank_total - pipeline_rank) * num_layers_per_pipeline_stage

                selected_list = layer_type_list[offset : offset + num_layers_per_pipeline_stage]
                    # offset = self.config.num_layers - (pipeline_rank + 1) * self.num_layers
            else:
                if num_layers_first_satge != 0:
                    offset = num_layers_per_pipeline_stage * (pipeline_stage_total // 2 - 1) + num_layers_first_satge + (pipeline_rank_total - pipeline_rank) * num_layers_per_pipeline_stage
                else:
                    offset = num_layers_per_pipeline_stage * (pipeline_stage_total // 2 ) + (pipeline_rank_total - pipeline_rank) * num_layers_per_pipeline_stage

                selected_list = layer_type_list[offset : offset + num_layers_local_stage if num_layers_local_stage != 0 else offset + num_layers_per_pipeline_stage]
            

            #     if num_layers_first_satge != 0:
            #         offset = num_layers_per_pipeline_rank * (pipeline_rank - 1) + num_layers_first_satge
            #     else:
            #         offset = num_layers_per_pipeline_rank * pipeline_rank
            #     selected_list = layer_type_list[offset : offset + num_layers_loal_rank if num_layers_loal_rank != 0 else offset + num_layers_per_pipeline_rank]

            # assert self.config.virtual_pipeline_model_parallel_size == 2
            # if parallel_state.get_virtual_pipeline_model_parallel_rank() == 0:
            #     offset = parallel_state.get_pipeline_model_parallel_rank() * num_layers_per_pipeline_stage
            # else:
            #     offset = self.config.num_layers - (parallel_state.get_pipeline_model_parallel_rank() + 1) * self.num_layers

        else:
            pipeline_rank = parallel_state.get_pipeline_model_parallel_rank()
            pipeline_rank_total = parallel_state.get_pipeline_model_parallel_world_size()
            num_layers = self.config.num_layers
            num_layers_first_satge = 0
            num_layers_last_stage = 0
            if self.config.num_layers_in_first_pipeline_stage:
                num_layers = num_layers - self.config.num_layers_in_first_pipeline_stage
                pipeline_rank_total = pipeline_rank_total - 1
                # pipeline_rank = pipeline_rank -1
                num_layers_first_satge = self.config.num_layers_in_first_pipeline_stage
            if self.config.num_layers_in_last_pipeline_stage:
                num_layers = num_layers - self.config.num_layers_in_last_pipeline_stage
                pipeline_rank_total = pipeline_rank_total - 1

                num_layers_last_stage = self.config.num_layers_in_last_pipeline_stage

            num_layers_loal_rank = 0
            if parallel_state.is_pipeline_last_stage() and num_layers_last_stage != 0:
                num_layers_loal_rank = num_layers_last_stage
            elif parallel_state.is_pipeline_first_stage() and num_layers_first_satge != 0:
                num_layers_loal_rank = num_layers_first_satge
            # else:
            num_layers_per_pipeline_rank = (
                num_layers // pipeline_rank_total
            )
                

            assert parallel_state.get_virtual_pipeline_model_parallel_world_size() is None, (
                "The Mamba hybrid model does not currently support "
                "virtual/interleaved pipeline parallelism"
            )
            if parallel_state.is_pipeline_first_stage():
                offset = 0
                selected_list = layer_type_list[offset : offset + num_layers_loal_rank if num_layers_loal_rank != 0 else offset + num_layers_per_pipeline_rank]
            elif not parallel_state.is_pipeline_last_stage():
                if num_layers_first_satge != 0:
                    offset = num_layers_per_pipeline_rank * (pipeline_rank - 1) + num_layers_first_satge
                else:
                    offset = num_layers_per_pipeline_rank * pipeline_rank
                selected_list = layer_type_list[offset : offset + num_layers_per_pipeline_rank]
            else:
                if num_layers_first_satge != 0:
                    offset = num_layers_per_pipeline_rank * (pipeline_rank - 1) + num_layers_first_satge
                else:
                    offset = num_layers_per_pipeline_rank * pipeline_rank
                selected_list = layer_type_list[offset : offset + num_layers_loal_rank if num_layers_loal_rank != 0 else offset + num_layers_per_pipeline_rank]
        # if pipeline_rank < 0:
        #     offset = 0
        #     selected_list = layer_type_list[offset : offset + num_layers_loal_rank]
        # else:
        #     offset = pipeline_rank * num_layers_per_pipeline_rank
        #     if num_layers_first_satge != 0:
        #         offset = offset + num_layers_first_satge
        #     selected_list = layer_type_list[offset : offset + num_layers_per_pipeline_rank if num_layers_loal_rank != 0 else offset + num_layers_loal_rank]
        
        print("### rank: {}, pp_rank {}, vp_rank: {}, offset: {}, selected_list: {}\n".format(torch.distributed.get_rank(), pipeline_rank, vp_rank, offset, selected_list))

        return offset, selected_list

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None):
        return {
            i: layer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype)
            for i, layer in enumerate(self.layers)
        }

    def set_input_tensor(self, input_tensor: Tensor):
        """Set input tensor to be used instead of forward()'s input.

        When doing pipeline parallelism the input from the previous
        stage comes from communication, not from the input, so the
        model's forward_step_func won't have it. This function is thus
        used by internal code to bypass the input provided by the
        forward_step_func"""
        self.input_tensor = input_tensor

    def _get_layer(self, layer_number: int):
        return self.layers[layer_number]

    def _checkpointed_forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor,
        context: Tensor,
        context_mask: Tensor,
        rotary_pos_emb: Tensor,
        attention_bias: Tensor,
        packed_seq_params: PackedSeqParams,
    ):
        """Forward method with activation checkpointing."""

        def custom(start: int, end: int):
            def custom_forward(
                hidden_states, attention_mask, context, context_mask, rotary_pos_emb
            ):
                for index in range(start, end):
                    layer = self._get_layer(index)
                    hidden_states, context = layer(
                        hidden_states=hidden_states,
                        attention_mask=attention_mask,
                        context=context,
                        context_mask=context_mask,
                        rotary_pos_emb=rotary_pos_emb,
                        attention_bias=attention_bias,
                        inference_params=None,
                        packed_seq_params=packed_seq_params,
                    )
                return hidden_states, context

            return custom_forward

        def checkpoint_handler(forward_func):
            """Determines whether to use the `te_checkpoint` or `tensor_parallel.checkpoint`"""
            if self.config.fp8:
                return te_checkpoint(
                    forward_func,
                    self.config.distribute_saved_activations,
                    tensor_parallel.random.get_cuda_rng_tracker,
                    parallel_state.get_tensor_model_parallel_group(),
                    hidden_states,
                    attention_mask,
                    context,
                    context_mask,
                    rotary_pos_emb,
                )
            else:
                return tensor_parallel.checkpoint(
                    forward_func,
                    self.config.distribute_saved_activations,
                    hidden_states,
                    attention_mask,
                    context,
                    context_mask,
                    rotary_pos_emb,
                )

        if self.config.recompute_method == 'uniform':
            # Uniformly divide the total number of Transformer layers and checkpoint
            # the input activation of each divided chunk.
            # A method to further reduce memory usage reducing checkpoints.
            layer_idx = 0
            while layer_idx < self.num_layers_per_pipeline_rank:
                hidden_states, context = checkpoint_handler(
                    custom(layer_idx, layer_idx + self.config.recompute_num_layers)
                )

                layer_idx += self.config.recompute_num_layers

        elif self.config.recompute_method == 'block':
            # Checkpoint the input activation of only a set number of individual
            # Transformer layers and skip the rest.
            # A method fully use the device memory removing redundant re-computation.
            recompute_skip_num_layers = 0
            for layer_idx in range(self.num_layers_per_pipeline_rank):
                # Skip recomputation when input grad computation is not needed.
                # Need to have at least one input tensor with gradient computation
                # for re-enterant autograd engine.
                if self.config.fp8 and not hidden_states.requires_grad:
                    recompute_skip_num_layers += 1
                if (
                    layer_idx >= recompute_skip_num_layers
                    and layer_idx < self.config.recompute_num_layers + recompute_skip_num_layers
                ):
                    hidden_states, context = checkpoint_handler(custom(layer_idx, layer_idx + 1))
                else:
                    hidden_states, context = custom(layer_idx, layer_idx + 1)(
                        hidden_states, attention_mask, context, context_mask, rotary_pos_emb
                    )
        else:
            raise ValueError("Invalid activation recompute method.")

        return hidden_states

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor,
        context: Tensor = None,
        context_mask: Tensor = None,
        rotary_pos_emb: Tensor = None,
        rotary_pos_cos: Tensor = None,
        rotary_pos_sin: Tensor = None,
        attention_bias: Tensor = None,
        inference_params: InferenceParams = None,
        packed_seq_params: PackedSeqParams = None,
        sequence_len_offset: Tensor = None,
    ):
        if not self.pre_process:
            # See set_input_tensor()
            hidden_states = self.input_tensor
            # print("### stackV3 forward input_tensor: {}\n".format(hidden_states))


        if inference_params:
            # NOTE(bnorick): match InferenceParams attributes for mamba_ssm.utils.generation.InferenceParams,
            # this hack supports eval
            inference_params.max_seqlen = inference_params.max_sequence_length
            inference_params.seqlen_offset = inference_params.sequence_len_offset

        if self.config.sequence_parallel:
            rng_context = tensor_parallel.get_cuda_rng_tracker().fork()
        else:
            rng_context = nullcontext()

        # if self.config.fp8:
        #     import transformer_engine  # To keep out TE dependency when not training in fp8

        #     if self.config.fp8 == "e4m3":
        #         fp8_format = transformer_engine.common.recipe.Format.E4M3
        #     elif self.config.fp8 == "hybrid":
        #         fp8_format = transformer_engine.common.recipe.Format.HYBRID
        #     else:
        #         raise ValueError("E4M3 and HYBRID are the only supported FP8 formats.")

        #     fp8_recipe = TEDelayedScaling(
        #         config=self.config,
        #         fp8_format=fp8_format,
        #         override_linear_precision=(False, False, not self.config.fp8_wgrad),
        #     )
        #     fp8_group = None
        #     if parallel_state.model_parallel_is_initialized():
        #         fp8_group = parallel_state.get_amax_reduction_group(
        #             with_context_parallel=True, tp_only_amax_red=self.tp_only_amax_red
        #         )
        #     fp8_context = transformer_engine.pytorch.fp8_autocast(
        #         enabled=True, fp8_recipe=fp8_recipe, fp8_group=fp8_group
        #     )
        # else:
        #     fp8_context = nullcontext()

        # with rng_context, fp8_context:
            # Forward pass.
        if self.config.recompute_granularity == 'full' and self.training:
            # print("### stackV3 forward enter recompute_granularity==full")
            hidden_states = self._checkpointed_forward(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                context=context,
                context_mask=context_mask,
                rotary_pos_emb=rotary_pos_emb,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
            )
        else:
            for layer, symbol, idx in zip(self.layers, self.layer_type_list, range(len(self.layer_type_list))):
                # hidden_states = layer(
                #     hidden_states,
                #     attention_mask,
                #     inference_params=inference_params,
                #     rotary_pos_emb=rotary_pos_emb,
                # )
                            
                            
                # print("### stackV3 forward enter normal forward idx: {}, layer_num: {}, layer: {}".format(idx, layer.layer_number, layer))

                hidden_states, context = layer(
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    context=context,
                    context_mask=context_mask,
                    rotary_pos_emb=rotary_pos_emb,
                    attention_bias=attention_bias,
                    inference_params=inference_params,
                    packed_seq_params=packed_seq_params,
                )

                # print("### stackV3 forward enter normal forward idx: {}, layer_num: {}, output: {}".format(idx, layer.layer_number, hidden_states))


                # The attention layer (currently a simplified transformer layer)
                # outputs a tuple of (hidden_states, context). Context is intended
                # for cross-attention, and is not needed in our model.
                if isinstance(hidden_states, tuple):
                    hidden_states = hidden_states[0]

        # Final layer norm.
        if self.post_process and self.post_layer_norm:
            hidden_states = self.final_norm(hidden_states)

        # Ensure that the tensor passed between pipeline parallel stages is
        # viewless. See related notes in TransformerBlock and TransformerLayer
        output = make_viewless_tensor(
            inp=hidden_states, requires_grad=hidden_states.requires_grad, keep_graph=True
        )

        return output
    
    def sharded_state_dict(
        self, prefix: str = '', sharded_offsets: tuple = (), metadata: dict = None
    ) -> ShardedStateDict:
        """
        Returns a sharded state dictionary for the current object.

        This function constructs a sharded state dictionary by iterating over the layers
        in the current object, computing the sharded state dictionary for each layer,
        and combining the results into a single dictionary.

        Parameters:
            prefix (str): The prefix to use for the state dictionary keys.
            sharded_offsets (tuple): The sharded offsets to use for the state dictionary.
            metadata (dict): Additional metadata to use when computing the sharded state dictionary.

        Returns:
            dict: The sharded state dictionary for the current object.
        """

        sharded_state_dict = {}
        layer_prefix = f'{prefix}layers.'

        for local_layer_idx, layer in enumerate(self.layers):

            global_layer_offset = layer.layer_number - 1  # self.layer_number starts at 1
            state_dict_prefix = (
                f'{layer_prefix}{local_layer_idx}.'  # module list index in MambaBlock
            )

            sharded_prefix = f'{layer_prefix}{global_layer_offset}.'
            sharded_pp_offset = []

            layer_sharded_state_dict = layer.sharded_state_dict(
                state_dict_prefix, sharded_pp_offset, metadata
            )

            replace_prefix_for_sharding(layer_sharded_state_dict, state_dict_prefix, sharded_prefix)

            sharded_state_dict.update(layer_sharded_state_dict)

        # Add modules other than self.layers
        for name, module in self.named_children():
            if not module is self.layers:
                sharded_state_dict.update(
                    sharded_state_dict_default(
                        module, f'{prefix}{name}.', sharded_offsets, metadata
                    )
                )

        return sharded_state_dict
