# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

from contextlib import nullcontext
from dataclasses import dataclass
from typing import List, Optional, Union

import torch
from torch import Tensor
from torch import nn
import math
from einops import repeat

from megatron.core import InferenceParams, parallel_state, tensor_parallel
from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.dist_checkpointing.utils import replace_prefix_for_sharding
from megatron.core.fusions.fused_layer_norm import FusedLayerNorm
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import BaseTransformerLayer, TransformerLayer
from megatron.core.transformer.utils import sharded_state_dict_default
from megatron.core.utils import is_te_min_version, make_viewless_tensor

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
import torch
import torch.nn as nn
import math

class causal_conv1d(nn.Module):
    """正确的因果卷积实现：输出长度与输入长度相同"""
    
    def __init__(self, in_channels, out_channels, kernel_size, bias=True):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, 
                             padding=kernel_size-1,  # 足够的右侧padding
                             bias=bias)
        self.kernel_size = kernel_size
        

        nn.init.kaiming_uniform_(self.conv.weight, a=math.sqrt(5))
        if bias:
            nn.init.zeros_(self.conv.bias)
    
    def forward(self, x):
        # x: [B, C, L]

        y = self.conv(x)

        return y[..., :x.size(-1)]


class GatedConv1d(nn.Module):
    """修正后的门控因果卷积"""
    
    def __init__(self, in_channels, out_channels, kernel_size, bias=True):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, 
                             padding=kernel_size-1, bias=bias)
        self.gate_conv = nn.Conv1d(in_channels, out_channels, kernel_size, 
                                  padding=kernel_size-1, bias=bias)
        self.kernel_size = kernel_size
        
       
        nn.init.kaiming_uniform_(self.conv.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.gate_conv.weight, a=math.sqrt(5))
        if bias:
            nn.init.zeros_(self.conv.bias)
            nn.init.zeros_(self.gate_conv.bias)
    
    def forward(self, x):
       
        conv_out = self.conv(x)
        gate_conv_out = self.gate_conv(x)
        

        conv_out = conv_out[..., :x.size(-1)]
        gate_conv_out = gate_conv_out[..., :x.size(-1)]
        
        gate = torch.sigmoid(gate_conv_out)
        return conv_out * gate


class ContextAwareGatedConv1d(nn.Module):
    """修正后的上下文感知门控因果卷积"""
    
    def __init__(self, in_channels, out_channels, kernel_size, bias=True):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, 
                             padding=kernel_size-1, bias=bias)
        self.gate_conv = nn.Conv1d(in_channels, out_channels, kernel_size, 
                                  padding=kernel_size-1, bias=bias)
        self.kernel_size = kernel_size
        
        self.context_analyzer = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),  # 全局平均池化
            nn.Flatten(),
            nn.Linear(in_channels, in_channels // 4),
            nn.ReLU(),
            nn.Linear(in_channels // 4, out_channels),
            nn.Sigmoid()
        )
        
        nn.init.kaiming_uniform_(self.conv.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.gate_conv.weight, a=math.sqrt(5))
        if bias:
            nn.init.zeros_(self.conv.bias)
            nn.init.zeros_(self.gate_conv.bias)
    
    def forward(self, x):
        # 卷积
        conv_out = self.conv(x)
        gate_conv_out = self.gate_conv(x)
        
        # 裁剪到正确长度
        conv_out = conv_out[..., :x.size(-1)]
        gate_conv_out = gate_conv_out[..., :x.size(-1)]
        
        # 上下文门控
        context_gate = self.context_analyzer(x).unsqueeze(-1)  # [B, C, 1]
        
        # 局部门控
        local_gate = torch.sigmoid(gate_conv_out)
        final_gate = local_gate * context_gate
        
        return conv_out * final_gate


class MultiHeadGatedConv1d(nn.Module):
    """修正后的多头门控因果卷积"""
    
    def __init__(self, in_channels, out_channels, kernel_size, num_heads=4, bias=True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = out_channels // num_heads
        self.kernel_size = kernel_size
        assert out_channels % num_heads == 0, "out_channels must be divisible by num_heads"
        
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, 
                             padding=kernel_size-1, bias=bias)
        
        self.gate_heads = nn.ModuleList([
            nn.Conv1d(in_channels, self.head_dim, kernel_size, 
                     padding=kernel_size-1, bias=bias)
            for _ in range(num_heads)
        ])
        
        self.gate_fusion = nn.Linear(num_heads, 1)
        
        nn.init.kaiming_uniform_(self.conv.weight, a=math.sqrt(5))
        for gate_head in self.gate_heads:
            nn.init.kaiming_uniform_(gate_head.weight, a=math.sqrt(5))
            if bias:
                nn.init.zeros_(gate_head.bias)
    
    def forward(self, x):
   
        conv_out = self.conv(x)
        conv_out = conv_out[..., :x.size(-1)] 
        

        gate_outputs = []
        for gate_head in self.gate_heads:
            gate_out = gate_head(x)
            gate_out = gate_out[..., :x.size(-1)]  
            gate_outputs.append(torch.sigmoid(gate_out))
        
     
        gates = torch.stack(gate_outputs, dim=-1)  # [B, head_dim, L, num_heads]
        B, _, L, _ = gates.shape
        gates = gates.reshape(B*self.head_dim*L, self.num_heads)
        fused_gates = torch.sigmoid(self.gate_fusion(gates))  # [B*head_dim*L, 1]
        fused_gates = fused_gates.reshape(B, self.head_dim, L)
        
  
        final_gates = fused_gates.repeat(1, self.num_heads, 1)
        
        return conv_out * final_gates


class AdaptiveGatedConv1d(nn.Module):
    """修正后的自适应门控因果卷积"""
    
    def __init__(self, in_channels, out_channels, kernel_size, bias=True):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, 
                             padding=kernel_size-1, bias=bias)
        self.gate_conv = nn.Conv1d(in_channels, out_channels, kernel_size, 
                                  padding=kernel_size-1, bias=bias)
        self.kernel_size = kernel_size
        
 
        self.adaptive_net = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(in_channels, in_channels // 2),
            nn.ReLU(),
            nn.Linear(in_channels // 2, 3),  # 生成3个自适应参数
            nn.Tanh()
        )
        

        nn.init.kaiming_uniform_(self.conv.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.gate_conv.weight, a=math.sqrt(5))
        if bias:
            nn.init.zeros_(self.conv.bias)
            nn.init.zeros_(self.gate_conv.bias)
    
    def forward(self, x):
 
        conv_out = self.conv(x)
        gate_conv_out = self.gate_conv(x)
        

        conv_out = conv_out[..., :x.size(-1)]
        gate_conv_out = gate_conv_out[..., :x.size(-1)]
        

        adaptive_params = self.adaptive_net(x)  # [B, 3]
        alpha, beta, gamma = adaptive_params.split(1, dim=-1) 

        gate = torch.sigmoid(alpha * gate_conv_out + beta) * gamma
        
        return conv_out * gate


def get_num_layers_to_build(config: TransformerConfig) -> int:
    """
    Determine the number of transformer layers to build for the current pipeline stage.
    Args:
        config (TransformerConfig): Configuration object containing transformer model parameters.

    Returns:
        int: The number of layers to be built for the current pipeline stage.
    """
    if (
        config.num_layers_in_first_pipeline_stage is not None
        or config.num_layers_in_last_pipeline_stage is not None
    ):

        assert not (
            config.account_for_embedding_in_pipeline_split
            or config.account_for_loss_in_pipeline_split
        ), " \
        Does not support standalone embedding stage and standalone loss stage with uneven pp"
        # Number of layers to distribute over rest of pipeline stages
        layers_to_distribute = config.num_layers
        # Number of pipeline stages left for distributing transformer layers
        pipeline_stages_left = parallel_state.get_pipeline_model_parallel_world_size()

        # If the uneven first (last) pipeline stage is enabled, remove the specified number
        # of layers to calculate the number of layers on each middle pipeline stage.
        if config.num_layers_in_first_pipeline_stage is not None:
            layers_to_distribute -= config.num_layers_in_first_pipeline_stage
            pipeline_stages_left -= 1

        if config.num_layers_in_last_pipeline_stage is not None:
            layers_to_distribute -= config.num_layers_in_last_pipeline_stage
            pipeline_stages_left -= 1

        assert (
            layers_to_distribute % pipeline_stages_left == 0
        ), "With uneven pipelineing the left over layers must be divisible by left over stages"
        num_layers_per_pipeline_rank = layers_to_distribute // pipeline_stages_left

        # If the uneven first (last) pipeline stage is enabled, return the specified number
        # of layers for all virtual pipeline parallel stages within the first (last) pipeline
        # parallel stage.
        if (
            parallel_state.is_pipeline_first_stage(ignore_virtual=True)
            and config.num_layers_in_first_pipeline_stage is not None
        ):
            num_layers_per_pipeline_rank = config.num_layers_in_first_pipeline_stage

        if (
            parallel_state.is_pipeline_last_stage(ignore_virtual=True)
            and config.num_layers_in_last_pipeline_stage is not None
        ):
            num_layers_per_pipeline_rank = config.num_layers_in_last_pipeline_stage
    else:
        # Include the embedding layer and loss layer into pipeline parallelism partition
        num_layers = config.num_layers
        if config.account_for_embedding_in_pipeline_split:
            num_layers += 1

        if config.account_for_loss_in_pipeline_split:
            num_layers += 1

        assert (
            num_layers % config.pipeline_model_parallel_size == 0
        ), "num_layers should be divisible by pipeline_model_parallel_size"
        num_layers_per_pipeline_rank = num_layers // config.pipeline_model_parallel_size

    if parallel_state.get_virtual_pipeline_model_parallel_world_size() is not None:
        # Interleaved pipeline parallelism:
        # Number of layers in each model chunk is the number of layers in the stage,
        # divided by the number of model chunks in a stage.
        # With 8 layers, 2 stages, and 4 model chunks, we want an assignment of
        # layers to stages like (each list is a model chunk):
        # Stage 0: [0]  [2]  [4]  [6]
        # Stage 1: [1]  [3]  [5]  [7]
        # With 8 layers, 2 stages, and 2 virtual stages, we want an assignment of
        # layers to stages like (each list is a model chunk):
        # Stage 0: [0, 1]  [4, 5]
        # Stage 1: [2, 3]  [6, 7]
        vp_size = parallel_state.get_virtual_pipeline_model_parallel_world_size()

        assert (
            num_layers_per_pipeline_rank % vp_size == 0
        ), "num_layers_per_pipeline_rank should be divisible by vp_size"
        num_layers_per_virtual_rank = num_layers_per_pipeline_rank // vp_size

        num_layers_to_build = num_layers_per_virtual_rank

    else:
        # Non-interleaved pipeline parallelism:
        # Each stage gets a contiguous set of layers.
        num_layers_to_build = num_layers_per_pipeline_rank

    # The embedding (or loss) layer cannot function as a standalone transformer layer
    # Reduce the number of layers to construct by 1 on the first (or last) stage if the
    # embedding (or loss) layer is included in the pipeline parallelism partition and placement.
    if parallel_state.is_pipeline_first_stage() and config.account_for_embedding_in_pipeline_split:
        num_layers_to_build -= 1
        assert num_layers_to_build >= 0, "Not enough layers in the first virtual pipeline stage"

    if parallel_state.is_pipeline_last_stage() and config.account_for_loss_in_pipeline_split:
        num_layers_to_build -= 1
        assert num_layers_to_build >= 0, "Not enough layers in the last virtual pipeline stage"

    return num_layers_to_build


@dataclass
class TransformerBlockSubmodules:
    """
    Dataclass for specifying the submodules of a transformer block.

    This class defines the structure for configuring the layers and normalization
    within a transformer block, allowing for flexible and customizable architecture designs.

    Args:
        layer_specs (List[ModuleSpec], optional): A list of module specifications for
            the layers within the transformer block. Each specification typically
            defines a complete transformer layer (e.g., self-attention, feed-forward network).
        layer_norm (Optional[Union[ModuleSpec, torch.nn.Module]], optional): Specification
            or instance of the layer normalization to be applied.
    """

    layer_specs: List[ModuleSpec] = None
    layer_norm: Optional[Union[ModuleSpec, torch.nn.Module]] = None


def _get_block_submodules(
    config: TransformerConfig, spec: Union[TransformerBlockSubmodules, ModuleSpec]
) -> TransformerBlockSubmodules:
    """
    Retrieve or construct TransformerBlockSubmodules based on the provided specification.

    Args:
        config (TransformerConfig): Configuration object for the transformer model.
        spec (Union[TransformerBlockSubmodules, ModuleSpec]): Specification for the
            transformer block submodules. Can be either a TransformerBlockSubmodules
            instance or a ModuleSpec.

    Returns:
        TransformerBlockSubmodules: The submodules for the transformer block.
    """

    # Transformer block submodules.
    if isinstance(spec, TransformerBlockSubmodules):
        return spec

    # ModuleSpec here is generally assumed to be for a transformer layer that
    # is implemented in `transformer_layer.py` or if it subclasses
    # `BaseTransformerLayer` from the `transformer_layer.py` file.
    elif isinstance(spec, ModuleSpec):
        if issubclass(spec.module, TransformerBlock):
            return spec.submodules
        elif issubclass(spec.module, BaseTransformerLayer):
            num_layers = get_num_layers_to_build(config)
            return TransformerBlockSubmodules(
                layer_specs=[spec] * num_layers, layer_norm=LayerNormImpl
            )
        else:
            raise Exception(f"specialize for {spec.module.__name__}.")
    else:
        raise Exception(f"specialize for {type(spec).__name__}.")


class TransformerBlock(MegatronModule):
    """Transformer class."""

    def __init__(
        self,
        config: TransformerConfig,
        spec: Union[TransformerBlockSubmodules, ModuleSpec],
        post_layer_norm: bool = True,
        pre_process: bool = True,
        post_process: bool = True,
    ):
        super().__init__(config=config)

        self.submodules = _get_block_submodules(config, spec)
        self.post_layer_norm = post_layer_norm
        self.pre_process = pre_process
        self.post_process = post_process
        # Dictionary to store CUDA graphs. Number of items in the dictionary = len(self.layers).
        # Item `i` in the dictionary is a list of `N` CUDA graphs for layer 'i' where N is the
        # number of microbatches. Multiple CUDA graphs per layer is required to support
        # pipelining which requires running FWD graph of multiple microbatches before BWD graph.
        # To enable CUDA graph, this dictionary should be populated in the model training script
        # with the graphs returned by make_graphed_callables API before the first trainng step.
        self.cuda_graphs = {}
        self.current_microbatch = -1

        # required for pipeline parallel schedules
        self.input_tensor = None

        self.checkpoint_core_attention = self.config.recompute_granularity == 'selective'

        if get_cpu_offload_context is not None:
            (self.offload_context, self.group_prefetch_offload_commit_async) = (
                get_cpu_offload_context(
                    self.config.cpu_offloading,
                    self.config.cpu_offloading_num_layers,
                    self.config.num_layers,
                    self.config.cpu_offloading_activations,
                    self.config.cpu_offloading_weights,
                )
            )
            self.config._cpu_offloading_context = (
                self.offload_context if self.config.cpu_offloading else None
            )
        else:
            assert (
                self.config.cpu_offloading is False
            ), "CPU Offloading is enabled when TE is not present"

            self.offload_context, self.group_prefetch_offload_commit_async = nullcontext(), None
            self.config._cpu_offloading_context = None

        self._build_layers()
        self.num_layers_per_pipeline_rank = len(self.layers)
        self.tp_only_amax_red = config.tp_only_amax_red


        # ====== ParScale 输入扩展 ======
        self.parscale_n = getattr(self.config, "parscale_n", 1)
        self.parscale_convs = None
        if self.parscale_n > 1:
           
            self.register_parameter('attn_factor', nn.Parameter(torch.tensor(self.parscale_n, dtype=torch.float32)))
            
            h = self.config.hidden_size
            self.parscale_aggregate_layer = torch.nn.Sequential(
                torch.nn.Linear(self.parscale_n * h, h),
                torch.nn.SiLU(),
                torch.nn.Linear(h, self.parscale_n)
            )
            
            # 检查是否使用conv进行输入扩展
            if getattr(self.config, "parscale_use_conv", False):
                # 检查是否使用门控卷积
                parscale_gate_conv_type = getattr(self.config, "parscale_gate_conv_type", "none")
                
                if parscale_gate_conv_type == "simple":
                    # 最简单的因果卷积
                    self.parscale_convs = nn.ModuleList([
                        causal_conv1d(
                            in_channels=h, out_channels=h, kernel_size=k, bias=True
                        ) for k in range(2, self.parscale_n + 1)
                    ])
                elif parscale_gate_conv_type == "context_aware":
                    # 上下文感知门控卷积
                    self.parscale_convs = nn.ModuleList([
                        ContextAwareGatedConv1d(
                            in_channels=h, out_channels=h, kernel_size=k, bias=True
                        ) for k in range(2, self.parscale_n + 1)
                    ])
                elif parscale_gate_conv_type == "multi_head":
                    # 多头门控卷积
                    num_heads = getattr(self.config, "parscale_gate_conv_heads", 4)
                    self.parscale_convs = nn.ModuleList([
                        MultiHeadGatedConv1d(
                            in_channels=h, out_channels=h, kernel_size=k, 
                            num_heads=num_heads, bias=True
                        ) for k in range(2, self.parscale_n + 1)
                    ])
                elif parscale_gate_conv_type == "adaptive":
                    # 自适应门控卷积
                    self.parscale_convs = nn.ModuleList([
                        AdaptiveGatedConv1d(
                            in_channels=h, out_channels=h, kernel_size=k, bias=True
                        ) for k in range(2, self.parscale_n + 1)
                    ])
                else:
                    # 原始普通卷积
                    self.parscale_convs = nn.ModuleList([
                        nn.Conv1d(
                            in_channels=h, out_channels=h, kernel_size=k, bias=True
                        ) for k in range(2, self.parscale_n + 1)
                    ])
                    for conv in self.parscale_convs:
                        nn.init.kaiming_uniform_(conv.weight, a=math.sqrt(5))
                        if conv.bias is not None:
                            nn.init.zeros_(conv.bias)
        # ====== ParScale 输入扩展结束 ======

    def _build_layers(self):
        # Transformer layers.
        # @jcasper can we improve how we deal with layer_number?
        # currently it's only used in CoreAttention?
        # if self.apply_query_key_layer_scaling:
        #     coeff = self.layer_number
        #     self.norm_factor *= coeff
        def build_layer(layer_spec, layer_number):
            return build_module(layer_spec, config=self.config, layer_number=layer_number)

        # offset is implicit in TransformerLayer
        self.layers = torch.nn.ModuleList(
            [
                build_layer(layer_spec, i + 1)
                for i, layer_spec in enumerate(self.submodules.layer_specs)
            ]
        )

        # @TODO: add back account_for_embedding_in_pipeline_split (see issue #293)
        # In pipeline parallelism, we want to add this LN only to the last stage of the pipeline
        # self.post_process and self.post_layer_norm guide this behavior
        if self.submodules.layer_norm and self.post_process and self.post_layer_norm:
            self.final_layernorm = build_module(
                self.submodules.layer_norm,
                config=self.config,
                hidden_size=self.config.hidden_size,
                eps=self.config.layernorm_epsilon,
            )
        else:
            self.final_layernorm = None  # Either this or nn.Identity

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

    def set_input_tensor(self, input_tensor: Tensor):
        """Set input tensor to be used instead of forward()'s input.

        When doing pipeline parallelism the input from the previous
        stage comes from communication, not from the input, so the
        model's forward_step_func won't have it. This function is thus
        used by internal code to bypass the input provided by the
        forward_step_func"""
        self.input_tensor = input_tensor

    def get_cuda_graph_optional_args(
        self,
        attention_mask: Tensor,
        context: Tensor,
        context_mask: Tensor,
        rotary_pos_emb: Tensor,
        attention_bias: Tensor,
        inference_params: InferenceParams,
        packed_seq_params: PackedSeqParams,
    ):
        """Get optional tensor arguments for CUDA graph."""

        optional_inputs = {}
        optional_inputs['is_first_microbatch'] = self.current_microbatch == 0
        try:
            import transformer_engine.pytorch as te  # pylint: disable=unused-import

            if is_te_min_version("1.10.0", check_equality=False):
                assert not any(
                    [attention_mask, context, context_mask, rotary_pos_emb]
                ), "Keyword Arguments not supported with CUDA graph."
            else:
                optional_inputs['attention_mask'] = attention_mask
                optional_inputs['context'] = context
                optional_inputs['context_mask'] = context_mask
                optional_inputs['rotary_pos_emb'] = rotary_pos_emb
        except ImportError:
            raise RuntimeError("CUDAGraph requires TransformerEngine, but not installed")
        return optional_inputs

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
        """
        Perform the forward pass through the transformer block.

        This method handles the core computation of the transformer, including
        self-attention, optional cross-attention, and feed-forward operations.

        Args:
            hidden_states (Tensor): Input tensor of shape [s, b, h] where s is the
                sequence length, b is the batch size, and h is the hidden size.
            attention_mask (Tensor): Boolean tensor of shape [1, 1, s, s] for masking
                self-attention.
            context (Tensor, optional): Context tensor for cross-attention.
            context_mask (Tensor, optional): Mask for cross-attention context
            rotary_pos_emb (Tensor, optional): Rotary positional embeddings.
            attention_bias (Tensor): Bias tensor for Q * K.T of shape in shape broadcastable
                to [b, num_head, sq, skv], e.g. [1, 1, sq, skv].
                Used as an alternative to apply attention mask for TE cuDNN attention.
            inference_params (InferenceParams, optional): Parameters for inference-time
                optimizations.
            packed_seq_params (PackedSeqParams, optional): Parameters for packed sequence
                processing.

        Returns:
            Union[Tensor, Tuple[Tensor, Tensor]]: The output hidden states tensor of shape
            [s, b, h], and optionally the updated context tensor if cross-attention is used.
        """

        if not self.pre_process:
            # See set_input_tensor()
            hidden_states = self.input_tensor

        # ====== ParScale 输入扩展 ======
        if getattr(self.config, "parscale_n", 1) > 1:
            n_parscale = self.config.parscale_n
            s, b, h = hidden_states.shape
            outs = [hidden_states]  # 第一份原始
            for conv in self.parscale_convs:
                x = hidden_states.permute(1, 2, 0)  # [b, h, s]
                y = conv(x)  
                y = y.permute(2, 0, 1)  # [s, b, h]
                outs.append(y)
            hidden_states = torch.cat(outs, dim=1)  # [s, n*b, h]
            # attention_mask/context 同步扩展
            if attention_mask is not None:
                attention_mask = torch.repeat_interleave(attention_mask, n_parscale, dim=1)
            if context is not None:
                context = torch.cat([context] * n_parscale, dim=1)
            if context_mask is not None:
                context_mask = torch.repeat_interleave(context_mask, n_parscale, dim=1)
        # ====== ParScale 输入扩展结束 ======

        # Update the inference parameters with the current batch size in case it is variable
        if inference_params and not self.training:
            inference_params.current_batch_size = hidden_states.size(1)

        # Viewless tensor.
        # - We only need to create a viewless tensor in the case of micro batch
        #   size (mbs) == 1, since in this case, 'hidden_states.transpose()'
        #   above creates a view tensor, and '.contiguous()' is a pass-through.
        #   For mbs >= 2, '.contiguous()' creates a new tensor, eliminating
        #   the need to make it viewless.
        #
        #   However, we don't explicitly check mbs == 1 here because
        #   make_viewless_tensor() has negligible overhead when its input
        #   is already viewless.
        #
        # - For the 'else' case above, calling make_viewless_tensor() here is
        #   likely redundant, since p2p_communication.py (likely originator)
        #   already creates viewless tensors. That said, make_viewless_tensor()
        #   is called here to be future-proof and corner-case-proof.
        hidden_states = make_viewless_tensor(inp=hidden_states, requires_grad=True, keep_graph=True)

        if self.config.sequence_parallel:
            rng_context = tensor_parallel.get_cuda_rng_tracker().fork()
        else:
            rng_context = nullcontext()

        if self.config.fp8 and self.training:
            import transformer_engine  # To keep out TE dependency when not training in fp8

            if self.config.fp8 == "e4m3":
                fp8_format = transformer_engine.common.recipe.Format.E4M3
            elif self.config.fp8 == "hybrid":
                fp8_format = transformer_engine.common.recipe.Format.HYBRID
            else:
                raise ValueError("E4M3 and HYBRID are the only supported FP8 formats.")

            fp8_recipe = TEDelayedScaling(
                config=self.config,
                fp8_format=fp8_format,
                override_linear_precision=(False, False, not self.config.fp8_wgrad),
            )
            fp8_group = None
            if parallel_state.model_parallel_is_initialized():
                fp8_group = parallel_state.get_amax_reduction_group(
                    with_context_parallel=True, tp_only_amax_red=self.tp_only_amax_red
                )
            fp8_context = transformer_engine.pytorch.fp8_autocast(
                enabled=True, fp8_recipe=fp8_recipe, fp8_group=fp8_group
            )
        else:
            fp8_context = nullcontext()

        with rng_context, fp8_context:
            # Forward pass.
            if self.config.recompute_granularity == 'full' and self.training:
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
                for l_no, layer in enumerate(self.layers):
                    with self.offload_context:
                        layer.use_cudagraph = True
                        if (len(self.cuda_graphs) == 0) or (not self.training):
                            hidden_states, context = layer(
                                hidden_states=hidden_states,
                                attention_mask=attention_mask,
                                context=context,
                                context_mask=context_mask,
                                rotary_pos_emb=rotary_pos_emb,
                                rotary_pos_cos=rotary_pos_cos,
                                rotary_pos_sin=rotary_pos_sin,
                                attention_bias=attention_bias,
                                inference_params=inference_params,
                                packed_seq_params=packed_seq_params,
                                sequence_len_offset=sequence_len_offset,
                            )
                        else:
                            # CUDA graph replay for layer `l_no` and microbatch
                            # `self.current_microbatch`. TransformerEngine versions>=1.10
                            # allow keyword arguments with CUDA graph. However, CUDA graph
                            # acccepts only Tensor inputs and Tensor outputs. Hence,
                            # `inference_params` and `packed_seq_params` are excluded from
                            # input list while output is limited to `hidden_states`.
                            cg_index = self.current_microbatch % len(self.cuda_graphs[l_no])
                            assert not any(
                                [inference_params, packed_seq_params]
                            ), "CUDA graph accepts only Tensor inputs."
                            optional_inputs = self.get_cuda_graph_optional_args(
                                attention_mask,
                                context,
                                context_mask,
                                rotary_pos_emb,
                                attention_bias,
                                inference_params,
                                packed_seq_params,
                            )
                            hidden_states = self.cuda_graphs[l_no][cg_index](
                                hidden_states, **optional_inputs
                            )

                    if (
                        torch.is_grad_enabled()
                        and self.config.cpu_offloading
                        and self.group_prefetch_offload_commit_async is not None
                    ):
                        hidden_states = self.group_prefetch_offload_commit_async(hidden_states)



        # ====== ParScale 输出聚合 ======
        if getattr(self.config, "parscale_n", 1) > 1:
            n_parscale = self.config.parscale_n
            h = self.config.hidden_size
            s, nb, _ = hidden_states.shape
            b = nb // n_parscale
            h = self.config.hidden_size
            # [s, n_parscale*b, h] -> [s, b, n_parscale, h]
            hidden_states = hidden_states.view(s, b, n_parscale, h)

            # [s, b, n_parscale, h] -> [s, b, n_parscale*h]
            hs_flat = hidden_states.reshape(s, b, n_parscale * h)


            attn = torch.softmax(self.parscale_aggregate_layer(hs_flat), dim=-1)  # [s, b, n_parscale]
            attn = attn.unsqueeze(-1)  # [s, b, n_parscale, 1]
            
            if getattr(self.config, "parscale_attn_smooth", 0.0) != 0.0:
                attn = attn * (1 - self.config.parscale_attn_smooth) + (self.config.parscale_attn_smooth / n_parscale)
            

            weighted_sum = (hidden_states * attn).sum(dim=2)  # [s, b, h]
            attn_factor = self.attn_factor.to(hidden_states.device, dtype=hidden_states.dtype)
            hidden_states = attn_factor * weighted_sum + hidden_states.mean(dim=2)  # [s, b, h]       

        # ====== ParScale 输出聚合结束 ======


        # Final layer norm.
        if self.final_layernorm is not None:
            hidden_states = self.final_layernorm(hidden_states)
            # TENorm produces a "viewed" tensor. This will result in schedule.py's
            # deallocate_output_tensor() throwing an error, so a viewless tensor is
            # created to prevent this.
            hidden_states = make_viewless_tensor(
                inp=hidden_states, requires_grad=True, keep_graph=True
            )


        return hidden_states

    def sharded_state_dict(
        self, prefix: str = '', sharded_offsets: tuple = (), metadata: dict = None
    ) -> ShardedStateDict:
        """
        Generate a sharded state dictionary for the transformer block.

        Args:
            prefix (str, optional): Prefix to be added to all keys in the state dict.
                Defaults to an empty string.
            sharded_offsets (tuple, optional): Tuple of sharding offsets.
            metadata (dict, optional): Additional metadata for sharding.
                Can specify if layers are non-homogeneous. Defaults to None.

        Returns:
            ShardedStateDict: A dictionary containing the sharded state of the model.
        """
        assert not sharded_offsets, "Unexpected sharded offsets"
        non_homogeneous_layers = metadata is not None and metadata.get(
            'non_homogeneous_layers', False
        )
        if isinstance(self.config.moe_layer_freq, int):
            if self.config.moe_layer_freq > 1:
                non_homogeneous_layers = True
        elif isinstance(self.config.moe_layer_freq, list):
            non_homogeneous_layers = True

        sharded_state_dict = {}

        layer_prefix = f'{prefix}layers.'
        num_layers = self.config.num_layers
        for layer in self.layers:
            offset = TransformerLayer._get_layer_offset(self.config)

            global_layer_offset = layer.layer_number - 1  # self.layer_number starts at 1
            state_dict_prefix = f'{layer_prefix}{global_layer_offset - offset}.'  # module list index in TransformerBlock # pylint: disable=line-too-long
            if non_homogeneous_layers:
                sharded_prefix = f'{layer_prefix}{global_layer_offset}.'
                sharded_pp_offset = []
            else:
                sharded_prefix = layer_prefix
                sharded_pp_offset = [
                    (0, global_layer_offset, num_layers)
                ]  # PP sharding offset for ShardedTensors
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
        
        # Add ParScale modules if they exist
        if hasattr(self, 'parscale_convs') and self.parscale_convs is not None:
            for i, conv in enumerate(self.parscale_convs):
                sharded_state_dict.update(
                    sharded_state_dict_default(
                        conv, f'{prefix}parscale_convs.{i}.', sharded_offsets, metadata
                    )
                )

        if hasattr(self, 'parscale_aggregate_layer'):
            sharded_state_dict.update(
                sharded_state_dict_default(
                    self.parscale_aggregate_layer, f'{prefix}parscale_aggregate_layer.', sharded_offsets, metadata
                )
            )

        return sharded_state_dict
