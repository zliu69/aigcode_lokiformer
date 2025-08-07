                self.parscale_convs = nn.ModuleList([
                    nn.Conv1d(
                        in_channels=h, out_channels=h, kernel_size=k, padding=0, bias=True
                    ) 
                ])
                for conv in self.parscale_convs:
                    # 因果卷积：左侧padding，右侧输出裁剪
                    nn.init.kaiming_uniform_(conv.weight, a=math.sqrt(5))
                    if conv.bias is not None:
                        nn.init.zeros_(conv.bias)
                    conv.causal = True  # 添加属性标记
                    conv.kernel_size_causal = k  # 记录kernel_size
                    # 包装forward实现因果裁剪
                    orig_forward = conv.forward
                    def causal_forward(x, orig_forward=orig_forward, conv=conv):
                        out = orig_forward(x)
                        if getattr(conv, 'causal', False):
                            ks = getattr(conv, 'kernel_size_causal', 1)
                            out = out[:, :, :-ks+1] if ks > 1 else out
                        return out
                    conv.forward = causal_forward






                self.parscale_convs = nn.ModuleList([
                    nn.Conv1d(
                        in_channels=h, out_channels=h, kernel_size=k, padding=k-1, bias=True
                    ) 
                ])
                for conv in self.parscale_convs:
                    nn.init.kaiming_uniform_(conv.weight, a=math.sqrt(5))
                    if conv.bias is not None:
                        nn.init.zeros_(conv.bias)
                    # 包装forward实现因果裁剪
                    orig_forward = conv.forward
                    def causal_forward(x, orig_forward=orig_forward, conv=conv, k=k):
                        out = orig_forward(x)
                        if k > 1:
                            out = out[:, :, :-k+1]
                        return out
                    conv.forward = causal_forward



                self.parscale_convs = nn.ModuleList([
                    nn.Conv1d(
                        in_channels=h, out_channels=h, kernel_size=k, padding=k-1, bias=True
                    ) 
                ])
                for conv in self.parscale_convs:
                    nn.init.kaiming_uniform_(conv.weight, a=math.sqrt(5))
                    if conv.bias is not None:
                        nn.init.zeros_(conv.bias)
                    # 包装forward实现因果裁剪
                    orig_forward = conv.forward
                    def causal_forward(x, orig_forward=orig_forward, conv=conv, k=k):
                        out = orig_forward(x)
                        if k > 1:
                            out = out[:, :, :-k+1]
                        return out
                    conv.forward = causal_forward







        # [Module 0: Input Conv] Optional Conv on the input data
        if (self.config.input_conv_freq 
            and (
                    (self.layer_number > self.config.input_conv_start_layer_idx
                    and (self.layer_number - self.config.input_conv_start_layer_idx) % self.config.input_conv_freq == 0)
                or (self.layer_number == self.config.input_conv_start_layer_idx)
                )
            ):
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
                # setattr(self.conv1d.weight, 'tensor_model_parallel', True)
                # if self.config.use_conv_bias:
                #     setattr(self.conv1d.bias, 'tensor_model_parallel', True)

                if self.config.input_conv_init is not None:
                    torch.nn.init.uniform_(self.conv1d.weight, -self.config.input_conv_init, self.config.input_conv_init)

        else:
            self.conv1d = None

->

        # [Module 0: Input Conv] Optional Conv on the input data
        if (self.config.input_conv_freq 
            and (
                    (self.layer_number > self.config.input_conv_start_layer_idx
                    and (self.layer_number - self.config.input_conv_start_layer_idx) % self.config.input_conv_freq == 0)
                or (self.layer_number == self.config.input_conv_start_layer_idx)
                )
            ):
            with tensor_parallel.get_cuda_rng_tracker().fork():
                if self.config.input_conv_type == "multi_head_gated":
                    # 使用多头门控卷积
                    self.conv1d = MultiHeadGatedConv1d(
                        in_channels=self.config.hidden_size,
                        out_channels=self.config.hidden_size,
                        kernel_size=self.config.conv_attention_kernel_size,
                        num_heads=self.config.input_conv_num_heads,
                        padding=self.config.conv_attention_kernel_size - 1,
                        bias=self.config.use_conv_bias,
                        causal=True,
                    )
                else:
                    # 使用标准卷积
                    self.conv1d = torch.nn.Conv1d(
                        in_channels=self.config.hidden_size,
                        out_channels=self.config.hidden_size,
                        bias=self.config.use_conv_bias,
                        kernel_size=self.config.conv_attention_kernel_size,
                        groups=self.config.num_attention_heads,
                        padding=self.config.conv_attention_kernel_size - 1,
                        device=torch.cuda.current_device(),
                        dtype=config.params_dtype,
                    )

                # 初始化权重
                if self.config.input_conv_init is not None:
                    if self.config.input_conv_type == "multi_head_gated":
                        # 多头门控卷积的初始化在类内部已经处理
                        pass
                    else:
                        torch.nn.init.uniform_(self.conv1d.weight, -self.config.input_conv_init, self.config.input_conv_init)

        else:
            self.conv1d = None







                # Convolution for attention input.
        if self.conv1d:
            # if causal_conv1d_fn is None:
            hidden_states = self.conv1d(hidden_states.permute(1, 2, 0))[:, :, :-(self.config.conv_attention_kernel_size - 1)].permute(2, 0, 1).contiguous()
            # print("### conv1d output: {}\n".format(hidden_states))

->

        # Convolution for attention input.
        if self.conv1d:
            if self.config.input_conv_type == "multi_head_gated":
                # 多头门控卷积已经处理了因果卷积的padding，直接使用输出
                hidden_states = self.conv1d(hidden_states.permute(1, 2, 0)).permute(2, 0, 1).contiguous()
            else:
                # 标准卷积需要手动处理因果卷积的padding
                hidden_states = self.conv1d(hidden_states.permute(1, 2, 0))[:, :, :-(self.config.conv_attention_kernel_size - 1)].permute(2, 0, 1).contiguous()
            # print("### conv1d output: {}\n".format(hidden_states))







        


        # Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

from contextlib import nullcontext
from dataclasses import dataclass
from typing import List, Optional, Union

import torch
from torch import Tensor
from einops import repeat, rearrange
import torch.nn as nn
import torch.nn.init as init
import math

from megatron.core import InferenceParams, parallel_state, tensor_parallel
from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.dist_checkpointing.utils import replace_prefix_for_sharding
from megatron.core.fusions.fused_layer_norm import FusedLayerNorm
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import BaseTransformerLayer, TransformerLayer, TransformerLayerSubmodules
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


# ====== 门控卷积类定义 ======
class GatedConv1d(nn.Module):
    """门控卷积：使用门控机制动态控制卷积的输出"""
    
    def __init__(self, in_channels, out_channels, kernel_size, padding=0, bias=True):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding, bias=bias)
        self.gate_conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding, bias=bias)
        
        # 初始化
        nn.init.kaiming_uniform_(self.conv.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.gate_conv.weight, a=math.sqrt(5))
        if bias:
            nn.init.zeros_(self.conv.bias)
            nn.init.zeros_(self.gate_conv.bias)
    
    def forward(self, x):
        conv_out = self.conv(x)
        gate = torch.sigmoid(self.gate_conv(x))
        return conv_out * gate


class ContextAwareGatedConv1d(nn.Module):
    """上下文感知门控卷积：根据输入上下文动态调整门控"""
    
    def __init__(self, in_channels, out_channels, kernel_size, padding=0, bias=True):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding, bias=bias)
        self.gate_conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding, bias=bias)
        
        # 上下文分析网络
        self.context_analyzer = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),  # 全局平均池化
            nn.Linear(in_channels, in_channels // 4),
            nn.ReLU(),
            nn.Linear(in_channels // 4, out_channels),
            nn.Sigmoid()
        )
        
        # 初始化
        nn.init.kaiming_uniform_(self.conv.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.gate_conv.weight, a=math.sqrt(5))
        if bias:
            nn.init.zeros_(self.conv.bias)
            nn.init.zeros_(self.gate_conv.bias)
    
    def forward(self, x):
        conv_out = self.conv(x)
        gate_conv_out = self.gate_conv(x)
        
        # 基于上下文生成门控权重
        context_gate = self.context_analyzer(x.transpose(1, 2)).transpose(1, 2)
        
        # 结合局部门控和全局上下文门控
        local_gate = torch.sigmoid(gate_conv_out)
        final_gate = local_gate * context_gate
        
        return conv_out * final_gate


class MultiHeadGatedConv1d(nn.Module):
    """多头门控卷积：使用多个门控头捕获不同的特征模式"""
    
    def __init__(self, in_channels, out_channels, kernel_size, num_heads=4, padding=0, bias=True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = out_channels // num_heads
        assert out_channels % num_heads == 0, "out_channels must be divisible by num_heads"
        
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding, bias=bias)
        
        # 多个门控头
        self.gate_heads = nn.ModuleList([
            nn.Conv1d(in_channels, self.head_dim, kernel_size, padding, bias=bias)
            for _ in range(num_heads)
        ])
        
        # 门控融合层
        self.gate_fusion = nn.Linear(num_heads, 1)
        
        # 初始化
        nn.init.kaiming_uniform_(self.conv.weight, a=math.sqrt(5))
        for gate_head in self.gate_heads:
            nn.init.kaiming_uniform_(gate_head.weight, a=math.sqrt(5))
            if bias:
                nn.init.zeros_(gate_head.bias)
    
    def forward(self, x):
        conv_out = self.conv(x)
        
        # 计算多个门控头
        gate_outputs = []
        for gate_head in self.gate_heads:
            gate_out = torch.sigmoid(gate_head(x))  # [B, head_dim, L]
            gate_outputs.append(gate_out)
        
        # 融合多个门控头
        gates = torch.stack(gate_outputs, dim=-1)  # [B, head_dim, L, num_heads]
        gates = gates.transpose(1, 2)  # [B, L, head_dim, num_heads]
        gates = gates.reshape(-1, self.num_heads)  # [B*L*head_dim, num_heads]
        
        fused_gates = torch.sigmoid(self.gate_fusion(gates))  # [B*L*head_dim, 1]
        fused_gates = fused_gates.reshape(x.size(0), x.size(2), self.head_dim)  # [B, L, head_dim]
        fused_gates = fused_gates.transpose(1, 2)  # [B, head_dim, L]
        
        # 扩展到完整输出维度
        final_gates = fused_gates.repeat(1, self.num_heads, 1)  # [B, out_channels, L]
        
        return conv_out * final_gates


class AdaptiveGatedConv1d(nn.Module):
    """自适应门控卷积：根据输入统计特性自适应调整门控"""
    
    def __init__(self, in_channels, out_channels, kernel_size, padding=0, bias=True):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding, bias=bias)
        self.gate_conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding, bias=bias)
        
        # 自适应参数生成网络
        self.adaptive_net = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Linear(in_channels, in_channels // 2),
            nn.ReLU(),
            nn.Linear(in_channels // 2, 3),  # 生成3个自适应参数
            nn.Tanh()
        )
        
        # 初始化
        nn.init.kaiming_uniform_(self.conv.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.gate_conv.weight, a=math.sqrt(5))
        if bias:
            nn.init.zeros_(self.conv.bias)
            nn.init.zeros_(self.gate_conv.bias)
    
    def forward(self, x):
        conv_out = self.conv(x)
        gate_conv_out = self.gate_conv(x)
        
        # 生成自适应参数
        adaptive_params = self.adaptive_net(x.transpose(1, 2))  # [B, 3]
        alpha, beta, gamma = adaptive_params.split(1, dim=-1)  # 每个都是 [B, 1]
        
        # 自适应门控函数
        gate = torch.sigmoid(alpha * gate_conv_out + beta) * gamma
        
        return conv_out * gate
# ====== 门控卷积类定义结束 ======





    parscale_use_conv: bool = False
    """Whether to use conv in ParScale."""

    parscale_gate_conv_type: str = "none"
    """Type of gated convolution to use in ParScale. Options: 'none', 'simple', 'context_aware', 'multi_head', 'adaptive'."""

    parscale_gate_conv_heads: int = 4
    """Number of heads for multi-head gated convolution in ParScale."""




    

        # ====== ParScale 输入扩展 ======
        self.parscale_n = getattr(self.config, "parscale_n", 1)
        self.parscale_convs = None
        if self.parscale_n > 1:
            h = self.config.hidden_size
            
            # 检查是否使用conv进行输入扩展
            if getattr(self.config, "parscale_use_conv", False):
                # 检查是否使用门控卷积
                parscale_gate_conv_type = getattr(self.config, "parscale_gate_conv_type", "none")
                
                if parscale_gate_conv_type == "simple":
                    # 简单门控卷积
                    self.parscale_convs = nn.ModuleList([
                        GatedConv1d(
                            in_channels=h, out_channels=h, kernel_size=k, padding=0, bias=True
                        ) for k in range(2, self.parscale_n + 1)
                    ])
                elif parscale_gate_conv_type == "context_aware":
                    # 上下文感知门控卷积
                    self.parscale_convs = nn.ModuleList([
                        ContextAwareGatedConv1d(
                            in_channels=h, out_channels=h, kernel_size=k, padding=0, bias=True
                        ) for k in range(2, self.parscale_n + 1)
                    ])
                elif parscale_gate_conv_type == "multi_head":
                    # 多头门控卷积
                    num_heads = getattr(self.config, "parscale_gate_conv_heads", 4)
                    self.parscale_convs = nn.ModuleList([
                        MultiHeadGatedConv1d(
                            in_channels=h, out_channels=h, kernel_size=k, 
                            num_heads=num_heads, padding=0, bias=True
                        ) for k in range(2, self.parscale_n + 1)
                    ])
                elif parscale_gate_conv_type == "adaptive":
                    # 自适应门控卷积
                    self.parscale_convs = nn.ModuleList([
                        AdaptiveGatedConv1d(
                            in_channels=h, out_channels=h, kernel_size=k, padding=0, bias=True
                        ) for k in range(2, self.parscale_n + 1)
                    ])
                else:
                    # 原始普通卷积
                    self.parscale_convs = nn.ModuleList([
                        nn.Conv1d(
                            in_channels=h, out_channels=h, kernel_size=k, padding=0, bias=True
                        ) for k in range(2, self.parscale_n + 1)
                    ])
                    for conv in self.parscale_convs:
                        nn.init.kaiming_uniform_(conv.weight, a=math.sqrt(5))
                        if conv.bias is not None:
                            nn.init.zeros_(conv.bias)


                            ====== ParScale 输出聚合 ======
    if getattr(self.config, "parscale_n", 1) &gt; 1:
        n_parscale = self.config.parscale_n
        h = self.config.hidden_size
        s, nb, _ = hidden_states.shape
        b = nb // n_parscale
        # [s, n_parscale*b, h] -&gt; [s, b, n_parscale, h]
        hidden_states = hidden_states.view(s, b, n_parscale, h)
        # 动态加权
        if not hasattr(self, "parscale_aggregate_layer"):
            self.parscale_aggregate_layer = torch.nn.Sequential(
                torch.nn.Linear(n_parscale * h, h),
                torch.nn.SiLU(),
                torch.nn.Linear(h, n_parscale)
            ).to(hidden_states.device, dtype=hidden_states.dtype)
        # [s, b, n_parscale, h] -&gt; [s, b, n_parscale*h]
        hs_flat = hidden_states.reshape(s, b, n_parscale * h)
        attn = torch.softmax(self.parscale_aggregate_layer(hs_flat), dim=-1)  # [s, b, n_parscale]
        attn = attn.unsqueeze(-1)  # [s, b, n_parscale, 1]
        if getattr(self.config, "parscale_attn_smooth", 0.0) != 0.0:
            attn = attn * (1 - self.config.parscale_attn_smooth) + (self.config.parscale_attn_smooth / n_parscale)
        # 加权求和
        hidden_states = (hidden_states * attn).sum(dim=2)  # [s, b, h]       
         # ====== ParScale 输入扩展 ======
    if getattr(self.config, "parscale_n", 1) &gt; 1:
        n_parscale = self.config.parscale_n
        s, b, h = hidden_states.shape
        outs = [hidden_states]  # 第一份原始
        for conv in self.parscale_convs:
            k = conv.kernel_size[0]
            x = hidden_states.permute(1, 2, 0)  # [b, h, s]
            x_padded = torch.nn.functional.pad(x, (k-1, 0))  # 右侧padding k-1
            y = conv(x_padded)  # [b, h, s]
            y = y.permute(2, 0, 1)  # [s, b, h]
            outs.append(y)
        hidden_states = torch.cat(outs, dim=1)  # [s, n*b, h]
        # attention_mask/context 同步扩展
        if attention_mask is not None:
            attention_mask = repeat(attention_mask, "a b s1 s2 -&gt; a (n_parscale b) s1 s2", n_parscale=n_parscale)
        if context is not None:
            context = torch.cat([context] * n_parscale, dim=1)
        if context_mask is not None:
            context_mask = repeat(context_mask, "a b s1 s2 -&gt; a (n_parscale b) s1 s2", n_parscale=n_parscale)
    # ====== ParScale 输入扩展结束 ======
    # ====== ParScale 输入扩展 ======
    self.parscale_n = getattr(self.config, "parscale_n", 1)
    self.parscale_convs = None
    if self.parscale_n &gt; 1:
        h = self.config.hidden_size
        self.parscale_convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=h, out_channels=h, kernel_size=k, padding=0, bias=True
            ) for k in range(2, self.parscale_n + 1)
        ])
        for conv in self.parscale_convs:
            nn.init.kaiming_uniform_(conv.weight, a=math.sqrt(5))
            if conv.bias is not None:
                nn.init.zeros_(conv.bias)
    # ====== ParScale 输入扩展结束 ======
    # ====== ParScale 输出聚合结束 ======