import math
from typing import Optional, List, Dict, Any, Tuple
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from megatron.core import parallel_state, tensor_parallel
from megatron.core.fusions.fused_softmax import FusedScaleMaskSoftmax
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.utils import attention_mask_func
from megatron.core.utils import divide
from torch.cuda.amp import custom_fwd, autocast
import triton
import triton.language as tl
import logging
from functools import lru_cache
from megatron.core.transformer.kv_shift_kenel import fused_qdd_attn
from megatron.core.transformer.kv_shift_op import kv_shift_triton_op
from transformers.cache_utils import DynamicCache
from einops import repeat

# TODO: 带有层数的指数深度放缩 + dyt norm
# softmax capping + layer scale + 去掉postweight
class DotProductAttention(MegatronModule):
    """
    Region where selective activation recomputation is applied.
    This region is memory intensive but less compute intensive which
    makes activation checkpointing more efficient for LLMs (20B+).
    See Reducing Activation Recomputation in Large Transformer Models:
    <url id="d06uv94tr22rdsamugfg" type="url" status="parsed" title="" wc="56020">https://arxiv.org/abs/2205.05198</url>  for more details.
    We use the following notation:
    h: hidden size
    n: number of attention heads
    p: number of tensor model parallel partitions
    b: batch size
    s: sequence length
    """

    def __init__(
        self,
        config: TransformerConfig,
        layer_number: int,
        attn_mask_type: AttnMaskType,
        attention_type: str,
        attention_dropout: float = None,
        softmax_scale: float = None,
        cp_comm_type: str = None,
    ):
        super().__init__(config=config)

        self.config: TransformerConfig = config

        assert (
            self.config.context_parallel_size == 1
        ), "Context parallelism is only supported by TEDotProductAttention!"

        assert (
            self.config.window_size is None
        ), "Sliding Window Attention is only supported by TEDotProductAttention!"

        self.layer_number = max(1, layer_number)
        self.attn_mask_type = attn_mask_type
        self.attention_type = attention_type  # unused for now

        projection_size = self.config.kv_channels * self.config.num_attention_heads

        # Per attention head and per partition values.
        world_size = parallel_state.get_tensor_model_parallel_world_size()
        self.hidden_size_per_partition = divide(projection_size, world_size)
        self.hidden_size_per_attention_head = divide(projection_size, config.num_attention_heads)
        self.num_attention_heads_per_partition = divide(self.config.num_attention_heads, world_size)
        self.num_query_groups_per_partition = divide(self.config.num_query_groups, world_size)

        coeff = None
        if softmax_scale is None:
            self.softmax_scale = 1.0 / math.sqrt(self.hidden_size_per_attention_head)
        else:
            self.softmax_scale = softmax_scale

        if self.config.apply_query_key_layer_scaling:
            coeff = self.layer_number
            self.softmax_scale /= coeff

        # ====== ParScale prefix 相关 ======
        self.parscale_n = getattr(self.config, "parscale_n", 1)
        self.parscale_n_tokens = getattr(self.config, "parscale_n_tokens", 8)
        # ====== ParScale prefix 相关结束 ======

        self.scale_mask_softmax = FusedScaleMaskSoftmax(
            input_in_fp16=self.config.fp16,
            input_in_bf16=self.config.bf16,
            attn_mask_type=self.attn_mask_type,
            scaled_masked_softmax_fusion=self.config.masked_softmax_fusion,
            mask_func=attention_mask_func,
            softmax_in_fp32=self.config.attention_softmax_in_fp32,
            scale=coeff,

        )

        # Dropout. Note that for a single iteration, this layer will generate
        # different outputs on different number of parallel partitions but
        # on average it should not be partition dependent.
        self.attention_dropout = torch.nn.Dropout(
            self.config.attention_dropout if attention_dropout is None else attention_dropout
        )

        # Initialize dynamic weight projection with proper dtype

        device = torch.cuda.current_device() if torch.cuda.is_available() else 'cpu'
        dtype = torch.bfloat16 if self.config.bf16 else torch.float16 if self.config.fp16 else torch.float32

        self.num_query_groups_per_partition = divide(self.config.num_query_groups, parallel_state.get_tensor_model_parallel_world_size())
        
        dynamic_squeeze_ratio = self.num_attention_heads_per_partition // self.num_query_groups_per_partition // 4
        if dynamic_squeeze_ratio == 0:
            dynamic_squeeze_ratio = 1


        if self.config.adphead:
            self.dyn_w_proj_q = DynamicWeightProjection(
                config=self.config,
                num_groups=self.num_query_groups_per_partition,
                query_input_dim=self.hidden_size_per_attention_head,
                num_heads=self.num_attention_heads_per_partition,
                dynamic_squeeze_ratio=dynamic_squeeze_ratio,
                dynamic_w_hidden_dim=128,
                dtype=dtype
            ).to(device)
            self.alpha1 = nn.Parameter(torch.empty(1, dtype=dtype, device=device))
            self.alpha1.data.fill_(1.0)

        if self.config.kv_shift:
            self.kv_shift = kv_shift(self.num_attention_heads_per_partition, dtype).to(device)

        # Initialize ParScale prefix parameters if enabled
        if self.parscale_n &gt; 1 and getattr(self.config, "parscale_prefix", False):
            device = torch.cuda.current_device() if torch.cuda.is_available() else 'cpu'
            dtype = torch.bfloat16 if self.config.bf16 else torch.float16 if self.config.fp16 else torch.float32
            
            # Initialize prefix key and value parameters
            # Shape: [parscale_n, num_kv_heads_per_partition, parscale_n_tokens, hidden_size_per_attention_head]
            self.prefix_k = nn.Parameter(
                torch.empty(
                    self.parscale_n, 
                    self.num_attention_heads_per_partition, 
                    self.parscale_n_tokens, 
                    self.hidden_size_per_attention_head,
                    dtype=dtype,
                    device=device
                )
            )
            self.prefix_v = nn.Parameter(
                torch.empty(
                    self.parscale_n, 
                    self.num_attention_heads_per_partition, 
                    self.parscale_n_tokens, 
                    self.hidden_size_per_attention_head,
                    dtype=dtype,
                    device=device
                )
            )
            
            # Initialize prefix parameters with small random values
            with torch.no_grad():
                nn.init.normal_(self.prefix_k, mean=0.0, std=0.02)
                nn.init.normal_(self.prefix_v, mean=0.0, std=0.02)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Tensor,
        attn_mask_type: AttnMaskType = None,
        attention_bias: Tensor = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ):
        """Forward."""
        assert packed_seq_params is None, (
            "Packed sequence is not supported by DotProductAttention."
            "Please use TEDotProductAttention instead."
        )
        assert attention_bias is None, "Attention bias is not supported for DotProductAttention."

        # ===================================
        # Raw attention scores. [b, n/p, s, s]
        # ===================================

        # expand the key and value [sk, b, ng, hn] -&gt; [sk, b, np, hn]
        # This is a noop for normal attention where ng == np. When using group query attention this
        # creates a view that has the keys and values virtually repeated along their dimension to
        # match the number of queries.

        # attn_mask_type is not used.

        if self.num_attention_heads_per_partition // self.num_query_groups_per_partition &gt; 1:
            key = key.repeat_interleave(
                self.num_attention_heads_per_partition // self.num_query_groups_per_partition, dim=2
            )
            value = value.repeat_interleave(
                self.num_attention_heads_per_partition // self.num_query_groups_per_partition, dim=2
            )

        if self.config.adphead and self.layer_number % 2 == 0:
            pre_qdd = self.dyn_w_proj_q(query)[0]

        if self.config.kv_shift and self.layer_number % 2 == 0:
            key, value = self.kv_shift(key, value)

        # ====== ParScale prefix 处理 ======
        if self.parscale_n &gt; 1 and getattr(self.config, "parscale_prefix", False):
            # Get current batch size from key tensor
            _, current_batch_size, nh, hd = key.size()
            
            # self.prefix_k shape: [parscale_n, num_heads, n_tokens, head_dim]
            # 需要扩展到: [n_tokens, batch_size, num_heads, head_dim]
            
            # 首先将prefix扩展到正确的batch size
            prefix_k_expanded = self.prefix_k.unsqueeze(1).expand(
                self.parscale_n, current_batch_size // self.parscale_n, 
                nh, self.parscale_n_tokens, 
                hd
            ).reshape(
                current_batch_size, nh, 
                self.parscale_n_tokens, hd
            ).permute(2, 0, 1, 3)  # [n_tokens, batch, num_heads, head_dim]
            
            prefix_v_expanded = self.prefix_v.unsqueeze(1).expand(
                self.parscale_n, current_batch_size // self.parscale_n, 
                nh, self.parscale_n_tokens, 
                hd
            ).reshape(
                current_batch_size, nh, 
                self.parscale_n_tokens, hd
            ).permute(2, 0, 1, 3)  # [n_tokens, batch, num_heads, head_dim]
            
            # 只在非生成时（序列长度大于1）添加虚拟query tokens
            if query.size(0) != 1:
                # 在query前面添加虚拟tokens（全零）
                virtual_query = torch.zeros(
                    self.parscale_n_tokens, query.size(1), query.size(2), query.size(3),
                    dtype=query.dtype, device=query.device
                )
                query = torch.cat([virtual_query, query], dim=0)  # [n_tokens + seq_len, batch, num_heads, head_dim]
            
            # Concatenate prefix with key and value
            key = torch.cat([prefix_k_expanded, key], dim=0)  # [n_tokens + seq_len, batch, num_heads, head_dim]
            value = torch.cat([prefix_v_expanded, value], dim=0)  # [n_tokens + seq_len, batch, num_heads, head_dim]
            
            # Expand attention mask to include prefix tokens
            if attention_mask is not None:
                # attention_mask shape: [batch, num_heads, seq_len, seq_len]
                batch_size, num_heads, seq_len, _ = attention_mask.shape
                
                if query.size(0) != 1:
                    # 非生成时：新的mask shape: [batch, num_heads, seq_len + n_tokens, seq_len + n_tokens]
                    extended_mask = torch.zeros(
                        batch_size, num_heads, seq_len + self.parscale_n_tokens, seq_len + self.parscale_n_tokens,
                        dtype=attention_mask.dtype, device=attention_mask.device
                    )
                    
                    # Copy original mask to the bottom-right corner
                    extended_mask[:, :, self.parscale_n_tokens:, self.parscale_n_tokens:] = attention_mask
                    
                    # Set prefix tokens to be attended to (no masking for prefix keys)
                    # 虚拟query tokens可以attend到所有prefix keys
                    extended_mask[:, :, :self.parscale_n_tokens, :self.parscale_n_tokens] = 0.0
                    # 真实query tokens也可以attend到prefix keys
                    extended_mask[:, :, self.parscale_n_tokens:, :self.parscale_n_tokens] = 0.0
                    
                    attention_mask = extended_mask
                else:
                    # 生成时：只扩展key维度，query维度保持不变
                    # 新的mask shape: [batch, num_heads, seq_len, seq_len + n_tokens]
                    extended_mask = torch.zeros(
                        batch_size, num_heads, seq_len, seq_len + self.parscale_n_tokens,
                        dtype=attention_mask.dtype, device=attention_mask.device
                    )
                    
                    # Copy original mask to the right side
                    extended_mask[:, :, :, self.parscale_n_tokens:] = attention_mask
                    
                    # Set prefix tokens to be attended to (no masking for prefix keys)
                    extended_mask[:, :, :, :self.parscale_n_tokens] = 0.0
                    
                    attention_mask = extended_mask
        # ====== ParScale prefix 处理结束 ======

        # [b, np, sq, sk]
        output_size = (query.size(1), query.size(2), query.size(0), key.size(0))

        # [sq, b, np, hn] -&gt; [sq, b * np, hn]
        # This will be a simple view when doing normal attention, but in group query attention
        # the key and value tensors are repeated to match the queries so you can't use
        # simple strides to extract the queries.
        query = query.reshape(output_size[2], output_size[0] * output_size[1], -1)
        # # [sk, b, np, hn] -&gt; [sk, b * np, hn]
        key = key.view(output_size[3], output_size[0] * output_size[1], -1)

        # preallocting input tensor: [b * np, sq, sk]
        matmul_input_buffer = parallel_state.get_global_memory_buffer().get_tensor(
            (output_size[0] * output_size[1], output_size[2], output_size[3]), query.dtype, "mpu"
        )

        # # Raw attention scores. [b * np, sq, sk]
        matmul_result = torch.baddbmm(
            matmul_input_buffer,
            query.transpose(0, 1),  # [b * np, sq, hn]
            key.transpose(0, 1).transpose(1, 2),  # [b * np, hn, sk]
            beta=0.0,
            alpha=self.softmax_scale,
        )

        # # change view to [b, np, sq, sk]
        attention_scores = matmul_result.view(*output_size)

        if self.config.adphead and self.layer_number % 2 == 0:
            attention_scores = self.alpha1 * _apply_dynamic_weights_with_norm(attention_scores, pre_qdd) + attention_scores
        # ===========================
        # Attention probs and dropout
        # ===========================

        # attention scores and attention mask [b, np, sq, sk]
        attention_probs: Tensor = self.scale_mask_softmax(attention_scores, attention_mask)

        # This is actually dropping out entire tokens to attend to, which might
        # seem a bit unusual, but is taken from the original Transformer paper.

        if not self.config.sequence_parallel:
            with tensor_parallel.get_cuda_rng_tracker().fork():
                attention_probs = self.attention_dropout(attention_probs)
        else:
            attention_probs = self.attention_dropout(attention_probs)

        if torch.rand(1).item() &lt; 0.01: 
            print("attn mean:", attention_probs.mean().item(), "std:", attention_probs.std().item(), "min:", attention_probs.min().item(), "max:", attention_probs.max().item())

        # =========================
        # Context layer. [sq, b, hp]
        # =========================

        # value -&gt; context layer.
        # [sk, b, np, hn] --&gt; [b, np, sq, hn]

        # context layer shape: [b, np, sq, hn]
        output_size = (value.size(1), value.size(2), query.size(0), value.size(3))

        # change view [sk, b * np, hn]
        value = value.view(value.size(0), output_size[0] * output_size[1], -1)

        # change view [b * np, sq, sk]
        attention_probs = attention_probs.view(output_size[0] * output_size[1], output_size[2], -1)

        # matmul: [b * np, sq, hn]
        context = torch.bmm(attention_probs, value.transpose(0, 1))

        # change view [b, np, sq, hn]
        context = context.view(*output_size)

        # [b, np, sq, hn] --&gt; [sq, b, np, hn]
        context = context.permute(2, 0, 1, 3).contiguous()

        # ====== ParScale prefix 移除 ======
        if self.parscale_n &gt; 1 and getattr(self.config, "parscale_prefix", False):
            # Remove prefix tokens from context output
            context = context[self.parscale_n_tokens:, :, :, :]  # [seq_len, batch, num_heads, head_dim]
        # ====== ParScale prefix 移除结束 ======

        # [sq, b, np, hn] --&gt; [sq, b, hp]
        new_context_shape = context.size()[:-2] + (self.hidden_size_per_partition,)
        context = context.view(*new_context_shape)

        return context

class DynamicWeightProjection(nn.Module):
    """Efficient dynamic weight projection with 4D query support."""
    
    def __init__(self, config, num_heads, num_groups, query_input_dim, 
                 dynamic_squeeze_ratio, dynamic_w_hidden_dim, dtype, seq_k_dim = None):
        super().__init__()
        self.config = config
        self.num_heads = num_heads
        self.num_groups = num_groups
        self.query_input_dim = query_input_dim
        #self.dynamic_squeeze_ratio = max(dynamic_squeeze_ratio, 1)
        #self.dynamic_w_hidden_dim = dynamic_w_hidden_dim
        self.dtype = dtype

        #self.dw_hidden_activation = nn.GELU()
        self.dd_activation = nn.Tanh()
        #self.dw1_norm = RMSNormNoScale(dim=-1, dtype = dtype)
        self.dd_norm = RMSNormNoScale(dim=-1, dtype = dtype)

        #self.hidden_norm = nn.RMSNorm(normalized_shape=dynamic_w_hidden_dim, dtype=dtype) 

        self.num_heads_per_group = self.num_heads // self.num_groups
        #self.dynamic_hidden_dim = 2

        # self.dw1 = nn.Parameter(torch.empty(
        #     self.query_input_dim, self.num_groups, 2, self.dynamic_w_hidden_dim,
        #     dtype=dtype
        # ), requires_grad=False)
        
        # self.qkw = nn.Parameter(torch.empty(
        #     self.num_groups, 2, self.dynamic_w_hidden_dim, 2 * self.dynamic_hidden_dim,
        #     dtype=dtype
        # ), requires_grad=False)

        self.dd_w = nn.Parameter(torch.empty(
            self.query_input_dim, self.num_groups, self.num_heads_per_group,
            dtype=dtype
        ))

        self._init_parameters()

    def _init_parameters(self):
        """Xavier-style initialization with proper scaling."""
        
        # qkw_std = 0.02 / (math.sqrt(2*self.num_heads_per_group*rank) * (self.num_heads_per_group + rank))
        dd_std = 0.05 * math.sqrt(2/(self.num_heads_per_group + self.query_input_dim)) 
        # dw1_std = math.sqrt(2/(self.query_input_dim+self.dynamic_w_hidden_dim))

        with torch.no_grad():
            # self.dw1.normal_(mean=0, std=dw1_std)
            # self.qkw.normal_(mean=0, std=qkw_std)
            self.dd_w.normal_(mean=0, std=dd_std)

    def forward(self, x: torch.Tensor, seq_k_dim = None) -&gt; tuple:
        s, b, h, d = x.shape
        g = self.num_groups
        nhg = self.num_heads_per_group  # h = g * nhg

        # 确保输入张量是连续的
        x = x.contiguous()
        x_group = x.view(s, b, g, nhg, d)

        # 计算隐藏状态
        # hidden = torch.einsum('sbgnd,dgfc-&gt;sbgncf', x_group, self.dw1)
        # hidden = self.dw_hidden_activation(hidden)
        # hidden = hidden.reshape(s, b, -1, self.dynamic_w_hidden_dim, 2)

        # # 应用隐藏层归一化
        # hidden = hidden.permute(0, 1, 2, 4, 3)
        # hidden = self.hidden_norm(hidden)
        # hidden = hidden.permute(0, 1, 2, 4, 3)

        # # 计算权重
        # w = torch.einsum('sbhcf,gfck-&gt;sbhfk', hidden, self.qkw)
        # w = w.view(s, b, h, 2, 2, self.dynamic_hidden_dim)
        
        # # 确保所有参数都参与计算
        # w1 = self.dw1_norm(w[..., 0, :])
        # w2 = w[..., 1, :]

        # # 分解权重
        # w1_perm = w1.permute(1, 0, 2, 3, 4)
        # w2_perm = w2.permute(1, 0, 2, 3, 4)
        
        # pre_qw1, post_qw1 = w1_perm.unbind(3)
        # pre_qw2, post_qw2 = w2_perm.unbind(3)

        # 计算动态权重
        dd = torch.einsum('sbgnd,dgk-&gt;sbgk', x_group, self.dd_w)
        dd = self.dd_norm(dd)
        dd = self.dd_activation(dd)
        dd = dd.reshape(s, b, h, 1).permute(1, 0, 2, 3)
        
        # 确保所有参数都参与计算
        pre_qdd = dd.unbind(3)

        # 返回所有权重
        return (
            pre_qdd
        )
        

class RMSNormNoScale(nn.Module):
    """Lightweight RMS normalization without learnable scale."""
    
    def __init__(self, dim, dtype, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.dim = dim if isinstance(dim, (tuple, list)) else (dim,)
    
    def forward(self, x: Tensor) -> Tensor:
        rms = x.pow(2).mean(dim=self.dim, keepdim=True)
        return x * torch.rsqrt(rms + self.eps)

def unbind(ary, n, dim=0):
    return [torch.squeeze(a, dim=dim) for a in torch.split(ary, ary.shape[dim] // n, dim=dim)]
def _apply_dynamic_weights_with_norm(x, qdd, qw1=None, qw2=None):
    """
    Apply dynamic weights to input x
    Input shape: x [B, N, T, S]
    Output shape: [B, N, T, S]
    """
    B, N, T, S = x.shape
    
    if qw1 is not None and qw2 is not None:
        K = qw1.shape[-1]
        
        # b s h k print(qw1.shape)
        for i in range(K):
            qhidden = (x * qw1[...,i].transpose(-2,-1).unsqueeze(-1)).sum(1)  # BNTS,(BTN->BNT->BNT1)->BNTS
            qout = qhidden.unsqueeze(1) * qw2[..., i].transpose(-2,-1).unsqueeze(-1) # (BTS->B1TS),(BTN->BNT->BNT1)->BNTS
            out = x + qout

        # # DD路径
        qdd = qdd.permute(0, 2, 1).unsqueeze(-1)
        qdd_out = qdd * x
        
        # 合并结果
        out = out + qdd_out
    else:
        if isinstance(qdd, tuple):
            qdd = qdd[0] 
         
        qdd = qdd.permute(0, 2, 1).unsqueeze(-1)
        out = (qdd * x)

    return out

class kv_shift(nn.Module):
    def __init__(self, num_kv_heads, dtype):
        super().__init__()
        self.num_kv_heads = num_kv_heads
        K = torch.rand(self.num_kv_heads, 1, dtype=dtype)
        self.K = nn.Parameter(torch.cat([K, 1-K], dim=1))
        V = torch.rand(self.num_kv_heads, 1, dtype=dtype)
        self.V = nn.Parameter(torch.cat([V, 1-V], dim=1))

    def forward(self, k, v):
        k = original_custom_conv(k, self.K)
        v = original_custom_conv(v, self.V)
        return k, v

def optimized_custom_conv(U, K):
    """Optimized PyTorch implementation using conv1d, correct grouping."""
    seq_len, batch_size, num_heads, head_dim = U.shape
    kernel_size = K.shape[1]
    
    if kernel_size == 1:
        return U

    # [seq, batch, heads, dim] -> [batch*dim, heads, seq]
    U_reshaped = U.permute(1, 3, 2, 0).reshape(batch_size * head_dim, num_heads, seq_len)
    # K: [heads, kernel]
    K_weight = K[:, None, :]  # [heads, 1, kernel]

    # Apply conv1d for each (batch*dim) independently, with groups=num_heads
    V_conv = torch.nn.functional.conv1d(
        U_reshaped, K_weight, padding=kernel_size - 1, groups=num_heads
    )  # [batch*dim, heads, seq+kernel-1]

    # Remove extra padding at the end
    V_conv = V_conv[..., :seq_len]

    # [batch*dim, heads, seq] -> [batch, dim, heads, seq] -> [seq, batch, heads, dim]
    V = V_conv.reshape(batch_size, head_dim, num_heads, seq_len).permute(3, 0, 2, 1)
    return V

def original_custom_conv(U, K):
    """Original implementation using unfold."""
    U = U.transpose(0, 1)
    bs, seq, h, d = U.shape
    h, w = K.shape
    padding = (w - 1, 0)
    U_padded = torch.nn.functional.pad(U, (0, 0, 0, 0, *padding))
    U_unfolded = U_padded.unfold(1, w, 1)  # [bs, seq, h, d, w]
    
    # 修改K的扩展方式，确保维度匹配
    K_expanded = K.unsqueeze(0).unsqueeze(0)  # [1, 1, h, w]
    K_expanded = K_expanded.unsqueeze(-2)  # [1, 1, h, 1, w]
    K_expanded = K_expanded.expand(bs, seq, h, d, w)  # [bs, seq, h, d, w]

    V_unfolded = U_unfolded * K_expanded
    V = V_unfolded.sum(dim=-1)  # [bs, seq, h, d]
    V = V.transpose(0, 1)  # [seq, bs, h, d]
    return V