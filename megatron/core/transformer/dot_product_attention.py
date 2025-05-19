import math
from typing import Optional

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

### todo: 带有层数的指数深度放缩 +  dyt norm



import math
from typing import Optional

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



# class GradientMonitor:
#     """梯度监控器"""
#     def __init__(self, name, threshold=3.0, window_size=1000):
#         self.name = name
#         self.threshold = threshold
#         self.window_size = window_size
#         self.grad_history = []
#         self.max_grad = 0.0
#         self.min_grad = float('inf')
#         self.mean_grad = 0.0
#         self.std_grad = 0.0
#         self.nan_count = 0
#         self.inf_count = 0
#         self.large_grad_count = 0
        
#     def __call__(self, grad):
#         if grad is None:
#             return
            
#         # 计算梯度统计信息
#         grad_norm = grad.norm().item()
        
#         # 更新统计信息
#         self.grad_history.append(grad_norm)
#         if len(self.grad_history) > self.window_size:
#             self.grad_history.pop(0)
            
#         self.max_grad = max(self.max_grad, grad_norm)
#         self.min_grad = min(self.min_grad, grad_norm)
#         self.mean_grad = sum(self.grad_history) / len(self.grad_history)
#         self.std_grad = torch.tensor(self.grad_history).std().item()
        
#         # 检查异常
#         if torch.isnan(grad).any():
#             self.nan_count += 1
#             print(f"[{self.name}] 检测到NaN梯度! 位置: {self._get_tensor_info(grad)}")
            
#         if torch.isinf(grad).any():
#             self.inf_count += 1
#             print(f"[{self.name}] 检测到Inf梯度! 位置: {self._get_tensor_info(grad)}")
            
#         if grad_norm > self.threshold:
#             self.large_grad_count += 1
#             print(
#                 f"[{self.name}] 检测到大梯度! "
#                 f"范数: {grad_norm:.4f}, "
#                 f"阈值: {self.threshold:.4f}, "
#                 f"位置: {self._get_tensor_info(grad)}"
#             )

#     def _get_tensor_info(self, tensor):
#         """获取张量的详细信息"""
#         return {
#             'shape': tensor.shape,
#             'dtype': tensor.dtype,
#             'device': tensor.device,
#             'requires_grad': tensor.requires_grad,
#             'is_leaf': tensor.is_leaf
#         }
        
#     def _print_stats(self):
#         """打印统计信息"""
#         print(
#             f"\n[{self.name}] 梯度统计信息:\n"
#             f"  最大梯度: {self.max_grad:.4f}\n"
#             f"  最小梯度: {self.min_grad:.4f}\n"
#             f"  平均梯度: {self.mean_grad:.4f}\n"
#             f"  梯度标准差: {self.std_grad:.4f}\n"
#             f"  NaN次数: {self.nan_count}\n"
#             f"  Inf次数: {self.inf_count}\n"
#             f"  大梯度次数: {self.large_grad_count}\n"
#         )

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
        self.dyn_w_proj = None
        self.device = device
        self.dtype = dtype
        self.initialized = False
        self.score_norm = RMSNormNoScale(dim=(-2, -1), dtype=dtype).to(device)
        # 添加梯度监控器
        self.grad_monitors = {}
        


    # def _register_grad_hooks(self):
    #     """注册梯度监控hook"""
    #     # 监控动态权重投影的梯度
    #     if hasattr(self, 'dyn_w_proj_q'):
    #         for name, param in self.dyn_w_proj_q.named_parameters():
    #             if param.requires_grad:
    #                 monitor = GradientMonitor(f"dyn_w_proj.{name}")
    #                 param.register_hook(monitor)
    #                 self.grad_monitors[f"dyn_w_proj.{name}"] = monitor
                    
    #     # 监控RMSNorm的梯度
    #     if hasattr(self, 'rms_norm'):
    #         for name, param in self.rms_norm.named_parameters():
    #             if param.requires_grad:
    #                 monitor = GradientMonitor(f"rms_norm.{name}")
    #                 param.register_hook(monitor)
    #                 self.grad_monitors[f"rms_norm.{name}"] = monitor
                    
    def initialize_dyn_w_proj(self, query, sq, sk):
        if not self.initialized:
            device = torch.cuda.current_device() if torch.cuda.is_available() else 'cpu'
        
            dtype = torch.bfloat16 if self.config.bf16 else torch.float16 if self.config.fp16 else torch.float32
   
            self.num_query_groups_per_partition = divide(self.config.num_query_groups, parallel_state.get_tensor_model_parallel_world_size())
            self.num_attention_heads_per_partition = divide(self.config.num_attention_heads, parallel_state.get_tensor_model_parallel_world_size())
            dynamic_squeeze_ratio = self.num_attention_heads_per_partition // self.num_query_groups_per_partition // 4
            if dynamic_squeeze_ratio ==0:
                dynamic_squeeze_ratio=1
            dynamic_w_hidden_dim = self.num_attention_heads_per_partition * 4
            self.dyn_w_proj_q = DynamicWeightProjection(
                    config=self.config,
                    num_groups=self.num_query_groups_per_partition,
                    query_input_dim=query.size(-1),
                    num_heads=query.size(2),
                    dynamic_squeeze_ratio=dynamic_squeeze_ratio,
                    dynamic_w_hidden_dim=dynamic_w_hidden_dim,
                    dtype=dtype
                ).to(device)
            # Initialize RMSNorm for attention scores
            self.pre_rms_norm = RMSNormNoScale(dim=(-2, -1), dtype=dtype).to(device)
            self.post_rms_norm = RMSNormNoScale(dim=(-2, -1), dtype=dtype).to(device)
            # 初始化后注册梯度hook
            #self._register_grad_hooks()
            self.initialized = True

    
 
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

        # expand the key and value [sk, b, ng, hn] -> [sk, b, np, hn]
        # This is a noop for normal attention where ng == np. When using group query attention this
        # creates a view that has the keys and values virtually repeated along their dimension to
        # match the number of queries.

        # attn_mask_type is not used.

        self.initialize_dyn_w_proj(query, query.size(0), key.size(0))
        if self.num_attention_heads_per_partition // self.num_query_groups_per_partition > 1:

            key = key.repeat_interleave(
                self.num_attention_heads_per_partition // self.num_query_groups_per_partition, dim=2
            )

            value = value.repeat_interleave(
                self.num_attention_heads_per_partition // self.num_query_groups_per_partition, dim=2
            )

        # [b, np, sq, sk]
        output_size = (query.size(1), query.size(2), query.size(0), key.size(0))

        # [sq, b, np, hn] -> [sq, b * np, hn]
        # This will be a simple view when doing normal attention, but in group query attention
        # the key and value tensors are repeated to match the queries so you can't use
        # simple strides to extract the queries.
        
        # [seq_len, batch, heads, dim]
        
        pre_qw1, pre_qw2,  pre_qdd , post_qw1, post_qw2,  post_qdd, pre_kw1, pre_kw2,  pre_kdd , post_kw1, post_kw2,  post_kdd = self.dyn_w_proj_q(query)
       
       
        
        #query = query.reshape(output_size[2], output_size[0] * output_size[1], -1)
        #print("query vec1:",query.shape)
        # [sk, b, np, hn] -> [sk, b * np, hn]
        #key = key.view(output_size[3], output_size[0] * output_size[1], -1)
        query = query.reshape(output_size[2], output_size[0] * output_size[1], -1)
        # key的原始形状为 [sk, b, np, hn]
        key = key.view(output_size[3], output_size[0] * output_size[1], -1)


        # preallocting input tensor: [b * np, sq, sk]
        matmul_input_buffer = parallel_state.get_global_memory_buffer().get_tensor(
            (output_size[0] * output_size[1], output_size[2], output_size[3]), query.dtype, "mpu"
        )

        # Raw attention scores. [b * np, sq, sk]


        matmul_result = torch.baddbmm(
            matmul_input_buffer,
            query.transpose(0, 1),  # [b * np, sq, hn]
            key.transpose(0, 1).transpose(1, 2),  # [b * np, hn, sk]
            beta=0.0,
            alpha=self.softmax_scale,
        )

        # Get dynamic weight projection args (returns tuples of tensors for pre/post processing)
 
        # Change view to [b, np, sq, sk] for cross-head projection
        #attention_scores = matmul_result.view(*output_size)  # [b, np, sq, sk]
        
        # Apply pre-projection dynamic weights if provided
        # pre_dw_args contains tensors shaped for [b, np, sq, sk] input
        
        attention_scores = matmul_result.view(*output_size)
        attention_scores = self.score_norm(attention_scores)
        attention_scores = self._apply_dynamic_weights_matrix_corrected(attention_scores, pre_qw1, pre_qw2, pre_qdd, pre_kw1, pre_kw2, pre_kdd )
        attention_scores = self.pre_rms_norm(attention_scores)
        # Apply attention mask and softmax
        attention_probs = self.scale_mask_softmax(attention_scores, attention_mask)
        attention_probs = self._apply_dynamic_weights_matrix_corrected(attention_probs, post_qw1, post_qw2, post_qdd, post_kw1, post_kw2, post_kdd )
        attention_probs = self.post_rms_norm(attention_probs)
        # Apply post-projection dynamic weights if provided
        # post_dw_args contains tensors shaped for [b, np, sq, sk] input
        

        # ===========================
        # Attention probs and dropout
        # ===========================

        # attention scores and attention mask [b, np, sq, sk]


        # This is actually dropping out entire tokens to attend to, which might
        # seem a bit unusual, but is taken from the original Transformer paper.

        if not self.config.sequence_parallel:
            with tensor_parallel.get_cuda_rng_tracker().fork():
                attention_probs = self.attention_dropout(attention_scores)
        else:
            attention_probs = self.attention_dropout(attention_scores)

        #attention_probs = _apply_dynamic_weights(attention_probs, post_qw1 ,post_qw2, post_qdd, post_kw1, post_kw2, post_kdd)

        # =========================
        # Context layer. [sq, b, hp]
        # =========================

        # value -> context layer.
        # [sk, b, np, hn] --> [b, np, sq, hn]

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

        # [b, np, sq, hn] --> [sq, b, np, hn]
        context = context.permute(2, 0, 1, 3).contiguous()

        # [sq, b, np, hn] --> [sq, b, hp]
        new_context_shape = context.size()[:-2] + (self.hidden_size_per_partition,)
        context = context.view(*new_context_shape)

        return context

       
    def _apply_dynamic_weights_matrix_corrected(self, x, qw1, qw2, qdd, kw1, kw2, kdd):
        """
        v7
        输入形状:
            x: [B, N, T, S] (N=注意力头数)
            qw1/qw2: [B, T, N, K] 
            kw1/kw2: [B, T, N, K]
            qdd: [B, T, N]
            kdd: [B, T, N]
        输出形状: [B, N, T, S]
        """
        B, N, T, S = x.shape
        K = qw1.shape[-1]

        # ====== Q路径向量化 ======
        # 权重重塑 [B, T, N, K] -> [B, N, K, T]
        qw1 = qw1.permute(0, 2, 3, 1).reshape(B*N, K, T)  # [B*N, K, T]
        qw2 = qw2.permute(0, 2, 3, 1).reshape(B*N, K, T)  # [B*N, K, T]
        
        # 输入处理 [B, N, T, S] -> [B*N, T, S]
        x_q = x.permute(0, 1, 2, 3).reshape(B*N, T, S)
        
        #  [B*N, K, T] x [B*N, T, S] -> [B*N, K, S]
        q_term = torch.bmm(qw1, x_q)  
        
        #  [B*N, K, S] * [B*N, K, T] -> sum over K
        q_out = torch.bmm(qw2.transpose(1,2), q_term).view(B, N, T, S)  # [B, N, T, S]

        # ====== K路径向量化 ======
        # 插值处理（保持头独立性）
        # kw1 b t n k 
        # 权重重塑 [B, S/T, N, K] -> [B, N, K, T]
        kw1 = kw1.permute(0, 2, 3, 1).reshape(B*N, K, T)  # [B*N, K, T]
        kw2 = kw2.permute(0, 2, 3, 1).reshape(B*N, K, T)
        if S != T:
            kw1 = F.interpolate(
                kw1,  # [B N, K, S]
                size=S, 
                mode="linear", 
                align_corners=False
            )
            kw2 = F.interpolate(
                kw2, 
                size=S, 
                mode="linear", 
                align_corners=False
            ) 

        
        # 输入处理 [B, N, S, T] -> [B*N, S, T]
        x_k = x.permute(0, 1, 3, 2).reshape(B*N, S, T)
        
        # 矩阵乘法 [B*N, K, S] x [B*N, T, S] -> [B*N, K, T]
        k_term = torch.bmm(kw1, x_k)  # 自动包含x
        
        # 权重应用与聚合 kww B*N K S, 
        k_out = torch.bmm(kw2.transpose(1,2), k_term).view(B, N, T, S)

        # ====== DD项处理 ======
        qdd = qdd.permute(0, 2, 1).unsqueeze(-1)  # [B, N, T, 1]
        qdd_out = qdd * x
        kdd = kdd.transpose(-2, -1)  # [B, N, T]
        
        if S != T:
            kdd = F.interpolate(
                kdd, 
                size=S, 
                mode="linear", 
                align_corners=False
            )
        kdd = kdd.unsqueeze(-2)   # [B, N 1 S】
        kdd_out = x * kdd
        
        # ====== 最终合并 ======
        output = (
            x +
            q_out + k_out +  
            qdd_out + kdd_out
        )

        

        #output = AdaptiveGradClipGate.apply(output, 1.0)
        return output


class DynamicWeightProjection(nn.Module):
    """Efficient dynamic weight projection with 4D query support."""

    def __init__(self, config, num_heads, num_groups, query_input_dim, 
                 dynamic_squeeze_ratio, dynamic_w_hidden_dim, dtype, seq_k_dim = None):
        super().__init__()
        self.config = config
        self.num_heads = num_heads
        self.num_groups = num_groups
        self.query_input_dim = query_input_dim
        self.dynamic_squeeze_ratio = max(dynamic_squeeze_ratio, 1)
        self.dynamic_w_hidden_dim = dynamic_w_hidden_dim
        self.dtype = dtype

 

        self.dw_hidden_activation = nn.GELU()
        self.dd_activation = nn.Tanh()
        self.dw1_norm = RMSNormNoScale(dim=-1, dtype = dtype)
        self.dd_norm = RMSNormNoScale(dim=-1, dtype = dtype)
        self.x_norm = RMSNormNoScale(dim=-1, dtype = dtype)
        self.hidden_norm = nn.RMSNorm(normalized_shape=dynamic_w_hidden_dim, dtype=dtype) 
        

        self.num_heads_per_group = self.num_heads // self.num_groups
        self.dynamic_hidden_dim = max(self.num_heads_per_group // self.dynamic_squeeze_ratio, 2)


        self.dw1 = nn.Parameter(torch.empty(
            self.query_input_dim, self.num_groups, 4, self.dynamic_w_hidden_dim,
            dtype=dtype
        ))
        self.qkw = nn.Parameter(torch.empty(
            self.num_groups, 4, self.dynamic_w_hidden_dim, 2 * self.dynamic_hidden_dim,
            dtype=dtype
        ))

        self.dd_w = nn.Parameter(torch.empty(
            self.query_input_dim, self.num_groups, 4 * self.num_heads_per_group,
            dtype=dtype
        ))

        # 添加梯度监控器
        self.grad_monitors = {}
        

        self._init_parameters()




    def _init_parameters(self):
        """Xavier-style initialization with proper scaling."""
        with torch.no_grad():
            # # ================== v3 初始化 ==================
            # # 正交初始化 + GELU适配缩放
            gelu_gain = math.sqrt(2.0) * 0.887  # GELU激活函数的增益系数
            for g in range(self.num_groups):
                for i in range(4):
                    sub = self.dw1[:, g, i, :]
                    sub_float = sub.float()
                    nn.init.xavier_normal_(sub_float, gain=gelu_gain)
                    sub_float *= math.sqrt(3.0 / self.query_input_dim)  # 修正方差缩放
                    sub.copy_(sub_float.to(sub.dtype))

            # # ================== QKW 初始化 ==================
            # # 分块正交初始化 + 输出维度适配
            for g in range(self.num_groups):
                for i in range(4):
                    sub = self.qkw[g, i, :, :]
                    sub_float = sub.float()
                    # 正交初始化
                    nn.init.orthogonal_(sub_float)
                    # 计算输入和输出维度
                    fan_in = self.dynamic_w_hidden_dim
                    fan_out = 2 * self.dynamic_hidden_dim
                    # 自适应缩放
                    sub_float *= math.sqrt(2.0 / (fan_in + fan_out))
                    sub.copy_(sub_float.to(sub.dtype))

            # # ================== DD_w 初始化 ==================
            # Kaiming初始化 + Tanh适配
            dd_w_float = self.dd_w.float()
            nn.init.kaiming_normal_(
                dd_w_float,
                mode='fan_in',
                nonlinearity='tanh'
            )
            dd_w_float *= 0.1 / dd_w_float.std()

            self.dd_w.copy_(dd_w_float.to(self.dd_w.dtype))



    def forward(self, x: torch.Tensor, seq_k_dim = None) -> tuple:

        x = self.x_norm(x)
        s, b, h, d = x.shape
        g = self.num_groups
        nhg = self.num_heads_per_group  # h = g * nhg
        

        x_group = x.view(s, b, g, nhg, d)
        

        hidden = torch.einsum('sbgnd,dgfc->sbgncf', x_group, self.dw1)
        assert hidden.shape == (s, b, g, nhg, self.dynamic_w_hidden_dim, 4), \
             f"隐层形状错误: {hidden.shape} vs {(s, b, g, nhg, self.dynamic_w_hidden_dim, 4)}"


        hidden = self.dw_hidden_activation(hidden).reshape(s, b, -1, self.dynamic_w_hidden_dim, 4)
        
        hidden = hidden.permute(0, 1, 2, 4, 3)  # 将dynamic_w_hidden_dim移到最后
        hidden = self.hidden_norm(hidden)
        hidden = hidden.permute(0, 1, 2, 4, 3)  # 恢复原始维度顺序

        w = torch.einsum('sbhcf,gfck->sbhfk', hidden, self.qkw)
        w = w.view(s, b, h, 4, 2, self.dynamic_hidden_dim)  # h = g*nhg
        #w = AdaptiveGradClipGate.apply(w, 4.0)
        w1 = self.dw1_norm(w[..., 0, :])  # [s,b,h,4,dh]
        w2 = w[..., 1, :]  # [s,b,h,4,dh]

        def decompose_weights(w_tensor: torch.Tensor) -> tuple:
            """分解权重为4个分量 (pre_qw, post_qw, pre_kw, post_kw)"""
            w_perm = w_tensor.permute(1, 0, 2, 3, 4)  # [b,s,h,4,dh]
            return w_perm.unbind(3)  # 返回2个分量 [b,s,h,dh] each

        pre_qw1, post_qw1, pre_kw1, post_kw1 = decompose_weights(w1)
        pre_qw2, post_qw2, pre_kw2, post_kw2 = decompose_weights(w2)


        dd = torch.einsum('sbgnd,dgk->sbgk', x_group, self.dd_w)
        assert dd.shape == (s, b, g, 4*nhg), f"DD投影错误: {dd.shape}"
        dd = self.dd_norm(dd)
        
        dd = self.dd_activation(dd).reshape(s, b, h, 4).permute(1, 0, 2, 3)  # [b,s,h,4]
        pre_qdd, post_qdd, pre_kdd, post_kdd  = dd.unbind(3)


        weights = (
            pre_qw1, pre_qw2,  pre_qdd,
            post_qw1, post_qw2,  post_qdd,
            pre_kw1, pre_kw2,  pre_kdd,
            post_kw1, post_kw2,  post_kdd
        )


        return weights




class RMSNormNoScale(nn.Module):
    """Lightweight RMS normalization without learnable scale."""
    def __init__(self, dim, dtype, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.dim = dim if isinstance(dim, (tuple, list)) else (dim,)
       
        
    def forward(self, x: Tensor) -> Tensor:
        rms = x.pow(2).mean(dim=self.dim, keepdim=True)
        return x  * torch.rsqrt(rms + self.eps) 


def unbind(ary, n, dim=0):
    return [torch.squeeze(a, dim=dim) for a in torch.split(ary, ary.shape[dim] // n, dim=dim)]



class AdaptiveGradClipGate(torch.autograd.Function):
    """自适应梯度裁剪门"""
    @staticmethod
    def forward(ctx, x, clip_value, momentum=0.9):
        ctx.clip_value = clip_value
        ctx.momentum = momentum
        if not hasattr(ctx, 'running_norm'):
            ctx.running_norm = torch.tensor(0.0, device=x.device)
        return x

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is None:
            return None, None, None
            
        # 计算梯度范数
        grad_norm = grad_output.norm()
        
        # 更新运行时梯度范数统计
        if not hasattr(ctx, 'running_norm'):
            ctx.running_norm = grad_norm.detach()
        else:
            ctx.running_norm = ctx.momentum * ctx.running_norm + (1 - ctx.momentum) * grad_norm.detach()
            
        # 应用硬性裁剪以确保稳定性
        if grad_norm > ctx.clip_value * 2.0:
            scale = ctx.clip_value / (grad_norm + 1e-6)
            print(f"[AdaptiveGrad] 硬裁剪: {grad_norm:.4f} -> {ctx.clip_value:.4f}")
            return grad_output * scale, None, None
            
        # 自适应裁剪
        adaptive_clip = ctx.clip_value * (1.0 + torch.sigmoid(ctx.running_norm - ctx.clip_value))
        scale = torch.clamp(adaptive_clip / (grad_norm + 1e-6), max=1.0)
        #print(f"[AdaptiveGrad] 裁剪: {grad_norm:.4f} -> {adaptive_clip:.4f}")
        return grad_output * scale, None, None



