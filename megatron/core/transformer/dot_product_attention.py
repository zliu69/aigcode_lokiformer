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

    def initialize_dyn_w_proj(self, query):
        if not self.initialized:
            device = torch.cuda.current_device() if torch.cuda.is_available() else 'cpu'
        
            dtype = torch.bfloat16 if self.config.bf16 else torch.float16 if self.config.fp16 else torch.float32
   
            self.num_query_groups_per_partition = divide(self.config.num_query_groups, parallel_state.get_tensor_model_parallel_world_size())
            self.num_attention_heads_per_partition = divide(self.config.num_attention_heads, parallel_state.get_tensor_model_parallel_world_size())
            dynamic_squeeze_ratio = self.num_attention_heads_per_partition // self.num_query_groups_per_partition // 4
            if dynamic_squeeze_ratio ==0:
                dynamic_squeeze_ratio=1
            dynamic_w_hidden_dim = self.num_attention_heads_per_partition * 4
            self.dyn_w_proj_q = CausalDynamicProjection(
                    config=self.config,
                    num_groups=self.num_query_groups_per_partition,
                    query_input_dim=query.size(-1),
                    num_heads=query.size(2),
                    dynamic_squeeze_ratio=dynamic_squeeze_ratio,
                    dynamic_w_hidden_dim=dynamic_w_hidden_dim,
                    dtype=dtype
                ).to(device)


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

        self.initialize_dyn_w_proj(query)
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
       
       
        sk = key.size(2)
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
        attention_scores = _apply_dynamic_weights(attention_scores, pre_qw1, pre_qw2, pre_qdd, pre_kw1, pre_kw2, pre_kdd)
        # Apply attention mask and softmax
        attention_probs = self.scale_mask_softmax(attention_scores, attention_mask)
         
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
    

def _apply_dynamic_weights( x, qw1, qw2, qdd, kw1, kw2, kdd):
        """Apply dynamic projection weights to attention scores with shape checks."""
        # 输入形状验证
        B, N, T, S = x.shape  # 假设输入形状为 [batch, heads, seq_q, seq_k]
        # assert qw1.shape == (B, T, N), f"qw1形状错误: {qw1.shape} vs ({B}, {T}, {N})"
        # assert qw2.shape == (B, T, N), f"qw2形状错误: {qw2.shape} vs ({B}, {T}, {N})"
        # assert kw1.shape == (B, S, N), f"kw1形状错误: {kw1.shape} vs ({B}, {S}, {N})"
        # assert kw2.shape == (B, S, N), f"kw2形状错误: {kw2.shape} vs ({B}, {S}, {N})"
        # assert qdd.shape == (B, T, N), f"qdd形状错误: {qdd.shape} vs ({B}, {T}, {N})"
        # assert kdd.shape == (B, S, N), f"kdd形状错误: {kdd.shape} vs ({B}, {S}, {N})"

        out = x.clone()  # 保持原始输入形状
        # assert out.shape == x.shape, "输出初始化形状错误"

           # Cross-head projection using qw1, qw2, kw1, kw2
        for i in range(qw1.shape[-1]):  # Assuming 2 iterations for demonstration; adjust as needed
            # Q 路径处理
            # 步骤1: qhidden计算
            qw1_proj = qw1[..., i].transpose(-2, -1).unsqueeze(-1)  # [B, N, T, 1]
            # assert qw1_proj.shape == (B, N, T, 1), f"qw1_proj shape mismatch: {qw1_proj.shape}"
            
            qhidden = (x * qw1_proj).sum(dim=1)  # BNTS -> BTS
            # assert qhidden.shape == (B, T, S), f"qhidden shape mismatch: {qhidden.shape}"
            
            qw2_proj = qw2[..., i].transpose(-2, -1).unsqueeze(-1)  # [B, N, T, 1]
            # assert qw2_proj.shape == (B, N, T, 1), f"qw2_proj shape mismatch: {qw2_proj.shape}"
            
            qout = qhidden.unsqueeze(1) * qw2_proj  # BTS -> B1TS, BNT1 -> BNTS
            # assert qout.shape == x.shape, f"qout shape mismatch: {qout.shape}"
            
            out = out + qout
            # assert out.shape == x.shape, f"out shape mismatch after Q processing: {out.shape}"
            
            # K 路径处理
            kw1_proj = kw1[..., i].transpose(-2, -1) # [B, N, 1, T]
            kw2_proj = kw2[..., i].transpose(-2, -1) # [B, N, 1, S]
            if S != T:
                kw1_proj = F.interpolate(
                        kw1_proj, 
                        size=S, 
                        mode="linear", 
                        align_corners=False
                    )
                kw2_proj = F.interpolate(
                        kw2_proj, 
                        size=S, 
                        mode="linear", 
                        align_corners=False
                    )
            kw1_proj=kw1_proj.unsqueeze(-2)
            kw2_proj=kw2_proj.unsqueeze(-2)   # [B, N 1 s】
            #assert kw1_proj.shape == (B, N, 1, S), f"kw1_proj shape mismatch: {kw1_proj.shape}"
            
            khidden = (x * kw1_proj).sum(dim=1)  # BNTS -> BTS
            # assert khidden.shape == (B, T, S), f"khidden shape mismatch: {khidden.shape}"
            

            #assert kw2_proj.shape == (B, N, 1, S), f"kw2_proj shape mismatch: {kw2_proj.shape}"
            
            kout = khidden.unsqueeze(1) * kw2_proj  # BTS -> B1TS, BNS1 -> BNTS
            # assert kout.shape == x.shape, f"kout shape mismatch: {kout.shape}"
            
            out = out + kout
            # assert out.shape == x.shape, f"out shape mismatch after K processing: {out.shape}"
        
        # QDD 和 KDD 处理
        qdd_proj = qdd.transpose(-2, -1).unsqueeze(-1)  # [B, N, T, 1]
        # assert qdd_proj.shape == (B, N, T, 1), f"qdd_proj shape mismatch: {qdd_proj.shape}"
        
        qdout = x * qdd_proj
        # assert qdout.shape == x.shape, f"qdout shape mismatch: {qdout.shape}"
        
        out = out + qdout
        # assert out.shape == x.shape, f"out shape mismatch after QDD processing: {out.shape}"
        
        kdd_proj = kdd.transpose(-2, -1)  # [B, N, 1, S]
        #assert kdd_proj.shape == (B, N, 1, S), f"kdd_proj shape mismatch: {kdd_proj.shape}"
        if S != T:
            kdd_proj = F.interpolate(
                kdd_proj, 
                size=S, 
                mode="linear", 
                align_corners=False
            )
        kdd_proj=kdd_proj.unsqueeze(-2)   # [B, N 1 T】
        kdout = x * kdd_proj
        # assert kdout.shape == x.shape, f"kdout shape mismatch: {kdout.shape}"
        
        out = out + kdout
        # assert out.shape == x.shape, f"out shape mismatch after KDD processing: {out.shape}"
        



    #         # 添加归一化层
    # layer_norm = nn.LayerNorm(x.shape[-2:], elementwise_affine=False)
    
    # for i in range(qw1.shape[-1]):
    #     # 修改后的计算，添加缩放因子
    #     qout = qhidden.unsqueeze(1) * qw2_proj * 0.7071  # 1/sqrt(2)
    #     out = out + qout
        
    #     kout = khidden.unsqueeze(1) * kw2_proj * 0.7071
    #     out = out + kout
        
    # # 添加层归一化
    # return layer_norm(out)
        return out
       
# def _apply_dynamic_weights_matrix(x, qw1, qw2, qdd, kw1, kw2, kdd):
#     """
#     矩阵运算优化版本
#     输入形状:
#         x: [B, N, T, S]
#         qw1/qw2: [B, T, N, K] 
#         kw1/kw2: [B, S, N, K]
#         qdd: [B, T, N]
#         kdd: [B, S, N]
#     输出形状: [B, N, T, S]
#     """
#     B, N, T, S = x.shape
#     K = qw1.shape[-1]  # 投影维度

#     # ====== Q路径向量化 ======
#     # [B, T, N, K] -> [B, N, T, K]
#     qw1 = qw1.permute(0, 3, 1, 2)  # 新形状: [B, K, T, N]
#     qw2 = qw2.permute(0, 3, 1, 2)  # [B, K, T, N]
    
#     # 计算Q投影 (B*K, T, N) x (B*K, N, S) -> (B*K, T, S)
#     q_term = torch.einsum('btk,bks->btsk', 
#                          qw1.reshape(B*K, T, N),
#                          x.permute(0,2,3,1).reshape(B*K, N, S))  # [B*K, T, S]
    
#     # 应用qw2权重
#     q_term = q_term.reshape(B, K, T, S) * qw2.unsqueeze(-1)  # [B, K, T, S]
#     q_out = q_term.sum(dim=1)  # [B, T, S]

#     # ====== K路径向量化 ======
#     # 处理S≠T的插值（使用广播）
#     if S != T:
#         # 生成插值索引 (线性插值)
#         scale_factor = S / T
#         kw1 = F.interpolate(kw1, scale_factor=scale_factor, mode='linear')  # [B, S, N, K]
#         kw2 = F.interpolate(kw2, scale_factor=scale_factor, mode='linear')

#     # 转换维度 [B, S, N, K] -> [B, K, S, N]
#     kw1 = kw1.permute(0, 3, 1, 2)
#     kw2 = kw2.permute(0, 3, 1, 2)
    
#     # 计算K投影 (B*K, S, N) x (B*K, N, T) -> (B*K, S, T)
#     k_term = torch.einsum('bsk,bkn->bstk', 
#                          kw1.reshape(B*K, S, N),
#                          x.permute(0,3,2,1).reshape(B*K, N, T))  # [B*K, S, T]
    
#     # 应用kw2权重并转置
#     k_term = k_term.reshape(B, K, S, T) * kw2.unsqueeze(-1)  # [B, K, S, T]
#     k_out = k_term.sum(dim=1).permute(0, 2, 1)  # [B, T, S]

#     # ====== DD项向量化 ======
#     # QDD: [B, T, N] -> [B, N, T, 1]
#     # KDD: [B, S, N] -> [B, N, 1, S]
#     dd_term = (qdd.permute(0,2,1).unsqueeze(-1) +  # [B, N, T, 1]
#               kdd.permute(0,2,1).unsqueeze(-2))    # [B, N, 1, S]
    
#     # 合并所有项
#     output = (
#         x + 
#         0.7071 * (q_out.unsqueeze(1) + k_out.unsqueeze(1)) / math.sqrt(K) +
#         x * dd_term
#     )
#       # v6添加归一化层
        #self.layer_norm = nn.LayerNorm(x.shape[-2:], elementwise_affine=False)
            
# return output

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

 
        # Parameter initialization
        self.dw_hidden_activation = nn.SiLU()
        self.dd_activation = nn.Tanh()
        self.dw1_norm = RMSNormNoScale(dim=-1)
        self.dd_norm = RMSNormNoScale(dim=-1)
        # 修改形状定义
        self.num_heads_per_group = self.num_heads // self.num_groups
        self.dynamic_hidden_dim = max(self.num_heads_per_group // self.dynamic_squeeze_ratio, 2)

        # 参数形状调整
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


        self._init_parameters()




    def _init_parameters(self):
        """Xavier-style initialization with proper scaling."""
        with torch.no_grad():
            # # ================== v3 初始化 ==================
            # # 正交初始化 + GELU适配缩放
            # for g in range(self.num_groups):
            #     for i in range(4):
            #         sub = self.dw1[:, g, i, :]  # [query_input_dim, dynamic_w_hidden_dim]
            #         # 先转换为float32进行初始化
            #         sub_float = sub.float()
            #         nn.init.orthogonal_(sub_float)
            #         # 缩放因子考虑SiLU/GELU激活特性 (√2补偿非线性带来的方差缩减)
            #         sub_float *= math.sqrt(2.0) / math.sqrt(self.query_input_dim)
            #         # 转回原始dtype
            #         sub.copy_(sub_float.to(sub.dtype))

            # # ================== QKW 初始化 ==================
            # # 分块正交初始化 + 输出维度适配
            # for g in range(self.num_groups):
            #     for i in range(4):
            #         sub = self.qkw[g, i, :, :]  # [dynamic_w_hidden_dim, 2*dynamic_hidden_dim]
            #         # 先转换为float32进行初始化
            #         sub_float = sub.float()
            #         nn.init.orthogonal_(sub_float)
            #         sub_float *= 1.0 / math.sqrt(self.dynamic_w_hidden_dim)
            #         # 转回原始dtype
            #         sub.copy_(sub_float.to(sub.dtype))

            # # ================== DD_w 初始化 ==================
            # # Kaiming初始化 + Tanh适配
            # dd_w_float = self.dd_w.float()
            # nn.init.kaiming_normal_(
            #     dd_w_float,
            #     mode='fan_in',
            #     nonlinearity='tanh'
            # )
            # dd_w_float *= 0.1 / dd_w_float.std()
            # # 转回原始dtype
            # self.dd_w.copy_(dd_w_float.to(self.dd_w.dtype))

            rank = 2
            qkw_std = 0.02 / (math.sqrt(2*self.num_heads * rank) * (self.num_heads + rank))
            dd_std = 0.05 * math.sqrt(2/(self.num_heads + self.query_input_dim)) 
            dw1_std = math.sqrt(2/(self.query_input_dim+self.dynamic_w_hidden_dim))
            # DW1 initialization v1 版本初始化
            nn.init.normal_(self.dw1,  mean=0.0, std=dw1_std)
        
            # QKW initialization
            nn.init.normal_(self.qkw, mean=0.0, std=qkw_std)
        
            # DD initialization
            nn.init.normal_(self.dd_w, mean=0.0, std=dd_std)

    def forward(self, x: torch.Tensor, seq_k_dim = None) -> tuple:

        # 输入形状校验 [seq_len, batch, num_heads, input_dim]
        s, b, h, d = x.shape
        g = self.num_groups
        nhg = self.num_heads_per_group  # h = g * nhg
        
        # --- 动态权重生成 ---
        # [阶段1] 输入分组处理
        x_group = x.view(s, b, g, nhg, d)
        
        # [阶段2] 隐层特征计算
        hidden = torch.einsum('sbgnd,dgfc->sbgncf', x_group, self.dw1)
        assert hidden.shape == (s, b, g, nhg, self.dynamic_w_hidden_dim, 4), \
             f"隐层形状错误: {hidden.shape} vs {(s, b, g, nhg, self.dynamic_w_hidden_dim, 4)}"
        
        #hidden = GradClipGate.apply(hidden, 3.0)
        hidden = self.dw_hidden_activation(hidden).reshape(s, b, -1, self.dynamic_w_hidden_dim, 4)
        #hidden = hidden.clamp(-10,10)
        # [阶段3] 权重矩阵生成
        w = torch.einsum('sbhcf,gfck->sbhfk', hidden, self.qkw)
        w = w.view(s, b, h, 4, 2, self.dynamic_hidden_dim)  # h = g*nhg
        w1 = self.dw1_norm(w[..., 0, :])  # [s,b,h,4,dh]
        w2 = w[..., 1, :]  # [s,b,h,4,dh]

        # [阶段6] 权重分量提取
        def decompose_weights(w_tensor: torch.Tensor) -> tuple:
            """分解权重为4个分量 (pre_qw, post_qw, pre_kw, post_kw)"""
            w_perm = w_tensor.permute(1, 0, 2, 3, 4)  # [b,s,h,4,dh]
            return w_perm.unbind(3)  # 返回2个分量 [b,s,h,dh] each

        pre_qw1, post_qw1, pre_kw1, post_kw1 = decompose_weights(w1)
        pre_qw2, post_qw2, pre_kw2, post_kw2 = decompose_weights(w2)

        # [阶段7] 直接投影处理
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
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        rms = x.pow(2).mean(dim=self.dim, keepdim=True)
        return x * torch.rsqrt(rms + self.eps)


def unbind(ary, n, dim=0):
    return [torch.squeeze(a, dim=dim) for a in torch.split(ary, ary.shape[dim] // n, dim=dim)]



class GradClipGate(torch.autograd.Function):
    """自定义梯度截断门"""
    @staticmethod
    def forward(ctx, x, clip_value):
        ctx.clip_value = clip_value
        return x

    @staticmethod
    def backward(ctx, grad_output):
        grad_norm = grad_output.norm(2, dim=-1, keepdim=True)
        scale = torch.clamp(ctx.clip_value / (grad_norm + 1e-6), max=1.0)
        return grad_output * scale, None


class CausalDynamicProjection(DynamicWeightProjection):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # 关键修改1：正确设置卷积参数
        self.causal_conv = nn.Conv1d(
            in_channels=self.query_input_dim,  # 每个头的特征维度d
            out_channels=self.query_input_dim,
            kernel_size=3,
            padding=1,
            groups=self.num_heads,  # 每个头独立处理
            bias=False,
            dtype=self.dtype
        )
        

        with torch.no_grad():
            # 确保因果性：kernel_index=2对应未来时间步（padding=1时）
            self.causal_conv.weight.data[..., 2].zero_() 
            nn.init.kaiming_uniform_(self.causal_conv.weight.data[..., :2], 
                                   mode='fan_in', 
                                   nonlinearity='linear',
                                   )

    def forward(self, x: torch.Tensor):
        
        with torch.no_grad():
            self.causal_conv.weight.data[..., 2].zero_()
        # 输入形状 [s, b, h, d]
        s, b, h, d = x.shape
        
        # 关键修改3：维度重塑
        # Step1: 合并batch和head维度 [s, b, h, d] -> [s, b*h, d]
        x_merged = x.permute(0, 2, 1, 3).reshape(s, b*h, d)
        
        # Step2: 转换为卷积输入格式 [b*h, d, s]
        x_conv = x_merged.permute(1, 2, 0)  # [b*h, d, s]
        
        # Step3: 应用因果卷积
        x_causal = self.causal_conv(x_conv)  # [b*h, d, s]
        
        # Step4: 恢复原始维度
        x_out = x_causal.permute(2, 0, 1)    # [s, b*h, d]
        x_out = x_out.view(s, h, b, d)       # [s, h, b, d]
        x_out = x_out.permute(0, 2, 1, 3)    # [s, b, h, d]
        
        return super().forward(x_out)

# @triton.jit
# def _apply_dynamic_weights_kernel(
#     # 输入输出指针
#     x_ptr, out_ptr,                                   # [B, N, T, S] 输入输出张量
#     qw1_ptr, qw2_ptr, qdd_ptr,                        # 查询权重参数
#     kw1_ptr, kw2_ptr, kdd_ptr,                        # 键权重参数
#     # 形状参数
#     B, N, T, S,                                       # 输入张量维度
#     qw_dim,                                           # 动态权重维度
#     # 其他参数
#     T_orig, S_orig,                                   # 原始T和S大小，用于插值计算
#     BLOCK_SIZE_B: tl.constexpr,                       # Batch维度的块大小
#     BLOCK_SIZE_N: tl.constexpr,                       # 头部维度的块大小
#     BLOCK_SIZE_T: tl.constexpr,                       # 序列T维度的块大小
#     BLOCK_SIZE_S: tl.constexpr,                       # 序列S维度的块大小
# ):
#     """
#     使用Triton实现的动态权重投影核函数，支持S≠T的情况
    
#     参数:
#         x_ptr: 输入注意力分数矩阵指针 [B, N, T, S]
#         out_ptr: 输出结果指针 [B, N, T, S]
#         qw1_ptr, qw2_ptr, qdd_ptr: 查询相关的权重参数
#         kw1_ptr, kw2_ptr, kdd_ptr: 键相关的权重参数
#         B, N, T, S: 输入张量的形状
#         qw_dim: 动态权重的维度
#         T_orig, S_orig: 原始T和S维度，用于插值计算
#         BLOCK_SIZE_*: 各维度的计算块大小
#     """
#     # 计算当前线程处理的位置索引
#     pid_b = tl.program_id(0)  # 在Batch维度上的索引
#     pid_n = tl.program_id(1)  # 在头部维度上的索引
#     pid_t = tl.program_id(2)  # 在序列T维度上的索引
    
#     # 计算当前块中的偏移和有效元素数量
#     b_offsets = pid_b * BLOCK_SIZE_B + tl.arange(0, BLOCK_SIZE_B)
#     n_offsets = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
#     t_offsets = pid_t * BLOCK_SIZE_T + tl.arange(0, BLOCK_SIZE_T)
    
#     # 创建掩码，用于处理边界情况
#     b_mask = b_offsets < B
#     n_mask = n_offsets < N
#     t_mask = t_offsets < T
    
#     # 组合掩码
#     mask_bnt = b_mask[:, None, None] & n_mask[None, :, None] & t_mask[None, None, :]
    
#     # 循环处理S维度，按块处理以减少内存压力
#     for s_start in range(0, S, BLOCK_SIZE_S):
#         # 当前块中S维度的偏移和掩码
#         s_offsets = s_start + tl.arange(0, BLOCK_SIZE_S)
#         s_mask = s_offsets < S
        
#         # 完整的4D掩码
#         mask_bnts = mask_bnt[:, :, :, None] & s_mask[None, None, None, :]
        
#         # 加载输入x的当前块 [BLOCK_B, BLOCK_N, BLOCK_T, BLOCK_S]
#         x_block_ptrs = x_ptr + (b_offsets[:, None, None, None] * N * T * S + 
#                               n_offsets[None, :, None, None] * T * S + 
#                               t_offsets[None, None, :, None] * S + 
#                               s_offsets[None, None, None, :])
#         x_block = tl.load(x_block_ptrs, mask=mask_bnts, other=0.0)
        
#         # 创建输出块，初始化为输入的副本
#         out_block = tl.zeros_like(x_block)
#         out_block = out_block + x_block
        
#         # 处理动态权重 - 在投影维度上循环
#         for i in range(qw_dim):
#             # ====== Q路径处理 ======
#             # 加载qw1投影权重 [B, N, T]
#             qw1_block_ptrs = qw1_ptr + (b_offsets[:, None, None] * T * N + 
#                                       t_offsets[None, None, :] * N + 
#                                       n_offsets[None, :, None]) * qw_dim + i
#             qw1_block = tl.load(qw1_block_ptrs, mask=mask_bnt, other=0.0)
#             qw1_block = qw1_block.reshape(BLOCK_SIZE_B, BLOCK_SIZE_N, BLOCK_SIZE_T, 1)
            
#             # 计算qhidden，汇总头部维度 [B, T, S]
#             qhidden = tl.sum(x_block * qw1_block, axis=1)
            
#             # 加载qw2投影权重 [B, N, T]
#             qw2_block_ptrs = qw2_ptr + (b_offsets[:, None, None] * T * N + 
#                                       t_offsets[None, None, :] * N + 
#                                       n_offsets[None, :, None]) * qw_dim + i
#             qw2_block = tl.load(qw2_block_ptrs, mask=mask_bnt, other=0.0)
#             qw2_block = qw2_block.reshape(BLOCK_SIZE_B, BLOCK_SIZE_N, BLOCK_SIZE_T, 1)
            
#             # 计算并累加qout
#             qout = qhidden[:, None, :, :] * qw2_block
#             out_block = out_block + qout
            
#             # ====== K路径处理 ======
#             # 注意：这里需要处理T≠S的情况
#             # 我们在triton kernel中模拟插值操作
            
#             # 计算S维度的原始索引和插值比例
#             # 对当前的s_offsets进行尺度变换，映射到原始S_orig空间中
#             if S != T:
#                 # 线性插值计算
#                 # 将当前S索引映射回原始S_orig空间
#                 s_orig_float = s_offsets.to(tl.float32) * (S_orig - 1) / (S - 1)
#                 s_orig_floor = tl.floor(s_orig_float).to(tl.int32)
#                 s_orig_ceil = tl.minimum(s_orig_floor + 1, S_orig - 1)
#                 s_alpha = s_orig_float - s_orig_floor.to(tl.float32)
                
#                 # 加载kw1投影权重，考虑插值 [B, N, S_orig]
#                 # 加载下界索引处的权重
#                 kw1_floor_ptrs = kw1_ptr + (b_offsets[:, None, None] * S_orig * N + 
#                                           s_orig_floor[None, None, :] * N + 
#                                           n_offsets[None, :, None]) * qw_dim + i
#                 kw1_floor = tl.load(kw1_floor_ptrs, mask=mask_bnt, other=0.0)
                
#                 # 加载上界索引处的权重
#                 kw1_ceil_ptrs = kw1_ptr + (b_offsets[:, None, None] * S_orig * N + 
#                                          s_orig_ceil[None, None, :] * N + 
#                                          n_offsets[None, :, None]) * qw_dim + i
#                 kw1_ceil = tl.load(kw1_ceil_ptrs, mask=mask_bnt, other=0.0)
                
#                 # 线性插值
#                 kw1_interp = kw1_floor * (1 - s_alpha)[None, None, :] + kw1_ceil * s_alpha[None, None, :]
#                 kw1_block = kw1_interp.reshape(BLOCK_SIZE_B, BLOCK_SIZE_N, 1, BLOCK_SIZE_S)
                
#                 # 对kw2也做同样的插值处理
#                 kw2_floor_ptrs = kw2_ptr + (b_offsets[:, None, None] * S_orig * N + 
#                                          s_orig_floor[None, None, :] * N + 
#                                          n_offsets[None, :, None]) * qw_dim + i
#                 kw2_floor = tl.load(kw2_floor_ptrs, mask=mask_bnt, other=0.0)
                
#                 kw2_ceil_ptrs = kw2_ptr + (b_offsets[:, None, None] * S_orig * N + 
#                                         s_orig_ceil[None, None, :] * N + 
#                                         n_offsets[None, :, None]) * qw_dim + i
#                 kw2_ceil = tl.load(kw2_ceil_ptrs, mask=mask_bnt, other=0.0)
                
#                 # 线性插值
#                 kw2_interp = kw2_floor * (1 - s_alpha)[None, None, :] + kw2_ceil * s_alpha[None, None, :]
#                 kw2_block = kw2_interp.reshape(BLOCK_SIZE_B, BLOCK_SIZE_N, 1, BLOCK_SIZE_S)
#             else:
#                 # S=T的简单情况，直接加载
#                 kw1_block_ptrs = kw1_ptr + (b_offsets[:, None, None] * S * N + 
#                                           s_offsets[None, None, :] * N + 
#                                           n_offsets[None, :, None]) * qw_dim + i
#                 kw1_block = tl.load(kw1_block_ptrs, mask=mask_bnt, other=0.0)
#                 kw1_block = kw1_block.reshape(BLOCK_SIZE_B, BLOCK_SIZE_N, 1, BLOCK_SIZE_S)
                
#                 kw2_block_ptrs = kw2_ptr + (b_offsets[:, None, None] * S * N + 
#                                           s_offsets[None, None, :] * N + 
#                                           n_offsets[None, :, None]) * qw_dim + i
#                 kw2_block = tl.load(kw2_block_ptrs, mask=mask_bnt, other=0.0)
#                 kw2_block = kw2_block.reshape(BLOCK_SIZE_B, BLOCK_SIZE_N, 1, BLOCK_SIZE_S)
            
#             # 计算khidden，汇总头部维度
#             khidden = tl.sum(x_block * kw1_block, axis=1)
            
#             # 计算并累加kout
#             kout = khidden[:, None, :, :] * kw2_block
#             out_block = out_block + kout
        
#         # ====== QDD处理 ======
#         qdd_block_ptrs = qdd_ptr + (b_offsets[:, None, None] * T * N + 
#                                    t_offsets[None, None, :] * N + 
#                                    n_offsets[None, :, None])
#         qdd_block = tl.load(qdd_block_ptrs, mask=mask_bnt, other=0.0)
#         qdd_block = qdd_block.reshape(BLOCK_SIZE_B, BLOCK_SIZE_N, BLOCK_SIZE_T, 1)
        
#         qdout = x_block * qdd_block
#         out_block = out_block + qdout
        
#         # ====== KDD处理，处理S≠T的情况 ======
#         if S != T:
#             # 线性插值计算
#             s_orig_float = s_offsets.to(tl.float32) * (S_orig - 1) / (S - 1)
#             s_orig_floor = tl.floor(s_orig_float).to(tl.int32)
#             s_orig_ceil = tl.minimum(s_orig_floor + 1, S_orig - 1)
#             s_alpha = s_orig_float - s_orig_floor.to(tl.float32)
            
#             # 对kdd做插值处理
#             kdd_floor_ptrs = kdd_ptr + (b_offsets[:, None, None] * S_orig * N + 
#                                       s_orig_floor[None, None, :] * N + 
#                                       n_offsets[None, :, None])
#             kdd_floor = tl.load(kdd_floor_ptrs, mask=mask_bnt, other=0.0)
            
#             kdd_ceil_ptrs = kdd_ptr + (b_offsets[:, None, None] * S_orig * N + 
#                                      s_orig_ceil[None, None, :] * N + 
#                                      n_offsets[None, :, None])
#             kdd_ceil = tl.load(kdd_ceil_ptrs, mask=mask_bnt, other=0.0)
            
#             # 线性插值
#             kdd_interp = kdd_floor * (1 - s_alpha)[None, None, :] + kdd_ceil * s_alpha[None, None, :]
#             kdd_block = kdd_interp.reshape(BLOCK_SIZE_B, BLOCK_SIZE_N, 1, BLOCK_SIZE_S)
#         else:
#             # S=T的简单情况，直接加载
#             kdd_block_ptrs = kdd_ptr + (b_offsets[:, None, None] * S * N + 
#                                       s_offsets[None, None, :] * N + 
#                                       n_offsets[None, :, None])
#             kdd_block = tl.load(kdd_block_ptrs, mask=mask_bnt, other=0.0)
#             kdd_block = kdd_block.reshape(BLOCK_SIZE_B, BLOCK_SIZE_N, 1, BLOCK_SIZE_S)
        
#         kdout = x_block * kdd_block
#         out_block = out_block + kdout
        
#         # 写回输出
#         out_block_ptrs = out_ptr + (b_offsets[:, None, None, None] * N * T * S + 
#                                   n_offsets[None, :, None, None] * T * S + 
#                                   t_offsets[None, None, :, None] * S + 
#                                   s_offsets[None, None, None, :])
#         tl.store(out_block_ptrs, out_block, mask=mask_bnts)


# def _apply_dynamic_weights_triton(x, qw1, qw2, qdd, kw1, kw2, kdd):
#     """
#     Triton优化版本的动态权重应用函数，支持S≠T的情况
    
#     参数:
#         x: 输入注意力分数张量 [B, N, T, S]
#         qw1, qw2, qdd: 查询相关的权重参数
#         kw1, kw2, kdd: 键相关的权重参数
    
#     返回:
#         应用了动态权重投影后的注意力分数
#     """
#     # 获取输入形状
#     B, N, T, S = x.shape
    
#     # 获取原始形状，用于插值计算
#     _, S_orig, _, _ = kw1.shape  # kw1形状为 [B, S_orig, N, dim]
#     _, T_orig, _, _ = qw1.shape  # qw1形状为 [B, T_orig, N, dim]
    
#     # 获取权重维度
#     qw_dim = qw1.shape[-1]
    
#     # 准备输出张量
#     out = torch.empty_like(x)
    
#     # 配置Triton kernel的执行参数
#     # 为不同的输入大小选择合适的块大小
#     block_size_b = min(B, 4)                    # 通常批次大小不会太大
#     block_size_n = min(N, 16)                   # 头部数量通常是8、16或32
#     block_size_t = min(T, 32)                   # 序列长度块大小
#     block_size_s = min(S, 32)                   # 序列长度块大小
    
#     # 计算网格大小确保覆盖整个输入
#     grid = (
#         triton.cdiv(B, block_size_b),
#         triton.cdiv(N, block_size_n),
#         triton.cdiv(T, block_size_t)
#     )
    
#     # 转置处理 qw* 和 kw* 张量，使其形状适合kernel处理
#     # [B, T, N, dim] -> [B, N, T, dim]
#     qw1_t = qw1.transpose(-2, -1).transpose(-3, -2)
#     qw2_t = qw2.transpose(-2, -1).transpose(-3, -2)
#     qdd_t = qdd.transpose(-2, -1)
    
#     # [B, S, N, dim] -> [B, N, S, dim]
#     kw1_t = kw1.transpose(-2, -1).transpose(-3, -2)
#     kw2_t = kw2.transpose(-2, -1).transpose(-3, -2)
#     kdd_t = kdd.transpose(-2, -1)
    
#     # 启动Triton kernel，现在支持S≠T
#     _apply_dynamic_weights_kernel[grid](
#         x.contiguous(),                         # 确保输入是连续的
#         out,
#         qw1_t.contiguous(),                     # 转置和连续化的查询权重
#         qw2_t.contiguous(),
#         qdd_t.contiguous(),
#         kw1_t.contiguous(),                     # 转置和连续化的键权重
#         kw2_t.contiguous(),
#         kdd_t.contiguous(),
#         B, N, T, S,                             # 形状参数
#         qw_dim,                                 # 动态权重维度
#         T_orig, S_orig,                         # 原始形状，用于插值
#         block_size_b,                           # Batch维度的块大小
#         block_size_n,                           # 头部维度的块大小
#         block_size_t,                           # 序列T维度的块大小
#         block_size_s,                           # 序列S维度的块大小
#     )
    
#     return out


# def _apply_dynamic_weights(x, qw1, qw2, qdd, kw1, kw2, kdd):
#         """Apply dynamic projection weights to attention scores with shape checks."""
#         # 输入形状验证
#         B, N, T, S = x.shape  # 假设输入形状为 [batch, heads, seq_q, seq_k]
#         # assert qw1.shape == (B, T, N), f"qw1形状错误: {qw1.shape} vs ({B}, {T}, {N})"
#         # assert qw2.shape == (B, T, N), f"qw2形状错误: {qw2.shape} vs ({B}, {T}, {N})"
#         # assert kw1.shape == (B, S, N), f"kw1形状错误: {kw1.shape} vs ({B}, {S}, {N})"
#         # assert kw2.shape == (B, S, N), f"kw2形状错误: {kw2.shape} vs ({B}, {S}, {N})"
#         # assert qdd.shape == (B, T, N), f"qdd形状错误: {qdd.shape} vs ({B}, {T}, {N})"
#         # assert kdd.shape == (B, S, N), f"kdd形状错误: {kdd.shape} vs ({B}, {S}, {N})"

#         # 检查是否可以使用Triton优化版本
#         # 如果输入数据在GPU上且可用Triton，使用优化版本
#         if (torch.cuda.is_available() and 
#             x.is_cuda and qw1.is_cuda and 
#             hasattr(triton, 'is_available') and 
#             triton.is_available()):
#             try:
#                 return _apply_dynamic_weights_triton(x, qw1, qw2, qdd, kw1, kw2, kdd)
#             except Exception as e:
#                 # 如果Triton版本出错，回退到原始实现
#                 print(f"Triton优化版本出错，回退到原始实现：{e}")
#                 pass
        
#         # 原始实现
#         out = x.clone()  # 保持原始输入形状
#         # assert out.shape == x.shape, "输出初始化形状错误"

#            # Cross-head projection using qw1, qw2, kw1, kw2
#         for i in range(qw1.shape[-1]):  # Assuming 2 iterations for demonstration; adjust as needed
#             # Q 路径处理
#             # 步骤1: qhidden计算
#             qw1_proj = qw1[..., i].transpose(-2, -1).unsqueeze(-1)  # [B, N, T, 1]
#             # assert qw1_proj.shape == (B, N, T, 1), f"qw1_proj shape mismatch: {qw1_proj.shape}"
            
#             qhidden = (x * qw1_proj).sum(dim=1)  # BNTS -> BTS
#             # assert qhidden.shape == (B, T, S), f"qhidden shape mismatch: {qhidden.shape}"
            
#             qw2_proj = qw2[..., i].transpose(-2, -1).unsqueeze(-1)  # [B, N, T, 1]
#             # assert qw2_proj.shape == (B, N, T, 1), f"qw2_proj shape mismatch: {qw2_proj.shape}"
            
#             qout = qhidden.unsqueeze(1) * qw2_proj  # BTS -> B1TS, BNT1 -> BNTS
#             # assert qout.shape == x.shape, f"qout shape mismatch: {qout.shape}"
            
#             out = out + qout
#             # assert out.shape == x.shape, f"out shape mismatch after Q processing: {out.shape}"
            
#             # K 路径处理
#             kw1_proj = kw1[..., i].transpose(-2, -1) # [B, N, 1, T]
#             kw2_proj = kw2[..., i].transpose(-2, -1) # [B, N, 1, S]
#             if S != T:
#                 kw1_proj = F.interpolate(
#                         kw1_proj, 
#                         size=S, 
#                         mode="linear", 
#                         align_corners=False
#                     )
#                 kw2_proj = F.interpolate(
#                         kw2_proj, 
#                         size=S, 
#                         mode="linear", 
#                         align_corners=False
#                     )
#             kw1_proj=kw1_proj.unsqueeze(-2)
#             kw2_proj=kw2_proj.unsqueeze(-2)   # [B, N 1 s】
#             #assert kw1_proj.shape == (B, N, 1, S), f"kw1_proj shape mismatch: {kw1_proj.shape}"
            
#             khidden = (x * kw1_proj).sum(dim=1)  # BNTS -> BTS
#             # assert khidden.shape == (B, T, S), f"khidden shape mismatch: {khidden.shape}"
            

#             #assert kw2_proj.shape == (B, N, 1, S), f"kw2_proj shape mismatch: {kw2_proj.shape}"
            
#             kout = khidden.unsqueeze(1) * kw2_proj  # BTS -> B1TS, BNS1 -> BNTS
#             # assert kout.shape == x.shape, f"kout shape mismatch: {kout.shape}"
            
#             out = out + kout
#             # assert out.shape == x.shape, f"out shape mismatch after K processing: {out.shape}"
        
#         # QDD 和 KDD 处理
#         qdd_proj = qdd.transpose(-2, -1).unsqueeze(-1)  # [B, N, T, 1]
#         # assert qdd_proj.shape == (B, N, T, 1), f"qdd_proj shape mismatch: {qdd_proj.shape}"
        
#         qdout = x * qdd_proj
#         # assert qdout.shape == x.shape, f"qdout shape mismatch: {qdout.shape}"
        
#         out = out + qdout
#         # assert out.shape == x.shape, f"out shape mismatch after QDD processing: {out.shape}"
        
#         kdd_proj = kdd.transpose(-2, -1)  # [B, N, 1, S]
#         #assert kdd_proj.shape == (B, N, 1, S), f"kdd_proj shape mismatch: {kdd_proj.shape}"
#         if S != T:
#             kdd_proj = F.interpolate(
#                 kdd_proj, 
#                 size=S, 
#                 mode="linear", 
#                 align_corners=False
#             )
#         kdd_proj=kdd_proj.unsqueeze(-2)   # [B, N 1 T】
#         kdout = x * kdd_proj
#         # assert kdout.shape == x.shape, f"kdout shape mismatch: {kdout.shape}"
        
#         out = out + kdout
#         # assert out.shape == x.shape, f"out shape mismatch after KDD processing: {out.shape}"
        
#         return out
