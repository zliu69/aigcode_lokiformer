import math
from dataclasses import dataclass
from typing import Union, Optional

import os

from megatron.core import parallel_state
from megatron.core.models.common.embeddings import (
    YarnRotaryEmbedding,
    _yarn_get_mscale,
    apply_rotary_pos_emb,
)
from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region
from megatron.core.transformer.attention import Attention
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import MLATransformerConfig, TransformerConfig
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.vae import Vae
from megatron.core.transformer.identity_op import IdentityFuncOp, IdentityOp

import torch
import torch.nn as nn
from gensim.models import LdaModel


@dataclass
class FusedKnowledgeSubmodules:
    """
    Configuration class for specifying the submodules of a self-attention.
    """

    vae: Union[ModuleSpec, type] = None
    pre_fk_layernorm: Union[ModuleSpec, type] = IdentityOp
    # fc_mu: Union[ModuleSpec, type] = None
    # fc_logvar: Union[ModuleSpec, type] = None
    # fc_decode: Union[ModuleSpec, type] = None

class FusedKnowledge(torch.nn.Module):
    def __init__(self, config: TransformerConfig, submodules: FusedKnowledgeSubmodules, layer_number: int, vocab_size=151680, topic_number=1536, knowledge_emb_size=1024,  lda_model="/workspace/zimoliu/code/zimo_jamba_66b_test/lda_model_1024topics"):
        super().__init__()
        self.config = config
        self.layer_number = layer_number
        self.topic_number = topic_number
        assert os.path.exists(lda_model)
        # 1. 初始化 topic_rate_table（来自 LDA）

        # self.lda_to_tensor(lda_model, vocab_size, topic_number)
        self.input_layernorm = build_module(
            submodules.pre_fk_layernorm,
            config=self.config,
            hidden_size=self.config.hidden_size,
            eps=self.config.layernorm_epsilon,
        )
        # self.topic_rate_table = torch.nn.Parameter(topic_rate_table_init, requires_grad=True)

        # 2. 初始化 knowledge_table
        # self.knowledge_table = torch.nn.Parameter(torch.empty((topic_number, knowledge_emb_size), dtype=torch.float32))
        self.knowledge_table = torch.nn.Parameter(torch.empty((knowledge_emb_size, topic_number), dtype=torch.float32))
        # torch.nn.Parameter(
        #     torch.empty((self.config.knowledge_block_fields_num, self.config.knowledge_block_heads_num, self.config.knowledge_block_heads_dim), dtype=torch.float32)
        # )
        # torch.nn.init.xavier_uniform_(self.knowledge_table)
        self.config.init_method(self.knowledge_table)

        # 3. VAE 编码器（可选：也可外部传入）
        self.vae_encoder = build_module(
            submodules.vae,
            config=config,
            layer_number=layer_number,
        )
        # Vae(knowledge_emb_size, topic_number, layer_number)

    # def lda_to_tensor(self, lda_model, vocab_size, topic_number):
    #     # 如上实现
    #     # 假设你已经加载模型
    #     lda_model = LdaModel.load(lda_model)
    #     dictionary = lda_model.id2word

    #     vocab_size = len(dictionary)
    #     topic_number = lda_model.num_topics

    #     # 初始化 topic_rate_table 和 mask
    #     topic_rate_table_init = torch.zeros(vocab_size, topic_number)
    #     mask_init = torch.zeros(vocab_size, dtype=torch.bool)  # bool mask: True 表示有效

    #     for word_id in range(vocab_size):
    #         topic_dist = lda_model.get_term_topics(word_id, minimum_probability=0.0)
    #         if not topic_dist:
    #             # 没有 topic 分布 → 设为 0，mask=False
    #             continue
            
    #         # 填充 topic 分布
    #         for topic_id, prob in topic_dist:
    #             topic_rate_table_init[word_id, topic_id] = prob
            
    #         # 判断是否“有效”：最大 topic 概率 > 0.01
    #         max_prob = max(prob for _, prob in topic_dist)
    #         mask_init[word_id] = max_prob > 0.01  # ✅ 大于阈值则为 True

    #     # 归一化（确保是概率分布）
    #     topic_rate_table_init = torch.softmax(topic_rate_table_init, dim=-1)

    #     # 注册为可学习参数
    #     self.topic_rate_table = nn.Parameter(topic_rate_table_init, requires_grad=True)

    #     # 注册 mask（不参与梯度，仅用于过滤）
    #     self.register_buffer('topic_mask', mask_init)  # shape: (vocab_size,)

    #     return

    # def forward(self, hidden_states, token_ids):
    #     # seq_len, batch_size, hidden_size = hidden_states.shape

    #     # Step 1: VAE 推断 topic 分布 [S, B, K]
    #     vae_topic_dist, _, _ = self.vae_encoder(hidden_states)  # [S, B, K]

    #     # Step 2: 查表获取 LDA 先验分布 [S, B, K]
    #     prior_topic_dist = self.topic_rate_table[token_ids]  # [S, B, K]

    #     # Step 3: KL Loss (encourage VAE to match LDA prior)
    #     kl_loss = torch.sum(prior_topic_dist * (prior_topic_dist.log() - vae_topic_dist.log() + 1e-8), dim=-1)
    #     kl_loss = kl_loss.mean()

    #     # Step 4: 注入知识
    #     knowledge_emb = torch.einsum('sbk,kh->sbh', prior_topic_dist, self.knowledge_table)
    #     output = hidden_states + knowledge_emb

    #     return output, kl_loss
    
    # def forward(self, hidden_states, token_ids: Optional[torch.Tensor]=None, layer_number: Optional[int]=None ):

    #     # seq_len, batch_size, hidden_size = hidden_states.shape
    #     if layer_number is not None:
    #         # print("### layer_number: {}\n".format(layer_number))
    #         self.layer_number = layer_number
    #     # Step 1: VAE 推断 topic 分布 [S, B, K]
    #     # if self.layer_number != self.config.num_layers:
    #     residual = hidden_states
    #     input_layer_norm = self.input_layernorm(hidden_states)
    #     vae_topic_dist = self.vae_encoder(input_layer_norm)  # [S, B, K]
    #     # vae_topic_dist = torch.softmax(vae_topic_dist, dim=-1)  # 确保是概率分布
    #     # print("### vae_topic_dist: {}".format(vae_topic_dist.shape))

        

    #     # Step 4: KL Loss - 只对 mask=True 的 token 计算
    #     # 使用 safe KL: log(prior + eps) - log(vae + eps)
    #     # if self.training:
    #     if self.training and (self.layer_number == 1 or self.layer_number == self.config.num_layers) and (token_ids is not None):
    #         # Step 2: 查表获取 LDA 先验分布 [S, B, K]
    #         # print("### self.topic_rate_table: {}, token_ids: {}\n".format(self.topic_rate_table.shape, token_ids.shape))
    #         prior_topic_dist = self.topic_rate_table[token_ids].permute(1,0,2).contiguous()  # [S, B, K]
    #         # print("### prior_topic_dist: {}".format(prior_topic_dist.shape))
    #         # Step 3: 获取 mask [S, B] → 每个 token 是否参与 KL loss
    #         token_mask = self.topic_mask[token_ids.transpose(0,1)]  # shape: [S, B], bool
    #         # 数值稳定性处理
    #         eps = 1e-8
    #         prior_clamped = torch.clamp(prior_topic_dist, min=eps)
    #         if self.layer_number != self.config.num_layers:
    #             # knowledge_emb = torch.einsum('sbk,kh->sbh', prior_topic_dist, self.knowledge_table)
    #             knowledge_emb = torch.einsum('sbk,hk->sbh', prior_topic_dist, self.knowledge_table)
    #             # vae_clamped = torch.clamp(vae_topic_dist, min=eps)
    #         else:
    #             # knowledge_emb = torch.einsum('sbk,kh->sbh', vae_topic_dist, self.knowledge_table)
    #             knowledge_emb = torch.einsum('sbk,hk->sbh', vae_topic_dist, self.knowledge_table)
    #             # vae_label_topic_dist = self.vae_encoder(hidden_states + knowledge_emb)
    #             # vae_clamped = torch.clamp(vae_label_topic_dist, min=eps)
    #         vae_clamped = torch.clamp(vae_topic_dist, min=eps)
    #             # 确保输入张量合法
    #         assert not torch.isnan(prior_clamped).any(), "Prior distribution contains NaN"
    #         assert not torch.isinf(prior_clamped).any(), "Prior distribution contains Inf"
    #         assert not torch.isnan(vae_clamped).any(), "VAE distribution contains NaN"
    #         assert not torch.isinf(vae_clamped).any(), "VAE distribution contains Inf"
            
    #         # kl_per_token = prior_clamped * (
    #         #     (prior_clamped + eps).log() - 
    #         #     (vae_clamped + eps).log()
    #         # )  # [S, B, K]
    #         kl_per_token = torch.nn.functional.binary_cross_entropy_with_logits(vae_clamped, prior_clamped)
    #         kl_per_token = kl_per_token.sum(dim=-1)  # [S, B]

    #     # 只保留 mask=True 的 token
    #         masked_kl = kl_per_token * token_mask  # False 位置变为 0
    #         valid_count = token_mask.sum()  # 有效 token 数量

    #         if valid_count > 0:
    #             kl_loss = masked_kl.sum() / valid_count  # 平均到有效 token
    #             if torch.isnan(kl_loss):
    #                 print("Warning: KL loss is NaN. Resetting to 0.")
    #                 kl_loss = torch.tensor(0.0, device=kl_per_token.device, requires_grad=True)
    #         else:
    #             kl_loss = torch.tensor(0.0, device=kl_per_token.device, requires_grad=True)
    #         # print("### kl_loss in fk: {}\n".format(kl_loss))
    #         # Step 5: 注入知识（可选：也可对所有 token 注入，不限于 mask=True）
            
    #     else:
    #         kl_loss = torch.tensor(0.0, device=hidden_states.device, requires_grad=False)
    #         # knowledge_emb = torch.einsum('sbk,kh->sbh', vae_topic_dist, self.knowledge_table)
    #         knowledge_emb = torch.einsum('sbk,hk->sbh', vae_topic_dist, self.knowledge_table)
    #     output = residual + knowledge_emb

    #     return (output, None), kl_loss


    def forward(self, hidden_states, token_ids: Optional[torch.Tensor]=None, layer_number: Optional[int]=None ):
        # seq_len, batch_size, hidden_size = hidden_states.shape
        # if layer_number is not None:
        #     # print("### layer_number: {}\n".format(layer_number))
        #     self.layer_number = layer_number
        # Step 1: VAE 推断 topic 分布 [S, B, K]
        # if self.layer_number != self.config.num_layers:
        residual = hidden_states
        input_layer_norm = self.input_layernorm(hidden_states)
        vae_topic_dist = self.vae_encoder(input_layer_norm)  # [S, B, K]
        # vae_topic_dist = torch.softmax(vae_topic_dist, dim=-1)  # 确保是概率分布
        # print("### vae_topic_dist: {}".format(vae_topic_dist.shape))

        

        # Step 4: KL Loss - 只对 mask=True 的 token 计算
        # 使用 safe KL: log(prior + eps) - log(vae + eps)
        # if self.training:
        # if self.training and (self.layer_number == 1 or self.layer_number == self.config.num_layers) and (token_ids is not None):
        #     # Step 2: 查表获取 LDA 先验分布 [S, B, K]
        #     # print("### self.topic_rate_table: {}, token_ids: {}\n".format(self.topic_rate_table.shape, token_ids.shape))
        #     prior_topic_dist = self.topic_rate_table[token_ids].permute(1,0,2).contiguous()  # [S, B, K]
        #     # print("### prior_topic_dist: {}".format(prior_topic_dist.shape))
        #     # Step 3: 获取 mask [S, B] → 每个 token 是否参与 KL loss
        #     token_mask = self.topic_mask[token_ids.transpose(0,1)]  # shape: [S, B], bool
        #     # 数值稳定性处理
        #     eps = 1e-8
        #     prior_clamped = torch.clamp(prior_topic_dist, min=eps)
        #     if self.layer_number != self.config.num_layers:
        #         # knowledge_emb = torch.einsum('sbk,kh->sbh', prior_topic_dist, self.knowledge_table)
        #         knowledge_emb = torch.einsum('sbk,hk->sbh', prior_topic_dist, self.knowledge_table)
        #         # vae_clamped = torch.clamp(vae_topic_dist, min=eps)
        #     else:
        #         # knowledge_emb = torch.einsum('sbk,kh->sbh', vae_topic_dist, self.knowledge_table)
        #         knowledge_emb = torch.einsum('sbk,hk->sbh', vae_topic_dist, self.knowledge_table)
        #         # vae_label_topic_dist = self.vae_encoder(hidden_states + knowledge_emb)
        #         # vae_clamped = torch.clamp(vae_label_topic_dist, min=eps)
        #     vae_clamped = torch.clamp(vae_topic_dist, min=eps)
        #         # 确保输入张量合法
        #     assert not torch.isnan(prior_clamped).any(), "Prior distribution contains NaN"
        #     assert not torch.isinf(prior_clamped).any(), "Prior distribution contains Inf"
        #     assert not torch.isnan(vae_clamped).any(), "VAE distribution contains NaN"
        #     assert not torch.isinf(vae_clamped).any(), "VAE distribution contains Inf"
            
        #     # kl_per_token = prior_clamped * (
        #     #     (prior_clamped + eps).log() - 
        #     #     (vae_clamped + eps).log()
        #     # )  # [S, B, K]
        #     kl_per_token = torch.nn.functional.binary_cross_entropy_with_logits(vae_clamped, prior_clamped)
        #     kl_per_token = kl_per_token.sum(dim=-1)  # [S, B]

        # # 只保留 mask=True 的 token
        #     masked_kl = kl_per_token * token_mask  # False 位置变为 0
        #     valid_count = token_mask.sum()  # 有效 token 数量

        #     if valid_count > 0:
        #         kl_loss = masked_kl.sum() / valid_count  # 平均到有效 token
        #         if torch.isnan(kl_loss):
        #             print("Warning: KL loss is NaN. Resetting to 0.")
        #             kl_loss = torch.tensor(0.0, device=kl_per_token.device, requires_grad=True)
        #     else:
        #         kl_loss = torch.tensor(0.0, device=kl_per_token.device, requires_grad=True)
            # print("### kl_loss in fk: {}\n".format(kl_loss))
            # Step 5: 注入知识（可选：也可对所有 token 注入，不限于 mask=True）
            
        # else:
        kl_loss = torch.tensor(0.0, device=hidden_states.device, requires_grad=False)
        # knowledge_emb = torch.einsum('sbk,kh->sbh', vae_topic_dist, self.knowledge_table)
        knowledge_emb = torch.einsum('sbk,hk->sbh', vae_topic_dist, self.knowledge_table)
        output = residual + knowledge_emb

        return (output, None), kl_loss