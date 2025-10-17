# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Tuple, Union
from copy import deepcopy

import torch
from torch import Tensor

from megatron.core import InferenceParams, parallel_state, tensor_parallel
from megatron.core.models.common.embeddings.rope_utils import (
    apply_rotary_pos_emb,
    apply_rotary_pos_emb_with_cos_sin,
)
from megatron.core.parallel_state import (
    get_data_parallel_group,
    get_data_parallel_rank,
    get_data_parallel_world_size,
    get_tensor_model_parallel_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.utils import divide

from .enums import AttnMaskType
from .transformer_config import MLATransformerConfig, TransformerConfig

try:
    from flash_attn import flash_attn_with_kvcache
except:
    flash_attn_with_kvcache = None


try:
    import transformer_engine  # pylint: disable=unused-import

    HAVE_TE = True
    from megatron.core.extensions.transformer_engine import SplitAlongDim
except ImportError:
    HAVE_TE = False
    SplitAlongDim = None


@dataclass
class VaeSubmodules:
    """
    Configuration class for specifying the submodules of a self-attention.
    """

    fc_encode: Union[ModuleSpec, type] = None
    fc_mu: Union[ModuleSpec, type] = None
    fc_logvar: Union[ModuleSpec, type] = None
    fc_decode: Union[ModuleSpec, type] = None

class Vae(MegatronModule, ABC):
    """Attention layer abstract class.

    This layer only contains common modules required for the "self attn" and
    "cross attn" specializations.
    """

    def __init__(
        self,
        config: TransformerConfig,
        submodules: VaeSubmodules,
        layer_number: int,
        # attn_mask_type=AttnMaskType.no_mask,
        # attention_type="cross",
        cp_comm_type: str = None,
    ):
       

        self.config = deepcopy(config)
        # print("### kn att before self.config.num_attention_heads:{}\nself.config.kv_channels :{}\n".format(self.config.num_attention_heads, self.config.kv_channels ))
        self.input_dim = self.config.hidden_size
        self.latent_dim = self.config.vae_latent_size
        # self.config.num_attention_heads = self.config.knowledge_block_heads_num
        # self.config.kv_channels = self.config.knowledge_block_heads_dim
        # self.config.num_query_groups = self.config.knowledge_block_heads_num
        # self.config.num_query_groups = None
        # print("### kn att after self.config.num_attention_heads:{}\nself.config.kv_channels :{}\n".format(self.config.num_attention_heads, self.config.kv_channels ))
        super().__init__(config=self.config)
        self.layer_number = layer_number

        self.fc_encode = build_module(
            submodules.fc_encode,
            self.input_dim,
            self.latent_dim,
            config=self.config,
            # eps=self.config.layernorm_epsilon,
            init_method=self.config.init_method,
            gather_output=False,
            bias=self.config.add_bias_linear,
            skip_bias_add=False,
            is_expert=False,
        )
        #  build_module(
            # submodules.fc_encode,
        #     self.input_dim,
        #     # self.input_dim,
        #     self.latent_dim,
        #     parallel_mode="duplicated",
        #     config=self.config,
        #     init_method=self.config.init_method,
        #     # gather_output=False,
        #     bias=False,
        #     skip_bias_add=False,
        #     skip_weight_param_allocation=False,
        #     is_expert=False,
        # )
        
        # self.fc_mu = build_module(
        #     submodules.fc_mu,
        #     self.input_dim,
        #     self.latent_dim,
        #     config=self.config,
        #     # eps=self.config.layernorm_epsilon,
        #     init_method=self.config.init_method,
        #     gather_output=False,
        #     bias=self.config.add_bias_linear,
        #     skip_bias_add=False,
        #     is_expert=False,
        # )
        # self.fc_logvar = build_module(
        #     submodules.fc_logvar,
        #     self.input_dim,
        #     self.latent_dim,
        #     config=self.config,
        #     # eps=self.config.layernorm_epsilon,
        #     init_method=self.config.init_method,
        #     gather_output=False,
        #     bias=self.config.add_bias_linear,
        #     skip_bias_add=False,
        #     is_expert=False,
        # )
        # Output.
        # self.fc_decode = build_module(
        #     submodules.fc_decode,
        #     self.latent_dim,
        #     self.latent_dim,
        #     config=self.config,
        #     init_method=self.config.output_layer_init_method,
        #     bias=False,
        #     input_is_parallel=True,
        #     skip_bias_add=True,
        #     is_expert=False,
        #     tp_comm_buffer_name='fc_decode',
        # )

        
        # if self.config.perform_initialization:
        #     self.config.init_method(self.value_matrix)
        # self.value_matrix.data = self.value_matrix.data.to(dtype=self.config.params_dtype)

    # def encode(self, x):
    #     """
    #     编码：x -> mu, logvar
    #     x: shape (seq_len, batch_size, hidden_size)
    #     返回 mu 和 logvar: (seq_len, batch_size, latent_size)
    #     """
    #     # h = torch.nn.functional.relu(self.fc_encode(x)[0])
    #     h = self.fc_encode(x)[0]
    #     mu = self.fc_mu(h)[0]
    #     logvar = self.fc_logvar(h)[0]
    #     return mu, logvar

    # def reparameterize(self, mu, logvar):
    #     """
    #     重参数化技巧：z = mu + std * eps
    #     eps ~ N(0, I)
    #     """
    #     std = torch.exp(0.5 * logvar)  # std = exp(0.5 * logvar)
    #     eps = torch.randn_like(std)
    #     return mu + eps * std
    
    def encode(self, x):
        h = self.fc_encode(x)[0]
        # mu = self.fc_mu(h)[0]
        # logvar = self.fc_logvar(h)[0]
        # logvar = torch.clamp(logvar, -10, 10)  # ✅ 关键！
        # return mu, logvar
        return h

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)  # 现在 logvar 被限制，不会下溢
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        """
        解码：z -> reconstructed x
        z: (seq_len, batch_size, latent_size)
        返回: (seq_len, batch_size, hidden_size)
        """
        # h = torch.nn.functional.relu(self.fc_decode(z)[0])
        # z_sigmoid = torch.sigmoid(self.fc_decode(z)[0])  # 映射到 (0,1)
        z_sigmoid = torch.sigmoid(z)  # 映射到 (0,1)
        # h = torch.softmax(self.fc_decode(z)[0],dim=-1)  # 映射到 (0,1)
        return z_sigmoid / (z_sigmoid.sum(dim=-1, keepdim=True) + 1e-8)  # 归一化
        # return h
    

    def forward(self, x):
        """
        前向传播
        x: shape (seq_len, batch_size, hidden_size)
        返回:
            reconstructed_x: (seq_len, batch_size, hidden_size)
            mu: (seq_len, batch_size, latent_size)
            logvar: (seq_len, batch_size, latent_size)
        """
        # seq_len, batch_size, hidden_size = x.shape
        # assert hidden_size == self.hidden_size

        # 将输入展平以便处理每个 token
        # x: (seq_len * batch_size, hidden_size)
        # x_flat = x.view(-1, hidden_size)

        # 但我们保持时间结构，直接在序列上操作
        # mu, logvar = self.encode(x)  # 各: (seq_len, batch_size, latent_size)
        # z = self.reparameterize(mu, logvar)  # (seq_len, batch_size, latent_size)
        z = self.encode(x)  # 各: (seq_len, batch_size, latent_size)
        # 重构
        recon_x = self.decode(z)  # (seq_len, batch_size, latent_size)

        # return recon_x, mu, logvar
        return recon_x