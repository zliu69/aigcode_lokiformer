# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

import os
import torch
import unittest
from megatron.core.transformer.dot_product_attention import DotProductAttention
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from tests.unit_tests.test_utilities import Utils

class TestMultiTokenDotProductAttention(unittest.TestCase):
    def setUp(self):
        os.environ['WORLD_SIZE'] = '2'
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        self.device = 'cuda'
        self.config = TransformerConfig(
            num_layers=1,
            hidden_size=1024,  # Changed from 64 to make divisible by num_attention_heads (8)
            num_attention_heads=64,
            use_cpu_initialization=False,  # Changed to False to use CUDA
            num_query_groups=1
            
        )

    def tearDown(self):
        Utils.destroy_model_parallel()

    def test_constructor(self):
        """Test MultiTokenDotProductAttention initialization"""
        layer = DotProductAttention(
            config=self.config,
            layer_number=1,
            attn_mask_type='causal',
            attention_type='self',
        )
        self.assertIsInstance(layer, DotProductAttention)

    def test_forward(self):
        # 设置输入形状
        batch_size = 2
        seq_len_q = 32
        seq_len_k = 64
        nh = self.config.num_attention_heads
        hidden_size = self.config.hidden_size
        layer = DotProductAttention(
            config=self.config,
            layer_number=1,
            attn_mask_type='causal',
            attention_type='self',
        )
        # 创建模拟输入张量
        query = torch.randn(seq_len_q, batch_size, nh,hidden_size//nh, dtype=torch.float32, device='cuda')
        key = torch.randn(seq_len_k, batch_size, nh,hidden_size//nh, dtype=torch.float32, device='cuda')
        value = torch.randn(seq_len_k, batch_size, nh,hidden_size//nh, dtype=torch.float32, device='cuda')
        attention_mask = torch.ones(batch_size, nh, seq_len_q, seq_len_k, dtype=torch.bool, device='cuda')

        # 前向传播
        output = layer.forward(query, key, value, attention_mask)

        # 验证输出形状
        expected_output_shape = (seq_len_q, batch_size, hidden_size)
        self.assertEqual(output.shape, expected_output_shape)


if __name__ == '__main__':
    unittest.main()
