# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

import os
import torch
import unittest
from megatron.core.transformer.dot_product_attention import (
    DynamicWeightProjection,
    DotProductAttention,
    _apply_dynamic_weights,
    RMSNormNoScale
)

from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.enums import AttnMaskType
from tests.unit_tests.test_utilities import Utils

class TestDynamicWeightProjection(unittest.TestCase):
    def setUp(self):
        os.environ['WORLD_SIZE'] = '2'
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        self.device = 'cuda'
        self.config = TransformerConfig(
            num_layers=1,
            hidden_size=1024,
            num_attention_heads=64,
            use_cpu_initialization=False,
            num_query_groups=8,
            fp16=True
        )

    def tearDown(self):
        Utils.destroy_model_parallel()

    def test_constructor(self):
        """Test DynamicWeightProjection initialization"""
        layer = DynamicWeightProjection(
            config=self.config,
            num_heads=8,
            num_groups=8,
            query_input_dim=16,
            dynamic_squeeze_ratio=2,
            dynamic_w_hidden_dim=32,
            dtype=torch.float16
        )
        self.assertIsInstance(layer, DynamicWeightProjection)
        self.assertIsInstance(layer.dw_hidden_activation, torch.nn.GELU)
        self.assertIsInstance(layer.dd_activation, torch.nn.Tanh)
        self.assertIsInstance(layer.dw1_norm, RMSNormNoScale)

    def test_forward(self):
        """Test forward pass of DynamicWeightProjection"""
        seq_len = 32
        batch_size = 2
        num_heads = 8
        input_dim = 16
        
        layer = DynamicWeightProjection(
            config=self.config,
            num_heads=num_heads,
            num_groups=8,
            query_input_dim=input_dim,
            dynamic_squeeze_ratio=2,
            dynamic_w_hidden_dim=32,
            dtype=torch.float16
        ).to(self.device)
        
        # Create dummy input tensor [seq_len, batch, num_heads, input_dim]
        input_tensor = torch.randn(
            seq_len, batch_size, num_heads, input_dim,
            dtype=torch.float16, device=self.device
        )
        
        # Forward pass should return tuple of weight tensors
        pre_weights, post_weights = layer(input_tensor)
        
        # Verify output shapes
        self.assertEqual(len(pre_weights), 6)
        self.assertEqual(len(post_weights), 6)
        for w in pre_weights + post_weights:
            self.assertEqual(w.shape[0], batch_size)
            self.assertEqual(w.shape[1], seq_len)
            self.assertEqual(w.shape[2], num_heads)

    def test_apply_dynamic_weights(self):
        batch_size = 2
        seq_len_q = 32
        seq_len_k = 64
        num_heads = 8
        
        # Create attention layer to access the method
       
        
        # Create dummy inputs
        attention_scores = torch.randn(
            batch_size, num_heads, seq_len_q, seq_len_k,
            dtype=torch.float16, device=self.device
        )

        # Create dynamic weights (6 tensors as per implementation)
        dynamic_weights = [
            torch.randn(batch_size, seq_len_q, num_heads, dtype=torch.float16, device=self.device),
            torch.randn(batch_size, seq_len_q, num_heads, dtype=torch.float16, device=self.device),
            torch.randn(batch_size, seq_len_q, num_heads, dtype=torch.float16, device=self.device),
            torch.randn(batch_size, seq_len_k, num_heads, dtype=torch.float16, device=self.device),

            torch.randn(batch_size, seq_len_k, num_heads, dtype=torch.float16, device=self.device),
            torch.randn(batch_size, seq_len_k, num_heads, dtype=torch.float16, device=self.device)
        ]

        # Apply dynamic weights
        modified_scores = _apply_dynamic_weights(attention_scores, *dynamic_weights)
        # Verify output shape matches input
        self.assertEqual(modified_scores.shape, attention_scores.shape)
        
        # Verify values are modified
        self.assertFalse(torch.allclose(modified_scores, attention_scores))

if __name__ == '__main__':
    unittest.main()
