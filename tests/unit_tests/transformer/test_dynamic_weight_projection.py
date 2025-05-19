# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

import os
import torch
import unittest
from megatron.core.transformer.dot_product_attention import (
    DynamicWeightProjection,
    DotProductAttention,
    _apply_dynamic_weights_matrix_corrected,
    CausalDynamicProjection,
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


    def test_causality(self):
        """Test if DynamicWeightProjection module satisfies causality"""
        seq_len = 32
        batch_size = 2
        num_heads = 8
        input_dim = 16
        
        layer = CausalDynamicProjection(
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
        
        # Forward pass with full sequence
        full_weights = layer(input_tensor)
        
        # Verify causality by checking if the weights for each position depend only on the current and previous positions
        for position in range(seq_len):
            # Create input tensor up to the current position
            truncated_input = input_tensor[:position+1, :, :, :]
            
            # Forward pass with truncated input
            truncated_weights = layer(truncated_input)
            
            # Compare the weights at the current position
            for full_weight, truncated_weight in zip(full_weights, truncated_weights):
                # Get the current position's weight from the full sequence
                current_full_weight = full_weight[:, position, :]
                
                # Get the current position's weight from the truncated input
                current_truncated_weight = truncated_weight[:, -1, :]  # Last position in truncated input
                
                # Check if they are close (allowing for some numerical differences)
                self.assertTrue(torch.allclose(current_full_weight, current_truncated_weight, atol=1e-3))


if __name__ == '__main__':
    unittest.main()
