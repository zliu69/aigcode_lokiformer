#!/usr/bin/env python3
"""
Test script for top-p sampling in MoE routing
"""

import torch
import sys
import os

# Add the megatron directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), 'megatron'))

from megatron.core.transformer.moe.moe_utils import top_p_sampling_batched_all_sequence

def test_top_p_sampling():
    """Test the top-p sampling function"""
    print("Testing top-p sampling function...")
    
    # Create test logits
    batch_size = 4
    num_experts = 8
    logits = torch.randn(batch_size, num_experts)
    
    print(f"Input logits shape: {logits.shape}")
    print(f"Input logits:\n{logits}")
    
    # Test with different top_p values
    for top_p in [0.5, 0.7, 0.9]:
        print(f"\nTesting with top_p={top_p}")
        
        # Apply top-p sampling
        probs, indices = top_p_sampling_batched_all_sequence(logits, top_p=top_p, temperature=1.0)
        
        print(f"Output probabilities shape: {probs.shape}")
        print(f"Output indices shape: {indices.shape}")
        print(f"Output probabilities:\n{probs}")
        print(f"Output indices:\n{indices}")
        
        # Verify that probabilities sum to approximately top_p
        for i in range(batch_size):
            valid_probs = probs[i][indices[i] != -1]
            if len(valid_probs) > 0:
                prob_sum = valid_probs.sum().item()
                print(f"Sample {i}: sum of selected probabilities = {prob_sum:.4f} (target: {top_p})")
                assert prob_sum <= top_p + 1e-6, f"Probability sum {prob_sum} exceeds top_p {top_p}"
    
    print("\nTop-p sampling test passed!")

def test_top_p_with_temperature():
    """Test top-p sampling with different temperatures"""
    print("\nTesting top-p sampling with different temperatures...")
    
    # Create test logits
    batch_size = 2
    num_experts = 6
    logits = torch.randn(batch_size, num_experts)
    
    print(f"Input logits:\n{logits}")
    
    # Test with different temperatures
    for temperature in [0.5, 1.0, 2.0]:
        print(f"\nTesting with temperature={temperature}")
        
        probs, indices = top_p_sampling_batched_all_sequence(logits, top_p=0.8, temperature=temperature)
        
        print(f"Output probabilities:\n{probs}")
        print(f"Output indices:\n{indices}")
        
        # Higher temperature should make probabilities more uniform
        if temperature > 1.0:
            print("Higher temperature applied - probabilities should be more uniform")
        elif temperature < 1.0:
            print("Lower temperature applied - probabilities should be more concentrated")

if __name__ == "__main__":
    test_top_p_sampling()
    test_top_p_with_temperature()
    print("\nAll tests completed successfully!") 