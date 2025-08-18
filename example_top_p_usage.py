#!/usr/bin/env python3
"""
Example usage of top-p sampling in MoE routing
"""

# Example configuration for using top-p sampling in MoE
def configure_moe_with_top_p():
    """
    Example configuration for enabling top-p sampling in MoE routing
    """
    
    # Import the configuration class
    from megatron.core.transformer.transformer_config import TransformerConfig
    
    # Create configuration
    config = TransformerConfig()
    
    # Enable top-p sampling
    config.moe_router_use_top_p = True
    config.moe_router_top_p_threshold = 0.9  # Cumulative probability threshold
    config.moe_router_temperature = 1.0      # Temperature parameter
    
    # Other MoE configuration
    config.num_moe_experts = 8
    config.moe_router_topk = 2  # This will be overridden by top-p sampling
    config.moe_router_load_balancing_type = "aux_loss"
    config.moe_router_score_function = "softmax"
    config.moe_aux_loss_coeff = 1e-2
    
    return config

def example_router_usage():
    """
    Example of how the router will work with top-p sampling
    """
    print("MoE Router with Top-P Sampling Example")
    print("=" * 50)
    
    # Simulate router logits
    import torch
    
    # Create sample logits (batch_size=2, num_experts=4)
    logits = torch.tensor([
        [2.0, 1.5, 0.8, 0.3],  # First token
        [1.8, 1.2, 1.0, 0.5]   # Second token
    ])
    
    print(f"Input logits:\n{logits}")
    
    # Apply softmax to get probabilities
    probs = torch.softmax(logits, dim=-1)
    print(f"Softmax probabilities:\n{probs}")
    
    # Simulate top-p sampling with threshold 0.8
    top_p = 0.8
    
    # For first token: [0.576, 0.212, 0.085, 0.127]
    # Cumulative: [0.576, 0.788, 0.873, 1.000]
    # Select first 2 experts (cumulative = 0.788 <= 0.8)
    
    # For second token: [0.456, 0.168, 0.140, 0.236]
    # Cumulative: [0.456, 0.624, 0.764, 1.000]
    # Select first 3 experts (cumulative = 0.764 <= 0.8)
    
    print(f"\nTop-p sampling with threshold {top_p}:")
    print("Token 1: Select experts 0, 1 (cumulative prob: 0.788)")
    print("Token 2: Select experts 0, 1, 2 (cumulative prob: 0.764)")
    
    print("\nThis demonstrates how top-p sampling dynamically adjusts")
    print("the number of selected experts based on probability distribution.")

def comparison_top_k_vs_top_p():
    """
    Comparison between top-k and top-p sampling
    """
    print("\nTop-K vs Top-P Sampling Comparison")
    print("=" * 50)
    
    print("Top-K Sampling:")
    print("- Fixed number of experts selected (e.g., always 2)")
    print("- May select low-probability experts")
    print("- Simple and predictable")
    
    print("\nTop-P Sampling:")
    print("- Dynamic number of experts based on probability distribution")
    print("- Only selects high-probability experts")
    print("- More adaptive to input characteristics")
    print("- Better load balancing potential")

if __name__ == "__main__":
    example_router_usage()
    comparison_top_k_vs_top_p()
    
    print("\nTo use top-p sampling in your MoE model:")
    print("1. Set config.moe_router_use_top_p = True")
    print("2. Adjust config.moe_router_top_p_threshold (default: 0.9)")
    print("3. Adjust config.moe_router_temperature (default: 1.0)")
    print("4. The router will automatically use top-p instead of top-k") 