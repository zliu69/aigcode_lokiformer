import torch
from megatron.core import parallel_state, tensor_parallel
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.dot_product_attention import MultiTokenDotProductAttention

def initialize_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1):
    """Initialize parallel groups for testing"""
    # Clean up any existing parallel state
    if parallel_state.is_initialized():
        parallel_state.destroy_model_parallel()
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
    
    # Initialize distributed with random port
    import socket
    sock = socket.socket()
    sock.bind(('', 0))
    port = sock.getsockname()[1]
    sock.close()
    
    torch.distributed.init_process_group(
        backend='nccl',
        init_method=f'tcp://localhost:{port}',
        world_size=1,
        rank=0
    )
    
    # Initialize model parallel
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=tensor_model_parallel_size,
        pipeline_model_parallel_size=pipeline_model_parallel_size
    )
    
    # Initialize fresh random states
    seed = int(torch.randint(1000, 10000, (1,)).item())
    torch.cuda.manual_seed(seed)
    
    # Get new rng tracker instance
    rng_tracker = tensor_parallel.random.CudaRNGTracker()
    tensor_parallel.random._CUDA_RNG_TRACKER = rng_tracker
    
    # Add fresh states with unique seeds
    rng_tracker.add("test_rng", seed)
    rng_tracker.add("model-parallel-rng", seed + 1)  # Use different seed

def get_test_config():
    """Create a test TransformerConfig"""
    return TransformerConfig(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=8,
        kv_channels=16,
        ffn_hidden_size=256,
        apply_query_key_layer_scaling=False,
        attention_softmax_in_fp32=False,
        masked_softmax_fusion=False,
        fp16=False,
        bf16=False,
        use_ssmax=False,
        attention_dropout=0.1,
        sequence_parallel=False,
    )

def generate_test_inputs(batch_size=2, seq_len=32, hidden_size=128, num_heads=8):
    """Generate test inputs (query, key, value, mask)"""
    head_dim = hidden_size // num_heads
    
    # Shape should be [batch_size, seq_len, num_heads, head_dim] for attention
    query = torch.randn(batch_size, seq_len, num_heads, head_dim).cuda()
    key = torch.randn(batch_size, seq_len, num_heads, head_dim).cuda()
    value = torch.randn(batch_size, seq_len, num_heads, head_dim).cuda()
    
    # Mask shape needs to match attention_scores shape [batch_size, num_heads, seq_len, seq_len]
    mask = torch.ones(batch_size, num_heads, seq_len, seq_len, dtype=torch.bool).cuda()
    
    return query, key, value, mask

def test_multi_token_attention():
    """Test MultiTokenDotProductAttention"""
    # Initialize parallel environment
    initialize_parallel(tensor_model_parallel_size=1)
    
    # Get test config
    config = get_test_config()
    
    # Create attention module
    attention = MultiTokenDotProductAttention(
        config=config,
        layer_number=1,
        attn_mask_type=AttnMaskType.causal,
        attention_type="self",

    ).cuda()
    
    # Generate test inputs
    query, key, value, mask = generate_test_inputs(
        batch_size=2,
        seq_len=32,
        hidden_size=config.hidden_size,
        num_heads=config.num_attention_heads
    )
    
    # Run forward pass
    output = attention(query, key, value, mask)
    
    # Check output shape
    assert output.shape == (2, 32, 128), f"Unexpected output shape: {output.shape}"
    print("Test passed! Output shape:", output.shape)

if __name__ == "__main__":
    test_multi_token_attention()
