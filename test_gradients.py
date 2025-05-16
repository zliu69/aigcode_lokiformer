import torch
import torch.nn as nn
from megatron.core.fusions.fused_softmax import FusedScaleMaskSoftmax
from megatron.core.transformer.enums import AttnMaskType

def apply_causal_mask(input_tensor, mask=None):
    """Apply causal mask to the input tensor."""
    if mask is None:
        seq_length = input_tensor.size(-1)
        mask = torch.triu(torch.ones(seq_length, seq_length), diagonal=1).bool()
        mask = mask.to(input_tensor.device)
    return input_tensor.masked_fill(mask, float('-inf'))

def check_gradients():
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create a simple model with FusedScaleMaskSoftmax
    class TestModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.softmax = FusedScaleMaskSoftmax(
                input_in_fp16=False,
                input_in_bf16=False,
                attn_mask_type=AttnMaskType.causal,
                scaled_masked_softmax_fusion=True,
                mask_func=apply_causal_mask,
                softmax_in_fp32=True,
                scale=1.0,
                use_ssmax=True,
                num_attention_heads=4
            )
            
        def forward(self, x, mask=None):
            return self.softmax(x, mask)

    # Create model and optimizer
    model = TestModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # Create dummy input and target
    batch_size = 2
    seq_length = 16
    num_heads = 4
    x = torch.randn(batch_size, num_heads, seq_length, seq_length).to(device)
    target = torch.randn(batch_size, num_heads, seq_length, seq_length).to(device)
    
    # Check gradients before forward pass
    print("\nBefore forward pass:")
    for name, param in model.named_parameters():
        if 'scale_learnable' in name:
            print(f"{name} grad: {param.grad}")
    
    # Forward pass
    output = model(x)
    loss = torch.nn.functional.mse_loss(output, target)
    
    # Check gradients before backward pass
    print("\nBefore backward pass:")
    for name, param in model.named_parameters():
        if 'scale_learnable' in name:
            print(f"{name} grad: {param.grad}")
    
    # Backward pass
    loss.backward()
    
    # Check gradients after backward pass
    print("\nAfter backward pass:")
    for name, param in model.named_parameters():
        if 'scale_learnable' in name:
            print(f"{name} grad: {param.grad}")
            if param.grad is not None:
                print(f"Gradient norm: {torch.norm(param.grad)}")
    
    # Optimizer step
    optimizer.step()
    
    # Check gradients after optimizer step
    print("\nAfter optimizer step:")
    for name, param in model.named_parameters():
        if 'scale_learnable' in name:
            print(f"{name} grad: {param.grad}")
            if param.grad is not None:
                print(f"Gradient norm: {torch.norm(param.grad)}")

if __name__ == "__main__":
    check_gradients()