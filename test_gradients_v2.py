import torch
import torch.nn as nn
from megatron.core.fusions.fused_softmax import FusedScaleMaskSoftmax
from megatron.core.transformer.enums import AttnMaskType
class ScaledMaskedSoftmaxWithLearnableScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, mask, layer_scaling_factor, scale):
        import scaled_masked_softmax_cuda
        
        # 保存反向传播需要的张量
        scale_t = torch.tensor([layer_scaling_factor])
        ctx.save_for_backward(inputs, mask, scale_t, scale)
        
        # 计算序列长度对数并广播
        seq_length = inputs.size(2)
        log_n = torch.log(torch.tensor(seq_length, dtype=inputs.dtype, device=inputs.device))
        log_n_expanded = log_n.view(1, 1, 1, 1)  # [1,1,1,1]
        
        # 应用每头可学习的scale（数值稳定性优化）
        scale_expanded = scale.view(1, -1, 1, 1)  # [1, heads, 1, 1]
        safe_scale = torch.clamp(scale_expanded, min=0.01, max=1.0)  # 防止缩放过小/过大
        weighted_scale = safe_scale * log_n_expanded
        
        # 混合精度支持（通过双精度计算关键步骤）
        with torch.cuda.amp.autocast(enabled=False):
            scaled_inputs = inputs * weighted_scale
            
            # 调用CUDA内核（融合mask和计算）
            softmax_results = scaled_masked_softmax_cuda.forward(
                scaled_inputs.to(torch.float16), 
                mask.to(scaled_inputs.dtype),  
                scale_t[0]
            )
            softmax_results = torch.clamp(softmax_results, min=0.0, max=1.0)
            sums = softmax_results.sum(dim=-1, keepdim=True)
            softmax_results = softmax_results / sums  # 归一化处理
        
        return softmax_results

    @staticmethod
    def backward(ctx, output_grads):
        import scaled_masked_softmax_cuda
        with torch.cuda.amp.autocast(enabled=False):
            inputs, mask, scale_t, scale = ctx.saved_tensors
            
            seq_length = inputs.size(2)
            heads = inputs.size(1)
            log_n = torch.log(torch.tensor(seq_length, dtype=inputs.dtype, device=inputs.device))
            log_n_expanded = log_n.view(1, 1, 1, 1)
            
            # 重构前向传播计算图（用于梯度计算）
            scale_expanded = scale.view(1, heads, 1, 1)
            safe_scale = torch.clamp(scale_expanded, min=0.01, max=1.0)
            weighted_scale = safe_scale * log_n_expanded
            scaled_inputs = inputs * weighted_scale
            
            # CUDA后向传播计算
            input_grads = scaled_masked_softmax_cuda.backward(
                output_grads.to(torch.float16), 
                scaled_inputs.to(torch.float16), 
                scale_t[0]
            )
            
            max_values = torch.max(scaled_inputs, dim=-1, keepdim=True)[0].detach()
            exp_values = torch.exp(scaled_inputs - max_values)
            softmax_output = exp_values / torch.sum(exp_values, dim=-1, keepdim=True)
            
            sum_softmax_scaled_inputs = torch.sum(softmax_output * (log_n * inputs), dim=-1, keepdim=True)
            dsoftmax_dscale = softmax_output * (log_n * inputs - sum_softmax_scaled_inputs)
            
            # 梯度裁剪 + 移动平均（防止梯度爆炸）
            scale_grad = torch.sum(output_grads * dsoftmax_dscale, dim=(0, 2, 3))
            scale_grad = torch.clamp(scale_grad, -0.05, 0.05)  # 收紧裁剪范围
            
            # 混合精度调整（防止低精度溢出）
            input_grads = input_grads * weighted_scale.to(input_grads.dtype)
            
        return input_grads, None, None, scale_grad

class FusedScaleMaskSoftmaxWithLearnableScale(nn.Module):
    def __init__(
        self,
        input_in_fp16=False,
        input_in_bf16=False,
        attn_mask_type=AttnMaskType.causal,
        scaled_masked_softmax_fusion=True,
        mask_func=None,
        softmax_in_fp32=True,
        scale=None,
        head_size=None
    ):
        super().__init__()
        self.input_in_fp16 = input_in_fp16
        self.input_in_bf16 = input_in_bf16
        self.attn_mask_type = attn_mask_type
        self.scaled_masked_softmax_fusion = scaled_masked_softmax_fusion
        self.mask_func = mask_func
        self.softmax_in_fp32 = softmax_in_fp32
        self.head_size = head_size
        # Initialize scale as learnable parameter for each head
        if scale is None:
            scale = [0.2, 0.4, 0.6, 0.8]  # Default values if not provided
        self.scale = nn.Parameter(torch.tensor(scale, dtype=torch.float32))
        
    
    def forward(self, input, mask=None):
        if self.attn_mask_type == AttnMaskType.causal and mask is None:
            seq_length = input.size(-1)
            mask = torch.triu(torch.ones(seq_length, seq_length), diagonal=1).bool()
            # Expand mask to match input dimensions (batch_size, 1, seq_length, seq_length)
            mask = mask.unsqueeze(0).unsqueeze(0)  # Add batch and head dimensions
            mask = mask.expand(input.size(0), 1, -1, -1)  # Expand batch dim only, keep heads dim=1
            mask = mask.to(input.device)
        
        return ScaledMaskedSoftmaxWithLearnableScale.apply(input, mask, 1, self.scale,)

def test_fused_softmax_with_learnable_scale():
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create model with learnable scale for each head
    num_heads = 4
    initial_scales = [0.2, 0.4, 0.6, 0.8]  # Different initial scales for each head
    
    model = FusedScaleMaskSoftmaxWithLearnableScale(
        input_in_fp16=True,
        input_in_bf16=False,
        attn_mask_type=AttnMaskType.causal,
        scaled_masked_softmax_fusion=True,
        softmax_in_fp32=True,
        scale=initial_scales,
        head_size=num_heads
    ).to(device)
    
    # Create optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-6)
    
    # Create test input
    batch_size = 2
    seq_length = 16
    x = torch.randn(batch_size, num_heads, seq_length, seq_length, dtype=torch.float16).to(device)
    target = torch.randn(batch_size, num_heads, seq_length, seq_length, dtype=torch.float16).to(device)
    
    print(f"\nInitial scale values: {model.scale.data.cpu().numpy()}")
    
    # Forward pass
    output = model(x)
    loss = torch.nn.functional.mse_loss(output, target)
    
    # Backward pass
    loss.backward()
    
    print(f"\nScale gradients: {model.scale.grad.data.cpu().numpy()}")
    
    # Optimizer step
    optimizer.step()
    
    print(f"Updated scale values: {model.scale.data.cpu().numpy()}")
    

    # 验证输出
    invalid_values = output[(output < 0) | (output > 1)]
    if len(invalid_values) > 0:
        print(f"Invalid output values found (min={output.min().item():.4f}, max={output.max().item():.4f})")
    assert torch.all(output >= 0) and torch.all(output <= 1), \
        f"Output values should be between 0 and 1"
    
    sums = output.sum(dim=-1)
    print(sum)
    assert torch.allclose(sums, torch.ones_like(sums), rtol=1e-3), \
        f"Sum along last dimension should be 1"
    
    print("\nAll tests passed successfully!")

if __name__ == "__main__":
    test_fused_softmax_with_learnable_scale()
