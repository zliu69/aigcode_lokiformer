import torch
import torch.nn as nn
from megatron.core.fusions.fused_softmax import (

    FusedScaleMaskSoftmax,
    ScaledUpperTriangMaskedSoftmax,
    ScaledMaskedSoftmax,
    ScaledSoftmax
)
from megatron.core.transformer.enums import AttnMaskType







def test_scaled_upper_triang_masked_softmax():
    print("\n=== 测试 ScaledUpperTriangMaskedSoftmax ===")
    batch_size = 8
    num_heads = 8
    seq_length = 32
    
    # 创建输入和scale参数 (转换为fp16)
    inputs = torch.randn(batch_size * num_heads, seq_length, seq_length,
                        device='cuda', requires_grad=True).half()
    scale = torch.tensor([1.0], device='cuda', requires_grad=True)
    
    # 执行前向传播
    outputs = ScaledUpperTriangMaskedSoftmax.apply(inputs, scale)
    
    # 创建随机梯度 (保持fp16)
    grad_output = torch.randn_like(outputs).half()
    
    # 计算梯度
    grads = torch.autograd.grad(
        outputs=outputs,
        inputs=(inputs, scale),
        grad_outputs=grad_output,
        retain_graph=True
    )
    input_grad = grads[0]
    scale_grad = grads[1] if grads[1] is not None else torch.zeros_like(scale)
    
    # 打印结果
    print(f"输入梯度范数: {input_grad.norm().item()}")
    print(f"Scale梯度: {scale_grad}")

def test_scaled_masked_softmax():
    print("\n=== 测试 ScaledMaskedSoftmax ===")
    batch_size = 8
    num_heads = 8
    seq_length = 32
    
    # 创建输入、mask和scale参数 (转换为fp16)
    inputs = torch.randn(batch_size, num_heads, seq_length, seq_length,
                        device='cuda', requires_grad=True).half()
    mask = torch.zeros(batch_size, 1, seq_length, seq_length, device='cuda').bool()
    scale = torch.tensor([1.0], device='cuda', requires_grad=True)
    
    # 执行前向传播
    outputs = ScaledMaskedSoftmax.apply(inputs, mask, scale)
    
    # 创建随机梯度 (保持fp16)
    grad_output = torch.randn_like(outputs).half()
    
    # 计算梯度 (mask不需要梯度)
    input_grad, scale_grad = torch.autograd.grad(
        outputs,
        [inputs, scale],
        grad_outputs=grad_output,
        retain_graph=True
    )
    
    # 打印结果
    print(f"输入梯度范数: {input_grad.norm().item()}")
    print(f"Scale梯度: {scale_grad.item() if scale_grad is not None else 'None'}")

def test_scaled_softmax():
    batch_size = 8
    num_heads = 8
    seq_length = 32
    
    # 创建输入和scale参数 (转换为fp16)
    inputs = torch.randn(batch_size, num_heads, seq_length, seq_length,
                        device='cuda', requires_grad=True).half()
    scale = torch.tensor([1.0], device='cuda', requires_grad=True)
    
    # 执行前向传播
    outputs = ScaledSoftmax.apply(inputs, scale)
    
    # 创建随机梯度 (保持fp16)
    grad_output = torch.randn_like(outputs).half()
    
    # 计算梯度
    input_grad, scale_grad = torch.autograd.grad(
        outputs,
        [inputs, scale],
        grad_outputs=grad_output,
        retain_graph=True
    )
    
    # 打印结果
    print(f"输入梯度范数: {input_grad.norm().item()}")
    print(f"Scale梯度: {scale_grad.item() if scale_grad is not None else 'None'}")

def simple_mask_func(input, mask):
    """简单的mask函数，直接返回输入"""
    return input

def test_fused_scale_mask_softmax_original():
    print("\n=== 测试原始 FusedScaleMaskSoftmax ===")
    batch_size = 8
    num_heads = 8
    seq_length = 32
    
    # 创建模块
    module = FusedScaleMaskSoftmax(
        input_in_fp16=False,
        input_in_bf16=False,
        attn_mask_type=AttnMaskType.causal,
        scaled_masked_softmax_fusion=True,
        mask_func=simple_mask_func,
        softmax_in_fp32=True,
        scale=1.0,
        use_ssmax=True
    ).cuda()
    
    # 创建输入 (转换为fp16)
    inputs = torch.randn(batch_size, num_heads, seq_length, seq_length,
                        device='cuda', requires_grad=True).half()
    
    # 记录初始scale值
    initial_s = module.s.item()
    
    # 执行前向传播
    outputs = module(inputs, None)
    
    # 创建随机梯度
    grad_output = torch.randn_like(outputs)
    
    # 计算梯度 (包含inputs和module.s)
    grads = torch.autograd.grad(
        outputs,
        [module.s],
        grad_outputs=grad_output,
        retain_graph=True,
        allow_unused=True
    )
    
    s_grad = grads[0] 
    
    # 创建优化器并执行一步更新
    optimizer = torch.optim.Adam([module.s], lr=0.1)
    optimizer.step()
    
    # 手动强制参数更新
    with torch.no_grad():
        module.s.data -= 0.1 * s_grad
    
    # 打印结果
    print(f"初始scale值: {initial_s}")
    print(f"s梯度值: {s_grad.item()}")
    print(f"s更新后值: {module.s.data.item()}")
    print(f"预期更新值: {initial_s - 0.1 * s_grad.item()}")

if __name__ == "__main__":


    test_scaled_upper_triang_masked_softmax()
    test_scaled_masked_softmax()
    test_scaled_softmax()
    test_fused_scale_mask_softmax_original()
