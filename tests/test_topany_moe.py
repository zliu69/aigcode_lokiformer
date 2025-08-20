#!/usr/bin/env python3
"""
Top-Any MoE测试脚本

这个脚本用于测试Top-Any门控机制的基本功能。
"""

import torch
import torch.nn as nn
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.moe import TopAnyRouter, MoELayer
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.mlp import MLPSubmodules


def test_gamoe_gate():
    """测试GAMoE门控网络"""
    print("测试GAMoE门控网络...")
    
    from megatron.core.transformer.moe.topany_router import GAMoEGateT
    
    # 创建门控网络
    model_dim = 768
    num_experts = 8
    gate_network = GAMoEGateT(
        model_dim=model_dim,
        num_global_experts=num_experts,
        fp32_gate=False,
        max_expert_num=64,
        adaptive_experts=False,
        init_t=1.0
    )
    
    # 测试输入
    batch_size = 4
    input_tensor = torch.randn(batch_size, model_dim)
    
    # 前向传播
    gate_network.eval()
    with torch.no_grad():
        logits, top_k = gate_network(input_tensor)
    
    print(f"  输入形状: {input_tensor.shape}")
    print(f"  输出logits形状: {logits.shape}")
    print(f"  每个token激活的专家数: {top_k}")
    print(f"  激活专家数范围: {top_k.min().item()} - {top_k.max().item()}")
    
    # 验证输出
    assert logits.shape == (batch_size, 64), f"logits形状错误: {logits.shape}"
    assert top_k.shape == (batch_size,), f"top_k形状错误: {top_k.shape}"
    assert top_k.min() >= 1, f"每个token至少应该激活1个专家"
    assert top_k.max() <= num_experts, f"激活专家数不应超过总专家数"
    
    print("  ✓ GAMoE门控网络测试通过")


def test_topany_router():
    """测试Top-Any路由器"""
    print("测试Top-Any路由器...")
    
    # 创建配置
    config = TransformerConfig(
        num_layers=12,
        hidden_size=768,
        ffn_hidden_size=3072,
        num_attention_heads=12,
        num_moe_experts=8,
        moe_router_type="topany",
        moe_max_expert_num=64,
        moe_adaptive_experts=False,
        moe_gate_init_t=1.0,
        moe_use_optimized_topany=False,
        moe_min_capacity=1,
        moe_router_load_balancing_type="aux_loss",
        moe_token_dispatcher_type="allgather",
        moe_router_dtype="fp32",
        moe_expert_capacity_factor=1.0,
        moe_aux_loss_coeff=0.01,
    )
    
    # 创建路由器
    router = TopAnyRouter(config)
    
    # 测试输入
    batch_size = 4
    seq_len = 8
    input_tensor = torch.randn(batch_size * seq_len, config.hidden_size)
    
    print(f"  输入形状: {input_tensor.shape}")
    
    # 前向传播
    router.eval()
    with torch.no_grad():
        scores, routing_map = router(input_tensor)
    
    print(f"  路由分数形状: {scores.shape}")
    print(f"  路由映射形状: {routing_map.shape}")
    
    # 分析结果
    num_experts = routing_map.shape[1]
    tokens_per_expert = routing_map.sum(dim=0)
    print(f"  每个专家的token数: {tokens_per_expert}")
    
    # 验证输出
    assert scores.shape == (batch_size * seq_len, num_experts), f"scores形状错误: {scores.shape}"
    assert routing_map.shape == (batch_size * seq_len, num_experts), f"routing_map形状错误: {routing_map.shape}"
    assert routing_map.dtype == torch.bool, f"routing_map应该是bool类型: {routing_map.dtype}"
    
    print("  ✓ Top-Any路由器测试通过")


def test_moe_layer():
    """测试MoE层"""
    print("测试MoE层...")
    
    # 创建配置
    config = TransformerConfig(
        num_layers=12,
        hidden_size=768,
        ffn_hidden_size=3072,
        num_attention_heads=12,
        num_moe_experts=8,
        moe_router_type="topany",
        moe_max_expert_num=64,
        moe_adaptive_experts=False,
        moe_gate_init_t=1.0,
        moe_use_optimized_topany=False,
        moe_min_capacity=1,
        moe_router_load_balancing_type="aux_loss",
        moe_token_dispatcher_type="allgather",
        moe_router_dtype="fp32",
        moe_expert_capacity_factor=1.0,
        moe_aux_loss_coeff=0.01,
    )
    
    # 创建专家子模块
    expert_submodules = MLPSubmodules(
        linear_1=nn.Linear,
        linear_2=nn.Linear,
        linear_3=nn.Linear,
    )
    
    # 创建MoE层
    moe_layer = MoELayer(config, submodules=expert_submodules)
    
    # 测试输入
    batch_size = 2
    seq_len = 4
    input_tensor = torch.randn(batch_size, seq_len, config.hidden_size)
    
    print(f"  输入形状: {input_tensor.shape}")
    
    # 前向传播
    moe_layer.eval()
    with torch.no_grad():
        output, mlp_bias = moe_layer(input_tensor)
    
    print(f"  输出形状: {output.shape}")
    print(f"  MLP偏置形状: {mlp_bias.shape if mlp_bias is not None else 'None'}")
    
    # 验证输出
    assert output.shape == input_tensor.shape, f"输出形状应该与输入相同: {output.shape} vs {input_tensor.shape}"
    
    print("  ✓ MoE层测试通过")


def test_optimized_version():
    """测试优化版本"""
    print("测试优化版本...")
    
    # 创建配置
    config = TransformerConfig(
        num_layers=12,
        hidden_size=768,
        ffn_hidden_size=3072,
        num_attention_heads=12,
        num_moe_experts=8,
        moe_router_type="topany",
        moe_max_expert_num=64,
        moe_adaptive_experts=False,
        moe_gate_init_t=1.0,
        moe_use_optimized_topany=True,  # 启用优化版本
        moe_min_capacity=1,
        moe_router_load_balancing_type="aux_loss",
        moe_token_dispatcher_type="allgather",
        moe_router_dtype="fp32",
        moe_expert_capacity_factor=1.0,
        moe_aux_loss_coeff=0.01,
    )
    
    # 创建路由器
    router = TopAnyRouter(config)
    
    # 测试输入
    batch_size = 4
    seq_len = 8
    input_tensor = torch.randn(batch_size * seq_len, config.hidden_size)
    
    # 前向传播
    router.eval()
    with torch.no_grad():
        scores, routing_map = router(input_tensor)
    
    print(f"  优化版本路由映射形状: {routing_map.shape}")
    
    # 验证输出
    assert routing_map.shape == (batch_size * seq_len, config.num_moe_experts), f"routing_map形状错误: {routing_map.shape}"
    
    print("  ✓ 优化版本测试通过")


def main():
    """主测试函数"""
    print("开始Top-Any MoE测试")
    print("=" * 50)
    
    try:
        # 测试各个组件
        test_gamoe_gate()
        test_topany_router()
        test_moe_layer()
        test_optimized_version()
        
        print("\n" + "=" * 50)
        print("所有测试通过！✓")
        
    except Exception as e:
        print(f"\n测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 