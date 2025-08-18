# Top-P Sampling for MoE Routing

本文档说明了如何在 MoE (Mixture of Experts) 路由中使用 top-p 采样功能。

## 概述

Top-p 采样（也称为核采样）是一种从概率分布中选择最可能选项的方法，它选择累积概率达到阈值 p 的最可能的选项。这种方法比传统的 top-k 选择更加灵活，因为它可以根据概率分布动态调整选择的专家数量。

## 功能特性

1. **动态专家选择**: 根据概率分布动态选择专家，而不是固定选择 top-k 个专家
2. **温度控制**: 通过温度参数控制概率分布的锐度
3. **累积概率阈值**: 通过 top_p_threshold 参数控制选择的累积概率阈值
4. **兼容性**: 与现有的 MoE 路由系统完全兼容

## 配置参数

在 `transformer_config.py` 中添加了以下配置参数：

```python
moe_router_use_top_p: bool = False
"""Enable top-p sampling for MoE routing instead of top-k selection."""

moe_router_top_p_threshold: float = 0.9
"""Cumulative probability threshold for top-p sampling in MoE routing."""

moe_router_temperature: float = 1.0
"""Temperature parameter for top-p sampling in MoE routing."""
```

## 使用方法

### 1. 启用 Top-P 采样

在配置中设置以下参数：

```python
config.moe_router_use_top_p = True
config.moe_router_top_p_threshold = 0.9  # 累积概率阈值
config.moe_router_temperature = 1.0      # 温度参数
```

### 2. 支持的 Router 类型

Top-p 采样支持以下路由类型：
- `aux_loss`: 辅助损失负载均衡
- `seq_aux_loss`: 序列级辅助损失负载均衡
- `none`: 无负载均衡的简单路由

### 3. 支持的评分函数

Top-p 采样支持以下评分函数：
- `softmax`: Softmax 评分函数
- `sigmoid`: Sigmoid 评分函数

## 实现细节

### Top-P 采样算法

```python
def top_p_sampling_batched_all_sequence(logits, top_p=0.9, temperature=1.0):
    """
    Apply Top-p sampling for MoE routing.
    
    :param logits: Logits from router with shape [num_tokens, num_experts]
    :param top_p: Cumulative probability threshold (float)
    :param temperature: Sampling temperature (float)
    :return: Tuple of tensors (selected probabilities, selected indices) for MoE routing
    """
    # Apply temperature
    logits = logits / temperature
    
    # Convert logits to probabilities
    probabilities = torch.softmax(logits, dim=-1)
    
    # Sort probabilities and their indices in descending order
    sorted_probs, sorted_indices = torch.sort(probabilities, descending=True)

    # Compute cumulative probabilities
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
    mask = cumulative_probs > top_p

    # Find the threshold indices
    threshold_indices = mask.long().argmax(dim=-1)
    threshold_mask = torch.nn.functional.one_hot(threshold_indices, num_classes=sorted_indices.size(-1)).bool()
    
    # Mask out probabilities and indices that exceed the threshold
    mask = mask & ~threshold_mask
    sorted_indices = torch.where(mask, -1, sorted_indices)
    sorted_probs = torch.where(mask, 0.0, sorted_probs)
    
    # Return the top-p selected probabilities and their corresponding indices
    return sorted_probs, sorted_indices
```

### 修改的函数

1. **moe_utils.py**:
   - `top_p_sampling_batched_all_sequence()`: 新增的 top-p 采样函数
   - `topk_softmax_with_capacity()`: 添加了 top-p 采样支持
   - `topk_with_shared_experts()`: 添加了 top-p 采样支持

2. **router.py**:
   - `TopKRouter.aux_loss_load_balancing()`: 添加了 top-p 采样支持
   - `TopKRouter.seq_aux_loss_load_balancing()`: 添加了 top-p 采样支持
   - `TopKRouter.routing()`: 添加了 top-p 采样支持
   - `SharedTopKRouter.aux_loss_load_balancing()`: 添加了 top-p 采样支持
   - `SharedTopKRouter.routing()`: 添加了 top-p 采样支持

## 参数调优建议

### Top-P 阈值 (top_p_threshold)
- **0.9**: 默认值，适合大多数场景
- **0.8**: 更保守的选择，减少专家数量
- **0.95**: 更宽松的选择，增加专家数量

### 温度参数 (temperature)
- **1.0**: 默认值，保持原始概率分布
- **0.5**: 使概率分布更尖锐，更倾向于选择高概率专家
- **2.0**: 使概率分布更平滑，增加随机性

## 示例配置

```python
# 启用 top-p 采样
config.moe_router_use_top_p = True
config.moe_router_top_p_threshold = 0.9
config.moe_router_temperature = 1.0

# 其他相关配置
config.moe_router_load_balancing_type = "aux_loss"
config.moe_router_score_function = "softmax"
config.moe_aux_loss_coeff = 1e-2
```

## 优势

1. **动态适应性**: 根据输入动态调整专家选择数量
2. **更好的负载均衡**: 避免固定 top-k 可能导致的负载不均衡
3. **灵活性**: 通过参数调整可以适应不同的任务需求
4. **向后兼容**: 与现有的 MoE 系统完全兼容

## 注意事项

1. **性能影响**: Top-p 采样比 top-k 选择稍微复杂，但性能影响很小
2. **参数调优**: 需要根据具体任务调整 top_p_threshold 和 temperature 参数
3. **负载均衡**: 建议同时使用辅助损失来确保良好的负载均衡

## 测试

可以使用提供的测试脚本验证功能：

```bash
python3 test_top_p_sampling.py
```

测试脚本会验证：
- Top-p 采样的正确性
- 不同参数下的行为
- 概率累积和阈值控制 