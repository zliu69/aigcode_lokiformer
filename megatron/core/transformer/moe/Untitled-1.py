# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""
The file has been adapted from two fairscale files:
 (1) https://github.com/facebookresearch/fairscale/blob/master/fairscale/nn/moe/moe_layer.py
 (2) https://github.com/facebookresearch/fairscale/blob/master/fairscale/nn/moe/top2gate.py
 Git commit hash: 34df606902a240567a0d898037ece55c2f1336cf
 We retain the following license from the original files:
"""

# Copyright (c) Facebook, Inc. and its affiliates. All rights reserved.
#
# This source code is licensed under the BSD license found in the
# LICENSE file in the root directory of this source tree.

from deepspeed.utils.timer import SynchronizedWallClockTimer
from deepspeed.utils import logger
from typing import Callable, Dict, TYPE_CHECKING, Any, Optional, Tuple

import torch
from torch import Tensor
from torch.nn import Module
import torch.nn.functional as F
import numpy as np
from deepspeed.utils import groups
from .mappings import drop_tokens, gather_tokens
from .loss import diverse_and_simple_gate_loss

if TYPE_CHECKING:
    Base = Module[Tensor]
else: 
    Base = Module

uniform_map: Dict[torch.device, Callable] = {}
gumbel_map: Dict[torch.device, Callable] = {}
exp_selection_uniform_map: Dict[torch.device, Callable] = {}

try:
    # To enable Tutel MoE optimizations:
    #   python3 -m pip install --user --upgrade git+https://github.com/microsoft/tutel@v0.1.x
    from tutel import moe as tutel_moe
    TUTEL_INSTALLED = True
except:
    # Fail silently so we don't spam logs unnecessarily if user isn't using tutel
    TUTEL_INSTALLED = False
    pass

# === OURS ===
def get_world_size(group=None):
    try:
        return dist.get_world_size(group)
    except:
        return 1

def simple_all_reduce(input, group=None, op=torch.distributed.ReduceOp.SUM):
    world_size = get_world_size(group)
    if world_size == 1:
        return input
    output = torch.clone(input, memory_format=torch.contiguous_format)
    dist.all_reduce(output, op=op, group=group)
    return output
# === OURS ===

def multiplicative_jitter(x, device: torch.device, epsilon=1e-2):
    """
    Modified from switch transformer paper. mesh transformers
    Multiply values by a random number between 1-epsilon and 1+epsilon.
    Makes models more resilient to rounding errors introduced by bfloat16.
    This seems particularly important for logits.
    Args:
        x: a torch.tensor
        device: torch.device
        epsilon: a floating point value
    Returns:
        a jittered x.
    """
    if epsilon == 0:
        return x
    uniform = uniform_map.get(device)
    if uniform is None:
        uniform = torch.distributions.uniform.Uniform(low=torch.tensor(1.0 - epsilon, device=device),
                                                      high=torch.tensor(1.0 + epsilon,
                                                                        device=device)).rsample  # type: ignore
        uniform_map[device] = uniform
    return x * uniform(x.shape)


def gumbel_rsample(shape: Tuple, device: torch.device) -> Tensor:
    gumbel = gumbel_map.get(device)
    if gumbel is None:
        one = torch.tensor(1.0, device=device)
        zero = torch.tensor(0.0, device=device)
        gumbel = torch.distributions.gumbel.Gumbel(zero, one).rsample  # type: ignore
        gumbel_map[device] = gumbel
    return gumbel(shape)


from deepspeed import comm as dist

# einsum dimensions: (g)roup, (s)equence, (e)xpert, (m)odel, (c)apacity
# See https://arxiv.org/pdf/2006.16668.pdf for details.


# Based on https://github.com/pytorch/pytorch/pull/40762
class _AllToAll(torch.autograd.Function):

    @staticmethod
    def forward(
            ctx: Any,
            # TODO: replace with DS process group
            group: torch.distributed.ProcessGroup,
            input: Tensor) -> Tensor:  # type: ignore
        ctx.group = group
        input = input.contiguous()
        output = torch.empty_like(input)
        dist.all_to_all_single(output, input, group=group)
        return output

    @staticmethod
    def backward(ctx: Any, *grad_output: Tensor) -> Tuple[None, Tensor]:
        return (None, _AllToAll.apply(ctx.group, *grad_output))


# einsum rewrites are on par or more performant
# switch can be bubbled up in future
USE_EINSUM = True


# einsum dimensions: (g)roup, (s)equence, (e)xpert, (m)odel, (c)apacity
# See https://arxiv.org/pdf/2006.16668.pdf for details.
def einsum(rule, a, b):
    if USE_EINSUM:
        return torch.einsum(rule, a, b)
    elif rule == 's,se->se':
        return a.reshape(a.shape[0], -1) * b
    elif rule == 'se,sc->sec':
        return a.unsqueeze(2) * b.unsqueeze(1)
    elif rule == 'se,se->s':
        return torch.bmm(a.unsqueeze(1), b.unsqueeze(2)).reshape(-1)
    elif rule == 'sec,sm->ecm':
        s = a.shape[0]
        e = a.shape[1]
        c = a.shape[2]
        m = b.shape[1]
        return torch.matmul(a.reshape(s, -1).t(), b).reshape(e, c, m)
    elif rule == 'sec,ecm->sm':
        return torch.matmul(a.reshape(a.shape[0], -1), b.reshape(-1, b.shape[-1]))
    elif rule == 'ks,ksm->sm':
        k = b.shape[0]
        s = b.shape[1]
        m = b.shape[2]
        # [k, s] -> [s, k] -> [s, 1, k]
        a = a.t().unsqueeze(1)
        # [k,s,m] -> [k, sm] -> [sm, k] -> [s, m, k]
        b = b.reshape(k, -1).t().reshape(s, m, k)
        # bmm([s, 1, k], [s, m, k]^t) -> [s, m, 1]
        return torch.bmm(a, b.transpose(1, 2)).squeeze(2)
    else:
        return torch.einsum(rule, a, b)


# The following functions are extracted and scripted
# because otherwise during a torch.jit.trace, the non-Tensor
# values used in the calculations get recorded as constants.
# torch.jit.script coerces them into Tensors and preserves
# their dynamic shapes. This enables ONNX export.
# We can't script the entire top1gating function because it
# includes stateful caching logic which is incompatible with ONNX.


@torch.jit.script
def _capacity(gates: Tensor, capacity_factor: Tensor, min_capacity: Tensor) -> Tensor:
    # gates has shape of SE
    num_tokens = gates.shape[0]
    num_experts = gates.shape[1]
    # to(torch.int64) works around a bug in torch.onnx.export:
    # it should cast k to int64 when converting torch.topk but it doesn't.
    capacity = torch.ceil((num_tokens / num_experts) * capacity_factor).to(torch.int64)
    if capacity < min_capacity:
        capacity = min_capacity.to(torch.int64)
    return capacity


@torch.jit.script
def _top_idx(source, k):
    return torch.topk(source, k=k, dim=0)[1]


@torch.jit.script
def _one_hot_to_float(x, num_classes):
    return F.one_hot(x, num_classes=num_classes).float()


def top1gating(logits: Tensor,
               capacity_factor: float,
               min_capacity: int,
               used_token: Tensor = None,
               noisy_gate_policy: Optional[str] = None,
               drop_tokens: bool = True,
               use_rts: bool = True,
               use_tutel: bool = False) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Implements Top1Gating on logits."""
    if noisy_gate_policy == 'RSample':
        logits_w_noise = logits + gumbel_rsample(logits.shape, device=logits.device)
    # everything is in fp32 in this function
    gates = F.softmax(logits, dim=1)

    capacity = _capacity(gates, torch.tensor(capacity_factor), torch.tensor(min_capacity))

    # Create a mask for 1st's expert per token
    # noisy gating
    indices1_s = torch.argmax(logits_w_noise if noisy_gate_policy == 'RSample' else gates, dim=1)
    num_experts = int(gates.shape[1])
    mask1 = F.one_hot(indices1_s, num_classes=num_experts)

    # mask only used tokens
    if used_token is not None:
        mask1 = einsum("s,se->se", used_token, mask1)

    # gating decisions
    exp_counts = torch.sum(mask1, dim=0).detach().to('cpu')

    # if we don't want to drop any tokens
    if not drop_tokens:
        new_capacity = torch.max(exp_counts).to(logits.device)
        dist.all_reduce(new_capacity, op=dist.ReduceOp.MAX, group=dist.get_world_group())
        capacity = new_capacity

    # Compute l_aux
    me = torch.mean(gates, dim=0)
    ce = torch.mean(mask1.float(), dim=0)
    l_aux = torch.sum(me * ce) * num_experts

    # Random Token Selection
    if use_rts:
        uniform = exp_selection_uniform_map.get(logits.device)
        if uniform is None:
            uniform = torch.distributions.uniform.Uniform(low=torch.tensor(0.0, device=logits.device),
                                                          high=torch.tensor(1.0, device=logits.device)).rsample
            exp_selection_uniform_map[logits.device] = uniform

        mask1_rand = mask1 * uniform(mask1.shape)
    else:
        mask1_rand = mask1

    assert logits.shape[
        0] >= min_capacity, "No. of tokens (batch-size) should be greater than min_capacity. Either set min_capacity to 0 or increase your batch size."

    top_idx = _top_idx(mask1_rand, capacity)

    new_mask1 = mask1 * torch.zeros_like(mask1).scatter_(0, top_idx, 1)
    mask1 = new_mask1

    if use_tutel:
        # Tutel doesn't support index values masked with zero
        # so we need to replace masked indices with -1
        indices_mask = mask1.sum(dim=1) * num_experts - 1
        indices1_s = torch.min(indices1_s, indices_mask)

    # Compute locations in capacity buffer
    if use_tutel:
        locations1 = tutel_moe.fast_cumsum_sub_one(mask1)
    else:
        locations1 = torch.cumsum(mask1, dim=0) - 1

    if use_tutel:
        gates1_s = (gates * mask1).sum(dim=1)
        locations1_s = torch.sum(locations1 * mask1, dim=1)
        return l_aux, capacity, num_experts, [
            indices1_s,
        ], [
            locations1_s,
        ], [
            gates1_s,
        ], exp_counts

    # Store the capacity location for each token
    locations1_s = torch.sum(locations1 * mask1, dim=1)

    # Normalize gate probabilities
    mask1_float = mask1.float()
    gates = gates * mask1_float

    locations1_sc = _one_hot_to_float(locations1_s, capacity)
    combine_weights = einsum("se,sc->sec", gates, locations1_sc)

    dispatch_mask = combine_weights.bool()

    return l_aux, combine_weights, dispatch_mask, exp_counts


def top2gating(logits: Tensor, capacity_factor: float, min_capacity: int) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Implements Top2Gating on logits."""
    # everything is in fp32 in this function
    gates = F.softmax(logits, dim=1)

    capacity = _capacity(gates, torch.tensor(capacity_factor * 2), torch.tensor(min_capacity))

    # Create a mask for 1st's expert per token
    indices1_s = torch.argmax(gates, dim=1)
    num_experts = int(gates.shape[1])
    mask1 = F.one_hot(indices1_s, num_classes=num_experts)

    # Create a mask for 2nd's expert per token using Gumbel-max trick
    # https://timvieira.github.io/blog/post/2014/07/31/gumbel-max-trick/
    logits_w_noise = logits + gumbel_rsample(logits.shape, device=logits.device)
    # Replace top-expert with min value
    logits_except1 = logits_w_noise.masked_fill(mask1.bool(), float("-inf"))
    indices2_s = torch.argmax(logits_except1, dim=1)
    mask2 = F.one_hot(indices2_s, num_classes=num_experts)

    # Compute locations in capacity buffer
    locations1 = torch.cumsum(mask1, dim=0) - 1
    locations2 = torch.cumsum(mask2, dim=0) - 1
    # Update 2nd's location by accounting for locations of 1st
    locations2 += torch.sum(mask1, dim=0, keepdim=True)

    # gating decisions
    exp_counts = torch.sum(mask1, dim=0).detach().to('cpu')

    # Compute l_aux
    me = torch.mean(gates, dim=0)
    ce = torch.mean(mask1.float(), dim=0)
    l_aux = torch.mean(me * ce) * num_experts * num_experts

    # Remove locations outside capacity from mask
    mask1 *= torch.lt(locations1, capacity)
    mask2 *= torch.lt(locations2, capacity)

    # Store the capacity location for each token
    locations1_s = torch.sum(locations1 * mask1, dim=1)
    locations2_s = torch.sum(locations2 * mask2, dim=1)

    # Normalize gate probabilities
    mask1_float = mask1.float()
    mask2_float = mask2.float()
    gates1_s = einsum("se,se->s", gates, mask1_float)
    gates2_s = einsum("se,se->s", gates, mask2_float)
    denom_s = gates1_s + gates2_s
    # Avoid divide-by-zero
    denom_s = torch.clamp(denom_s, min=torch.finfo(denom_s.dtype).eps)
    gates1_s /= denom_s
    gates2_s /= denom_s

    # Calculate combine_weights and dispatch_mask
    gates1 = einsum("s,se->se", gates1_s, mask1_float)
    gates2 = einsum("s,se->se", gates2_s, mask2_float)
    locations1_sc = _one_hot_to_float(locations1_s, capacity)
    locations2_sc = _one_hot_to_float(locations2_s, capacity)
    combine1_sec = einsum("se,sc->sec", gates1, locations1_sc)
    combine2_sec = einsum("se,sc->sec", gates2, locations2_sc)
    combine_weights = combine1_sec + combine2_sec
    dispatch_mask = combine_weights.bool()

    return l_aux, combine_weights, dispatch_mask, exp_counts

# === OURS ===
def topanygating(logits: Tensor, capacity_factor: float, min_capacity: int, K: Tensor, gate_tensor=None, expert_mask=None, ep_group=None) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    实现Top-Any门控机制，允许每个token激活任意数量的专家
    这是DynMoE系统的核心门控算法，支持动态专家选择
    
    参数:
        logits: 门控网络的输出logits，形状为 [tokens, experts]
        capacity_factor: 容量因子，控制专家容量
        min_capacity: 最小容量要求
        K: 每个token激活的专家数量，形状为 [tokens]
        gate_tensor: 门控张量，用于计算多样性损失
        expert_mask: 专家掩码，标识哪些专家是活跃的
        ep_group: 专家并行组
    """
    # 所有计算都在fp32精度下进行
    gates = logits
    max_K = max(K)  # 最大激活专家数
    max_K = max(max_K, 1)  # 确保至少为1
    average_K = sum(K) / len(K)  # 平均激活专家数

    # 为每个token创建k个专家的掩码
    # 使用贪心算法：每次选择logits最大的专家
    logits_except_pre = logits + 0.0  # 复制logits避免修改原数据
    masks = []  # 存储每个k值的专家掩码
    num_experts = int(gates.shape[1])

    # 迭代选择top-k专家
    for k in range(max_K):
        # 选择当前logits最大的专家
        indicesk_s = torch.argmax(logits_except_pre, dim=1)
        # 创建one-hot掩码
        mask_k = F.one_hot(indicesk_s, num_classes=num_experts)
        # 只保留需要激活k个专家的token的掩码
        mask_k = (mask_k.T * (K > k)).T
        masks.append(mask_k)
        # 将已选择的专家logits设为负无穷，避免重复选择
        logits_except_pre = logits_except_pre.masked_fill(mask_k.bool(), float("-inf"))

    # 计算每个专家在容量缓冲区中的位置
    # 这是为了确定token在专家中的具体位置
    locations = []
    pre_locations = torch.zeros(num_experts).to(masks[0].device)  # 累积位置计数

    for mask in masks:
        # 计算每个专家当前token的位置
        locationsk = torch.cumsum(mask, dim=0) - 1
        # 加上之前的位置偏移
        locationsk += pre_locations.int()
        # 更新累积位置计数
        pre_locations += torch.sum(mask, dim=0)
        locations.append(locationsk)

    # 动态计算所需容量
    new_capacity = torch.max(pre_locations).to(logits.device).int() 
    # 在所有进程间同步最大容量
    dist.all_reduce(new_capacity, op=dist.ReduceOp.MAX, group=dist.get_world_group())
    capacity = new_capacity

    # 专家使用统计（用于负载均衡）
    exp_counts = torch.sum(masks[0], dim=0).detach().to('cpu')

    # 计算辅助损失（load balance loss）
    if gate_tensor is None or expert_mask is None:
        # 标准负载均衡损失
        me = torch.mean(gates, dim=0)  # 平均门控概率
        ce = torch.mean(masks[0].float(), dim=0)  # 平均选择概率
        l_aux = torch.mean(me * ce) * num_experts * num_experts
    else:
        # 使用自定义的多样性损失
        l_aux = diverse_and_simple_gate_loss(gate_tensor, expert_mask)

    # 移除超出容量的位置（Dropless模式，可以优化）
    for i in range(len(masks)):
        masks[i] *= torch.lt(locations[i], capacity)

    # 存储每个token在容量缓冲区中的位置
    locations_s = [torch.sum(locations[i] * masks[i], dim=1) for i in range(len(masks))]

    # 归一化门控概率
    masks_float = [mask.float() for mask in masks]
    gates_s = [einsum("se,se->s", gates, mask_float) for mask_float in masks_float]
    denom_s = sum(gates_s)  # 总概率

    # 避免除零错误
    denom_s = torch.clamp(denom_s, min=torch.finfo(denom_s.dtype).eps)
    gates_s = [gate_s / denom_s for gate_s in gates_s]

    # 初始化组合权重张量
    combine_weights = torch.zeros_like(gates).unsqueeze(-1).expand(-1, -1, capacity.item())

    # 计算组合权重
    for gatesk_s, maskk_float, locationsk_s in zip(gates_s, masks_float, locations_s):
        gatessk = torch.einsum("s,se->se", gatesk_s, maskk_float)
        locationsk_sc = _one_hot_to_float(locationsk_s, capacity)
        combinesk_sec = torch.einsum("se,sc->sec", gatessk, locationsk_sc)
        combine_weights = combine_weights.add(combinesk_sec)

    # 创建分发掩码
    dispatch_mask = combine_weights.bool()

    return l_aux, combine_weights, dispatch_mask, exp_counts

def topanygating_opt(logits: Tensor, capacity_factor: float, min_capacity: int, K: Tensor, gate_tensor=None, expert_mask=None, ep_group=None) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    优化的Top-Any门控实现
    这个版本更高效，直接使用门控分数作为掩码，避免了复杂的top-k选择过程
    """
    
    gates = logits
    # 直接将门控分数转换为整数掩码（0或1）
    mask = gates.int()
    exp_counts = torch.sum(mask, dim=0).detach().to('cpu')

    # 动态计算容量
    new_capacity = torch.max(exp_counts).to(logits.device)
    dist.all_reduce(new_capacity, op=dist.ReduceOp.MAX, group=dist.get_world_group())
    capacity = new_capacity

    num_experts = int(gates.shape[1])

    # 计算辅助损失
    if gate_tensor is None or expert_mask is None:
        me = torch.mean(gates, dim=0)
        ce = torch.mean(mask.float(), dim=0)
        l_aux = torch.mean(me * ce) * num_experts * num_experts
    else:
        # 负载均衡 + 效率损失
        non_zero_mask = torch.sum(gates, dim=1) > 0  # 掩码没有激活任何专家的token
        if non_zero_mask.sum() != 0:
            normalized_gates = gates[non_zero_mask]
            normalized_gates = normalized_gates / (torch.sum(normalized_gates, dim=1, keepdim=True))
            me = torch.mean(normalized_gates, dim=0)
            ce = torch.mean(mask[non_zero_mask].float(), dim=0)
            load_balance_loss = torch.mean(me * ce) * num_experts * num_experts
        else:
            load_balance_loss = 0
        efficiency_loss = torch.mean(gates)  # 效率损失，鼓励使用更多专家
        
        l_aux = diverse_and_simple_gate_loss(gate_tensor, expert_mask) \
                                            + load_balance_loss + efficiency_loss

    # 计算每个token在专家中的位置
    locations1 = torch.cumsum(mask, dim=0)  # 样本 * 专家
    # 使用模运算确保位置索引为正数
    locations1_s = ((locations1 * mask) - 1 ) % (capacity + 1)

    # 根据激活的专家数量归一化门控分数
    gates /= torch.clamp(K, min=1).unsqueeze(1)

    # 创建位置编码
    locations1_sc = _one_hot_to_float(locations1_s, capacity + 1)  # (样本, 专家, 容量 + 1) 
    # 计算组合权重，排除最后一个位置（容量+1）
    combine_weights = einsum("se,sec->sec", gates, locations1_sc[:,:,:-1])  # (样本, 专家, 容量)

    dispatch_mask = combine_weights.bool()

    return l_aux, combine_weights, dispatch_mask, exp_counts
# === OURS ===

# === OURS ===
class GAMoEGateBackward(torch.autograd.Function):
    """
    自定义梯度函数，用于绕过sign操作的梯度计算
    sign操作在反向传播时梯度为0，这里我们直接传递梯度
    """
    @staticmethod
    def forward(ctx: Any, scores: Tensor):
        # 前向传播：应用sign函数
        signed_scores = torch.sign(scores)
        return signed_scores

    @staticmethod
    def backward(ctx:Any, grad_output: Tensor):
        # 反向传播：直接传递梯度，不进行sign的梯度计算
        return grad_output
# === OURS ===

# === OURS ===

class GAMoEGateT(torch.nn.Module):
    """
    门控自适应混合专家（GAMoE）门控网络
    这是DynMoE系统的核心门控模块，支持动态专家数量调整
    """
    def __init__(self, model_dim, num_global_experts, fp32_gate=False, max_expert_num=64, adaptive_experts=False, init_t=1.0):
        super().__init__()
        self.expert_num = num_global_experts
        # 相似度矩阵：用于计算输入与专家的相似度
        # 使用正交初始化，确保专家之间的多样性
        self.register_parameter('sim_matrix', torch.nn.Parameter(torch.nn.init.orthogonal_(torch.empty(max_expert_num, model_dim, dtype=torch.float32)).T.contiguous(), requires_grad=True))
        
        # 门控阈值：控制每个专家的激活阈值
        self.register_parameter('gates', torch.nn.Parameter(torch.zeros(size=(max_expert_num,)), requires_grad=True))
        
        # 专家掩码：标识哪些专家是活跃的，支持动态专家数量
        self.register_parameter('experts_mask', torch.nn.Parameter(torch.zeros(size=(max_expert_num,)), requires_grad=False))
        
        # 温度参数：控制门控的锐度
        self.register_parameter('temperature', torch.nn.Parameter(torch.log(torch.full([1], 1.0 / init_t, dtype=torch.float32)), requires_grad=False))
        
        # 温度上限：防止温度过高导致门控过于尖锐
        self.clamp_max = torch.log(torch.tensor(1. / 0.01, dtype=torch.float32)).item()

        # 初始化专家掩码：前num_global_experts个专家为活跃状态
        self.experts_mask.requires_grad_(False)
        self.experts_mask[:num_global_experts] = 1.0
        
        self.fp32_gate = fp32_gate
        self.max_expert_num = max_expert_num
        self.adaptive_experts = adaptive_experts

    def forward(self, x):
        """
        前向传播：计算门控分数和每个token激活的专家数量
        
        参数:
            x: 输入张量，形状为 [batch_size, model_dim]
            
        返回:
            logits: 门控分数，形状为 [batch_size, max_expert_num]
            top_k: 每个token激活的专家数量，形状为 [batch_size]
        """
        # 精度处理
        if self.fp32_gate:
            x = x.float()
            sim_matrix = self.sim_matrix.float()
            gates = self.gates.float()
        else:
            sim_matrix = self.sim_matrix
            gates = self.gates
        
        # 计算温度缩放因子
        logit_scale = torch.clamp(self.temperature, max=self.clamp_max).exp()
        
        # 计算输入与专家的相似度
        # 使用余弦相似度：归一化后计算点积
        logits = torch.sigmoid(torch.matmul(F.normalize(x, dim=1),
                              F.normalize(sim_matrix, dim=0)) * logit_scale)
        # 应用专家掩码，只保留活跃专家
        logits = logits * self.experts_mask
        
        # 计算门控阈值
        gates = torch.sigmoid(self.gates * logit_scale)
        
        if self.training:
            # 训练模式：使用ReLU和sign函数进行门控
            logits = F.relu(logits - gates)  # 减去阈值，只保留正值
            logits = GAMoEGateBackward.apply(logits)  # 应用sign函数但保持梯度
            top_k = torch.sum(logits > 0, dim=1).to(torch.int)  # 计算激活的专家数量
        else:
            # 推理模式：更稳定的门控策略
            new_logits = F.relu(logits - gates)
            new_logits = GAMoEGateBackward.apply(new_logits)
            
            top_k = torch.sum(new_logits > 0, dim=1).to(torch.int)

            # 处理没有激活任何专家的token
            # 为这些token选择相似度最高的专家
            mask = (torch.sum(new_logits, dim=1) == 0).to(torch.int).repeat(logits.shape[1]).reshape(logits.shape[1], -1).T
            max_index = torch.argmax(logits, dim=1)
            one_hot = F.one_hot(max_index, num_classes=logits.shape[1])
            logits = mask * one_hot + new_logits
            
            # 确保每个token至少激活一个专家
            top_k = torch.max(top_k, torch.ones(top_k.shape).to(top_k.device)).to(torch.int)

        return logits, top_k

# === OURS ===

class TopKGate(Module):
    """
    Top-K门控模块，实现了GShard论文中描述的Top-2门控机制
    支持Top-1、Top-2和Top-Any（动态）门控策略
    
    使用示例:
        gate = TopKGate(model_dim, num_experts)
        l_aux, combine_weights, dispatch_mask = gate(input)

    参考论文: https://arxiv.org/pdf/2006.16668.pdf

    参数:
        model_dim (int): 模型嵌入维度大小
        num_experts (int): 模型中的专家数量
        k (int): 门控策略，1=Top-1, 2=Top-2, -1=Top-Any（动态）
        capacity_factor (float): 容量因子，控制专家容量
        eval_capacity_factor (float): 评估时的容量因子
        min_capacity (int): 最小容量要求
        noisy_gate_policy (str): 噪声门控策略
        drop_tokens (bool): 是否丢弃超出容量的token
        use_rts (bool): 是否使用随机token选择
        max_expert_num (int): 最大专家数量（用于动态门控）
        ep_group: 专家并行组
    """

    wg: torch.nn.Linear

    def __init__(self,
                 model_dim: int,
                 num_experts: int,
                 k: int = 1,
                 capacity_factor: float = 1.0,
                 eval_capacity_factor: float = 1.0,
                 min_capacity: int = 8,
                 noisy_gate_policy: Optional[str] = None,
                 drop_tokens: bool = True,
                 use_rts: bool = True,
                 max_expert_num: int = 4,  # OURS
                 ep_group = None  # OURS
                 ) -> None:
        super().__init__()

        # 目前只支持top-1、top-2和top-Any门控
        if k != 1 and k != 2 and k != -1:
            raise ValueError('Only top-1, top-2, and top-Any gatings are supported.')
        
        # OURS: 根据门控策略选择不同的门控网络
        self.k = k
        if k == 1 or k == 2:
            # 标准Top-K门控：使用线性层
            self.wg = torch.nn.Linear(model_dim, num_experts, bias=False).float()
        else:
            # Top-Any门控：使用GAMoE门控网络
            assert max_expert_num >= num_experts, f"Number of experts ({num_experts}) should be less than max number of experts ({max_expert_num})"
            self.wg = GAMoEGateT(model_dim, num_experts, max_expert_num=max_expert_num, fp32_gate=True, adaptive_experts=True, init_t=1.0)
        
        # 门控参数
        self.capacity_factor = capacity_factor  # 容量因子
        self.eval_capacity_factor = eval_capacity_factor  # 评估时容量因子
        self.min_capacity = min_capacity  # 最小容量
        self.noisy_gate_policy = noisy_gate_policy  # 噪声门控策略
        self.timers = SynchronizedWallClockTimer()  # 性能计时器
        self.wall_clock_breakdown = False
        self.gate_time = 0.0  # 门控计算时间
        self.drop_tokens = drop_tokens  # 是否丢弃token
        self.use_rts = use_rts  # 是否使用随机token选择
        
        # OURS: 动态门控相关参数
        self.max_expert_num = max_expert_num  # 最大专家数量
        self.record_routing = False  # 是否记录路由信息
        self.ep_group = ep_group  # 专家并行组
        self.total_tokens = None  # 总token数量
        
    # === OURS === 
    def begin_record_routing(self):
        """开始记录路由信息，用于动态专家调整"""
        self.reset_record_routing()
        self.record_routing = True

    def end_record_routing(self):
        """结束记录路由信息"""
        self.record_routing = False
    
    def reset_record_routing(self):
        """重置路由记录"""
        if not isinstance(self.wg, GAMoEGateT):
            raise ValueError('Only support GAMoE for record routing!')
        self.routing_records = None  # 路由记录
        self.sample_records = None  # 样本记录
    # === OURS ===

    def forward(self,
                input: torch.Tensor,
                used_token: torch.Tensor = None,
                use_tutel: bool = False) -> Tuple[Tensor, Tensor, Tensor]:  # type: ignore
        """
        前向传播：计算门控决策
        
        参数:
            input: 输入张量
            used_token: 使用的token掩码
            use_tutel: 是否使用Tutel优化
            
        返回:
            gate_output: 门控输出，包含辅助损失、组合权重、分发掩码等
        """

        if self.wall_clock_breakdown:
            self.timers('TopKGate').start()
        
        # OURS: 精度处理
        if isinstance(self.wg, torch.nn.Linear) and self.wg.weight.dtype != torch.float32:
            self.wg = self.wg.float()
        input_fp32 = input.float()
        
        # 输入抖动：提高模型对舍入误差的鲁棒性
        if self.noisy_gate_policy == 'Jitter' and self.training:
            input_fp32 = multiplicative_jitter(input_fp32, device=input.device)
        
        # OURS: 根据门控网络类型计算logits
        if isinstance(self.wg, torch.nn.Linear):
            # 标准线性门控
            logits = self.wg(input_fp32)
            top_K = self.k
        else:
            # GAMoE门控：返回logits和每个token激活的专家数量
            logits, top_K = self.wg(input_fp32)
            
        # OURS: 记录路由信息（仅支持GAMoE）
        if self.record_routing:
            assert isinstance(self.wg, GAMoEGateT)
            
            # 记录每个专家的使用次数
            current_routing_records = torch.sum(torch.sign(logits), dim=0)
            if self.routing_records is None:
                self.routing_records = current_routing_records
            else:
                self.routing_records += current_routing_records

            # 记录总token数量
            if self.total_tokens is None:
                self.total_tokens = logits.shape[0]
            else:
                self.total_tokens += logits.shape[0]
            
            # 记录未路由样本的特征（用于添加新专家）
            sample_routing = torch.sum(torch.sign(logits), dim=1)
            samples_not_routing = input_fp32[sample_routing == 0]
            if len(samples_not_routing) > 0:
                current_sample_records = torch.sum(samples_not_routing, dim=0)
                if self.sample_records is None:
                    self.sample_records = current_sample_records
                else:
                    self.sample_records += current_sample_records
            elif self.sample_records is None:
                self.sample_records = torch.zeros(input_fp32[0].shape).to(input_fp32[0].device)
        
        # 根据门控策略选择相应的门控算法
        if self.k == 1:
            # Top-1门控
            gate_output = top1gating(logits, self.capacity_factor if self.training else self.eval_capacity_factor,
                                     self.min_capacity, used_token, self.noisy_gate_policy if self.training else None,
                                     self.drop_tokens, self.use_rts, use_tutel)

        elif self.k == 2:
            # Top-2门控
            gate_output = top2gating(logits, self.capacity_factor if self.training else self.eval_capacity_factor,
                                     self.min_capacity)
        # OURS: Top-Any门控（动态）
        elif isinstance(self.wg, GAMoEGateT):
            gate_output = topanygating_opt(logits, self.capacity_factor if self.training else self.eval_capacity_factor,
                                     self.min_capacity, top_K, self.wg.sim_matrix, self.wg.experts_mask, self.ep_group)
        else:
            raise ValueError('invaild k')

        if self.wall_clock_breakdown:
            self.timers('TopKGate').stop()
            self.gate_time = self.timers('TopKGate').elapsed(reset=False)

        return gate_output


class MOELayer(Base):
    """
    混合专家层（MOE Layer）模块，实现了GShard论文中描述的混合专家机制
    这是DynMoE系统的核心层，支持动态专家数量调整和高效的分布式计算
    
    使用示例:
        gate = TopKGate(model_dim, num_experts)
        moe = MOELayer(gate, expert)
        output = moe(input)
        l_aux = moe.l_aux

    参考论文: https://arxiv.org/pdf/2006.16668.pdf

    参数:
        gate (torch.nn.Module): 门控网络，负责决定token路由到哪些专家
        expert (torch.nn.Module): 专家网络，实际的神经网络层
    """

    def __init__(self,
                 gate: Module,
                 experts: Module,
                 ep_group_name,
                 ep_size,
                 num_local_experts: int,
                 use_tutel: bool = False) -> None:
        super().__init__()
        self.gate = gate  # 门控网络
        self.experts = experts  # 专家网络
        self.ep_group = None  # 专家并行组
        self.ep_size = ep_size  # 专家并行大小
        self.ep_group_name = ep_group_name  # 专家并行组名称
        self.num_local_experts = num_local_experts  # 本地专家数量
        
        # 性能计时器
        self.time_falltoall = 0.0  # 前向all-to-all通信时间
        self.time_salltoall = 0.0  # 反向all-to-all通信时间
        self.time_moe = 0.0  # 总MOE计算时间
        self.timers = SynchronizedWallClockTimer()
        self.wall_clock_breakdown = False

        # Tutel优化支持（仅支持top-1门控）
        self.use_tutel = use_tutel and TUTEL_INSTALLED and gate.k == 1

        if self.use_tutel:
            logger.info('Using Tutel optimizations.')
        elif use_tutel and not TUTEL_INSTALLED:
            logger.warning("Tutel optimization requested but not installed. "
                           "Proceeding without Tutel.")
        elif use_tutel and TUTEL_INSTALLED and gate.k != 1:
            logger.warning("To enable Tutel optimization, use top-1 instead of top-2 gate. "
                           "Proceeding without Tutel.")

    def _set_ep_group(self, ep_group):
        """设置专家并行组"""
        self.ep_group = ep_group
        self.gate.ep_group = ep_group  # 同时设置门控网络的专家并行组

    # === OURS ===
    def begin_record_routing(self):
        """开始记录路由信息，用于动态专家调整"""
        self.gate.begin_record_routing()

    def end_record_routing(self):
        """结束记录路由信息"""
        self.gate.end_record_routing()

    def remove_experts(self):
        """
        移除使用率低的专家
        基于路由记录，将使用率低于阈值的专家标记为非活跃状态
        """
        assert self.gate.record_routing, "must record routing before removing experts"
        assert isinstance(self.gate.wg, GAMoEGateT), "gate network must have experts mask to allow adaptive process"

        if self.gate.routing_records is None:
            return
        
        # 在所有专家并行进程间同步路由记录
        routing_records = simple_all_reduce(self.gate.routing_records, self.ep_group)

        # 根据路由记录更新专家掩码
        # 如果某个专家的使用次数为负（低于阈值），则将其标记为非活跃
        signed_routing_records = torch.sign(routing_records)
        updated_experts_mask = self.gate.wg.experts_mask * signed_routing_records
        self.gate.wg.experts_mask.data = updated_experts_mask.to(self.gate.wg.experts_mask.device)
        self.gate.wg.experts_mask.data = updated_experts_mask

    def add_experts(self):
        """
        添加新的专家
        基于未路由样本的特征，激活新的专家来处理这些样本
        """
        assert self.gate.record_routing, "must record routing before adding experts"
        assert isinstance(self.gate.wg, GAMoEGateT), "gate network must have experts mask to allow adaptive process"
        
        # 在所有专家并行进程间同步样本记录
        self.gate.sample_records = simple_all_reduce(self.gate.sample_records, self.ep_group)
        
        # 如果没有未路由的样本，不需要添加专家
        if sum(self.gate.sample_records) == 0:
            return
        
        # 归一化样本记录，用作新专家的相似度矩阵
        normalized_sample_records = self.gate.sample_records / torch.norm(self.gate.sample_records)

        # 选择一个非活跃的专家进行激活
        non_active_experts = needp.argwhere(self.gate.wg.experts_mask.cpu().numpy() == 0)
        if len(non_active_experts) > 0:
            new_expert_index = non_active_experts[0][0]
            # 激活专家
            self.gate.wg.experts_mask.data[new_expert_index] = 1.0
            # 设置新专家的相似度矩阵为归一化的样本特征
            self.gate.wg.sim_matrix.data[:, new_expert_index] = normalized_sample_records.data
            # 初始化新专家的门控阈值为0
            self.gate.wg.gates.data[new_expert_index] = torch.tensor(0.0)
    
    def adaptive_update_experts(self):
        """
        自适应更新专家数量
        结合移除和添加操作，实现动态专家数量调整
        """
        before_num = self.gate.wg.expert_num
        self.remove_experts()  # 移除使用率低的专家
        self.add_experts()     # 添加新的专家
        # 更新活跃专家数量
        self.gate.wg.expert_num = int(sum(self.gate.wg.experts_mask))
        end_num = self.gate.wg.expert_num
        # print('Adaptive update: From {} experts -> {} experts'.format(before_num, end_num))
        
    # === OURS ===

    def forward(self, *input: Tensor, **kwargs: Any) -> Tensor:
        """
        前向传播：实现GShard论文中的算法2
        
        这是MOE层的核心计算流程：
        1. 门控：决定每个token路由到哪些专家
        2. 分发：将token分发到相应的专家
        3. 计算：专家网络处理输入
        4. 组合：将专家输出组合成最终结果
        """

        if self.wall_clock_breakdown:
            self.timers('moe').start()

        # 实现GShard论文中的算法2
        d_model = input[0].shape[-1]  # 模型维度

        # 将输入重塑为S个token，丢弃序列维度
        # 重塑为G组，使每组可以均匀分布token
        reshaped_input = input[0].reshape(-1, d_model)

        # 门控阶段：计算路由决策
        if self.use_tutel:
            # 使用Tutel优化的门控
            self.l_aux, C, E, indices_, locations_, gates_, self.exp_counts = self.gate(reshaped_input, input[1], True)
            S, M = reshaped_input.size(0), reshaped_input.size(1)

            if not hasattr(self, '_tutel_dispatcher'):
                self._tutel_dispatcher = tutel_moe.fast_dispatcher(E, C, M, dispatch_dtype=reshaped_input.dtype)
            self._tutel_dispatcher.update(indices_, locations_, gates_, capacity=C)
            dispatched_input = self._tutel_dispatcher.encode(reshaped_input)
        else:
            # 标准门控实现
            self.l_aux, combine_weights, dispatch_mask, self.exp_counts = self.gate(reshaped_input, input[1])
            # 根据分发掩码将token分发到专家
            dispatched_input = einsum("sec,sm->ecm", dispatch_mask.type_as(input[0]), reshaped_input)

        # 前向all-to-all通信阶段
        if self.wall_clock_breakdown:
            self.timers('falltoall').start()

        if groups._get_expert_model_parallel_world_size() == 1:
            # 如果非专家部分是张量并行的，会在张量并行rank上创建重复的token
            # 由于我们的专家不是张量并行的，需要删除这些重复项以确保正确性
            # 这也作为通信优化，减少all-to-all通信量
            dispatched_input = drop_tokens(dispatched_input, dim=1)

        # 执行all-to-all通信，将token分发到相应的专家并行进程
        dispatched_input = _AllToAll.apply(self.ep_group, dispatched_input)

        if self.wall_clock_breakdown:
            self.timers('falltoall').stop()
            self.time_falltoall = self.timers('falltoall').elapsed(reset=False)

        # all-to-all后重新整形：ecm -> gecm
        # g: 专家并行组, e: 专家, c: 容量, m: 模型维度
        dispatched_input = dispatched_input.reshape(self.ep_size, self.num_local_experts, -1, d_model)

        # 专家计算阶段：专家网络处理输入
        expert_output = self.experts(dispatched_input)

        # 反向all-to-all通信阶段
        if self.wall_clock_breakdown:
            self.timers('salltoall').start()

        # 执行反向all-to-all通信，将专家输出收集回来
        expert_output = _AllToAll.apply(self.ep_group, expert_output)

        if self.wall_clock_breakdown:
            self.timers('salltoall').stop()
            self.time_salltoall = self.timers('salltoall').elapsed(reset=False)

        # 重新整形：gecm -> ecm
        expert_output = expert_output.reshape(self.ep_size * self.num_local_experts, -1, d_model)

        if groups._get_expert_model_parallel_world_size() == 1:
            # 之前删除的重复token需要在每个张量并行rank上重新收集
            # 以便下一层的张量并行非专家部分使用
            expert_output = gather_tokens(expert_output, dim=1)

        # 组合阶段：将专家输出组合成最终结果
        if self.use_tutel:
            combined_output = self._tutel_dispatcher.decode(expert_output.view(E * C, M))
        else:
            # 使用组合权重将专家输出组合
            combined_output = einsum("sec,ecm->sm", combine_weights.type_as(input[0]), expert_output)

        # 将输出重塑为原始输入形状
        a = combined_output.reshape(input[0].shape)

        if self.wall_clock_breakdown:
            self.timers('moe').stop()
            self.time_moe = self.timers('moe').elapsed(reset=False)

        return a
