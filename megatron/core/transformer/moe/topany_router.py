# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

import torch
import torch.nn.functional as F
import torch.distributed as dist
from typing import Tuple, Optional, Any
from functools import partial

from megatron.core import parallel_state
from megatron.core.transformer.moe.router import Router
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.moe.moe_utils import (
    MoEAuxLossAutoScaler,
    save_to_aux_losses_tracker,
    switch_load_balancing_loss_func,
    save_moe_activation_metrics,
    save_moe_routing_metrics,
    save_moe_efficiency_metrics,
    topk_softmax_with_capacity,
)


def _one_hot_to_float(indices: torch.Tensor, capacity: int) -> torch.Tensor:
    """将索引转换为one-hot编码的浮点张量"""
    return F.one_hot(indices, num_classes=capacity).float()


def diverse_and_simple_gate_loss(gates: torch.Tensor, expert_mask: torch.Tensor) -> torch.Tensor:
    """计算多样性和简单性门控损失
    
    参数:
        gates: 门控分数，形状为 [tokens, experts]
        expert_mask: 专家掩码，形状为 [experts]
        
    返回:
        多样性损失 + 简单性损失
    """
    # 计算专家之间的相似度矩阵
    sims = torch.matmul(F.normalize(gates, dim=0).T, F.normalize(gates, dim=0))
    
    # 目标相似度矩阵（单位矩阵，表示专家应该正交）
    targets = torch.eye(sims.shape[0]).to(sims.device)
    
    # 创建专家掩码矩阵，只考虑活跃专家之间的相似度
    sim_mask = torch.matmul(expert_mask.unsqueeze(0).T, expert_mask.unsqueeze(0))
    
    # 多样性损失：鼓励专家之间的正交性
    sim_loss = torch.norm(sims * sim_mask - targets * sim_mask)
    
    # 简单性损失：鼓励门控权重的稀疏性
    simple_loss = torch.mean(torch.norm(gates, dim=0))
    
    return sim_loss + simple_loss


class GAMoEGateBackward(torch.autograd.Function):
    """
    自定义梯度函数，用于绕过sign操作的梯度计算
    sign操作在反向传播时梯度为0，这里我们直接传递梯度
    """
    @staticmethod
    def forward(ctx: Any, scores: torch.Tensor):

        signed_scores = torch.sign(scores)
        return signed_scores

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        # 反向传播：直接传递梯度，不进行sign的梯度计算
        return grad_output


class GAMoEGateT(torch.nn.Module):
    """
    门控自适应混合专家（GAMoE）门控网络
    这是DynMoE系统的核心门控模块，支持动态专家数量调整
    """
    def __init__(self, model_dim: int, num_global_experts: int, fp32_gate: bool = False, 
                 max_expert_num: int = 64, adaptive_experts: bool = False, init_t: float = 1.0):
        super().__init__()
        self.expert_num = num_global_experts

        self.register_parameter('sim_matrix', torch.nn.Parameter(
            torch.nn.init.orthogonal_(torch.empty(max_expert_num, model_dim, dtype=torch.float32)).T.contiguous(), 
            requires_grad=True))
        
   
        self.register_parameter('gates', torch.nn.Parameter(
            torch.zeros(size=(max_expert_num,)), requires_grad=True))
        
        # 专家掩码：标识哪些专家是活跃的，支持动态专家数量
        self.register_parameter('experts_mask', torch.nn.Parameter(
            torch.zeros(size=(max_expert_num,)), requires_grad=False))

        self.register_parameter('temperature', torch.nn.Parameter(
            torch.log(torch.full([1], 1.0 / init_t, dtype=torch.float32)), requires_grad=False))
        
  
        self.clamp_max = torch.log(torch.tensor(1. / 0.01, dtype=torch.float32)).item()


        self.experts_mask.requires_grad_(False)
        self.experts_mask[:num_global_experts] = 1.0
        
        self.fp32_gate = fp32_gate
        self.max_expert_num = max_expert_num
        self.adaptive_experts = adaptive_experts

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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


def topanygating(logits: torch.Tensor, capacity_factor: float, min_capacity: int, K: torch.Tensor, 
                 gate_tensor: Optional[torch.Tensor] = None, expert_mask: Optional[torch.Tensor] = None, 
                 ep_group = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
    gates_s = [torch.einsum("se,se->s", gates, mask_float) for mask_float in masks_float]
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


def topanygating_opt(logits: torch.Tensor, capacity_factor: float, min_capacity: int, K: torch.Tensor, 
                     gate_tensor: Optional[torch.Tensor] = None, expert_mask: Optional[torch.Tensor] = None, 
                     ep_group = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
    combine_weights = torch.einsum("se,sec->sec", gates, locations1_sc[:,:,:-1])  # (样本, 专家, 容量)

    dispatch_mask = combine_weights.bool()

    return l_aux, combine_weights, dispatch_mask, exp_counts


class TopAnyRouter(Router):
    """Top-Any路由器，支持动态专家数量选择"""

    def __init__(self, config: TransformerConfig) -> None:
        """初始化Top-Any路由器

        Args:
            config (TransformerConfig): Transformer模型配置
        """
        super().__init__(config=config)
        
        # 使用与TopKRouter相同的初始化方式
        self.topk = self.config.moe_router_topk  # 这个值在Top-Any模式下会被忽略
        self.routing_type = self.config.moe_router_load_balancing_type
        self.score_function = self.config.moe_router_score_function
        self.input_jitter = None

        self.enable_expert_bias = self.config.moe_router_enable_expert_bias
        if self.enable_expert_bias:
            self.register_buffer(
                'local_tokens_per_expert',
                torch.zeros(self.config.num_moe_experts, dtype=torch.float32),
                persistent=False,
            )
            self.register_buffer(
                'expert_bias', torch.zeros(self.config.num_moe_experts, dtype=torch.float32)
            )
        else:
            self.local_tokens_per_expert = None
            self.expert_bias = None

    def aux_loss_load_balancing(self, logits: torch.Tensor):
        """Top-Any负载均衡路由

        Args:
            logits (torch.Tensor): 门控后的logits张量

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: 包含路由概率和路由映射的元组
        """
        # 使用你提供的Top-Any门控函数
        use_optimized = getattr(self.config, 'moe_use_optimized_topany', False)
        
        if use_optimized:
            l_aux, combine_weights, dispatch_mask, exp_counts = topanygating_opt(
                logits=logits,
                capacity_factor=self.config.moe_expert_capacity_factor,
                min_capacity=getattr(self.config, 'moe_min_capacity', 1),
                K=torch.ones(logits.shape[0], dtype=torch.int, device=logits.device) * self.topk,  # 使用配置的topk
                gate_tensor=None,
                expert_mask=None,
                ep_group=None
            )
        else:
            l_aux, combine_weights, dispatch_mask, exp_counts = topanygating(
                logits=logits,
                capacity_factor=self.config.moe_expert_capacity_factor,
                min_capacity=getattr(self.config, 'moe_min_capacity', 1),
                K=torch.ones(logits.shape[0], dtype=torch.int, device=logits.device) * self.topk,  # 使用配置的topk
                gate_tensor=None,
                expert_mask=None,
                ep_group=None
            )

        # 保存激活指标
        current_tokens_per_expert = dispatch_mask.sum(dim=0)
        save_moe_activation_metrics(
            layer_number=self.layer_number,
            num_layers=self.config.num_layers,
            tokens_per_expert=current_tokens_per_expert,
            routing_probs=combine_weights.sum(dim=-1),
            num_experts=self.num_experts,
            sequence_partition_group=None,
        )
        
        # 保存路由指标
        save_moe_routing_metrics(
            layer_number=self.layer_number,
            num_layers=self.config.num_layers,
            routing_probs=combine_weights.sum(dim=-1),
            routing_map=dispatch_mask,
            sequence_partition_group=None,
        )
        
        # 保存效率指标
        num_tokens = dispatch_mask.shape[0]
        save_moe_efficiency_metrics(
            layer_number=self.layer_number,
            num_layers=self.config.num_layers,
            num_tokens=num_tokens,
            routing_probs=combine_weights.sum(dim=-1),
            num_experts=self.num_experts,
            tokens_per_expert=current_tokens_per_expert,
            sequence_partition_group=None,
        )

        # 应用辅助损失
        if self.training and torch.is_grad_enabled():
            combine_weights = self.apply_load_balancing_loss(
                activation=combine_weights, 
                load_balancing_loss_func=lambda **kwargs: l_aux
            )

        return combine_weights.sum(dim=-1), dispatch_mask

    def routing(self, logits: torch.Tensor):
        """Top-Any路由函数

        Args:
            logits (torch.Tensor): 门控后的logits张量

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: 包含路由概率和路由映射的元组
        """
        seq_length, bsz = logits.shape[:2]
        logits = logits.view(-1, self.config.num_moe_experts)

        # Apply Z-Loss
        logits = self.apply_z_loss(logits)

        if self.config.moe_token_dispatcher_type == "alltoall_seq":
            # Gather the logits from the TP region
            logits = gather_from_sequence_parallel_region(logits)

        if self.routing_type == "aux_loss":
            scores, routing_map = self.aux_loss_load_balancing(logits)
        else:
            # 对于其他路由类型，使用标准的Top-K路由
            scores, routing_map, _ = topk_softmax_with_capacity(
                logits,
                self.topk,
                capacity_factor=self.config.moe_expert_capacity_factor,
                pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
                drop_policy=self.config.moe_token_drop_policy,
                use_pre_softmax=self.config.moe_router_pre_softmax,
                num_groups=self.config.moe_router_num_groups,
                group_topk=self.config.moe_router_group_topk,
                scaling_factor=self.config.moe_router_topk_scaling_factor,
                deterministic_mode=self.config.deterministic_mode,
                score_function=self.score_function,
                expert_bias=self.expert_bias,
                use_top_p=getattr(self.config, 'moe_router_use_top_p', False),
                top_p_threshold=getattr(self.config, 'moe_router_top_p_threshold', 0.9),
                temperature=getattr(self.config, 'moe_router_temperature', 1.0),
            )

        # 保存专家激活统计信息
        sequence_partition_group = None
        if self.config.moe_token_dispatcher_type == "alltoall_seq":
            sequence_partition_group = parallel_state.get_context_parallel_group()
        elif parallel_state.get_tensor_and_context_parallel_world_size() > 1:
            sequence_partition_group = parallel_state.get_tensor_and_context_parallel_group()

        # 防止在评估或激活重计算时累积额外的本地token
        if self.enable_expert_bias and torch.is_grad_enabled():
            with torch.no_grad():
                self.local_tokens_per_expert += routing_map.sum(dim=0)

        return scores, routing_map

    def forward(self, input: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Top-Any路由器的前向传播

        Args:
            input (torch.Tensor): 输入张量

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: 路由概率和路由映射
        """
        # 应用输入抖动
        input = self.apply_input_jitter(input)
        
        # 计算门控logits
        logits = self.gating(input)
        
        # 执行Top-Any路由
        scores, routing_map = self.routing(logits)
        
        return scores, routing_map 