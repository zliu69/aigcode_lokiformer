# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

import torch
import torch.nn.functional as F
import torch.distributed as dist
from typing import Tuple, Optional, Any, Callable
from functools import partial
import numpy as np
from torch import einsum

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
    z_loss_func,
)
from megatron.core.tensor_parallel import gather_from_sequence_parallel_region

# 添加缺失的导入
try:
    from megatron.core.utils import SynchronizedWallClockTimer
except ImportError:
    # 如果找不到，创建一个简单的替代类
    class SynchronizedWallClockTimer:
        def __init__(self):
            self.timers = {}
        
        def __call__(self, name):
            return self
        
        def start(self):
            pass
        
        def stop(self):
            pass
        
        def elapsed(self, reset=False):
            return 0.0


def multiplicative_jitter(input_tensor, device):
    """Add multiplicative jitter to input tensor for robustness."""
    if input_tensor.dtype == torch.float32:
        eps = 1e-6
        noise = torch.rand_like(input_tensor, device=device) * 2 * eps - eps
        return input_tensor * (1 + noise)
    return input_tensor

def simple_all_reduce(tensor, group=None):
    """简单的all_reduce函数，用于在专家并行组间同步数据"""
    if tensor is None:
        return None
    
    if dist.is_initialized() and group is not None:
        # 确保tensor在正确的设备上
        tensor = tensor.to(torch.cuda.current_device())
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group)
    
    return tensor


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
            torch.nn.init.orthogonal_(torch.empty(num_global_experts, model_dim, dtype=torch.float32)).T.contiguous(), 
            requires_grad=True))
        
   
        self.register_parameter('gates', torch.nn.Parameter(torch.zeros(size=(num_global_experts,)), requires_grad=True))
        # 专家掩码：标识哪些专家是活跃的，支持动态专家数量
        self.register_parameter('experts_mask', torch.nn.Parameter(torch.zeros(size=(num_global_experts,)), requires_grad=False))
        
        self.register_buffer('temperature', torch.log(torch.full([1], 1.0 / init_t, dtype=torch.float32),))
        
  
        self.clamp_max = torch.log(torch.tensor(1. / 0.01, dtype=torch.float32)).item()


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
            logits: 门控分数，形状为 [batch_size, num_global_experts]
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
            
            # 确保每个token至少激活一个专家（训练模式）
            no_expert_mask = (top_k == 0)
            if no_expert_mask.any():

                original_logits = torch.sigmoid(torch.matmul(F.normalize(x, dim=1),
                                          F.normalize(sim_matrix, dim=0)) * logit_scale)
                max_indices = torch.argmax(original_logits, dim=1)
                one_hot = F.one_hot(max_indices, num_classes=logits.shape[1])
                logits = torch.where(no_expert_mask.unsqueeze(1), one_hot.float(), logits)
                top_k = torch.where(no_expert_mask, torch.ones_like(top_k), top_k)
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




def topanygating_opt(logits: torch.Tensor, capacity_factor: float, min_capacity: int, K: torch.Tensor, 
                     gate_tensor: Optional[torch.Tensor] = None, expert_mask: Optional[torch.Tensor] = None, 
                     ep_group = None, max_expert_num: int = 4) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    优化的Top-Any门控实现
    这个版本更高效，直接使用门控分数作为掩码，避免了复杂的top-k选择过程
    """
    
    gates = logits
    # 直接将门控分数转换为整数掩码（0或1）
    mask = gates.int()
    exp_counts = torch.sum(mask, dim=0).detach().to('cpu')
    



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


class TopAnyRouter(Router):
    """
    Top-Any路由器，支持动态专家数量选择
    参考TopKGate的实现方式，支持GAMoE门控网络和路由记录功能
    """

    def __init__(self, config: TransformerConfig) -> None:
        """初始化Top-Any路由器

        Args:
            config (TransformerConfig): Transformer模型配置
        """
        super().__init__(config=config)
        
        # 门控策略参数
        self.topk = self.config.moe_router_topk  # 这个值在Top-Any模式下会被忽略
        self.routing_type = self.config.moe_router_load_balancing_type
        self.score_function = self.config.moe_router_score_function
        self.input_jitter = None

        # 专家偏置支持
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

        # 动态门控相关参数
        self.max_expert_num = getattr(self.config, 'moe_max_expert_num', 4)
        self.record_routing = False
        self.ep_group = None
        self.total_tokens = None
        
        # 初始化路由记录相关属性
        self.routing_records = None
        self.sample_records = None
        
        # 动态专家调整开关
        self.switch = getattr(self.config, 'moe_use_gamoe_gate', False)  # 只有启用GAMoE时才开启动态调整
        
        # 根据配置选择门控网络类型
        self.use_gamoe = getattr(self.config, 'moe_use_gamoe_gate', False)
        if self.use_gamoe:
            # 使用GAMoE门控网络
            # 修复断言逻辑：max_expert_num 应该小于等于 num_experts，因为每次最多激活max_expert_num个专家
            assert self.max_expert_num <= self.num_experts, f"Max expert num ({self.max_expert_num}) should be less than or equal to total experts ({self.num_experts})"
            self.gamoe_gate = GAMoEGateT(
                model_dim=self.config.hidden_size,
                num_global_experts=self.num_experts,  # 总专家数量：8
                max_expert_num=self.max_expert_num,   # 最大激活专家数量：3
                fp32_gate=True,
                adaptive_experts=True,
                init_t=1.0
            )
       
        else:
            self.gamoe_gate = None


    def apply_input_jitter(self, input: torch.Tensor):
        """Add noise to the input tensor.
        Refer to https://arxiv.org/abs/2101.03961.

        Args:
            input (Tensor): Input tensor.

        Returns:
            Tensor: Jittered input.
        """
        if self.config.moe_input_jitter_eps is not None:
            eps = self.config.moe_input_jitter_eps
            if self.input_jitter is None:
                self.input_jitter = torch.distributions.uniform.Uniform(
                    torch.tensor(1.0 - eps, device=input.device),
                    torch.tensor(1.0 + eps, device=input.device),
                ).rsample
            return input * self.input_jitter(input.shape)
        else:
            return input

    def aux_loss_load_balancing(self, logits: torch.Tensor):
        """Top-Any负载均衡路由

        Args:
            logits (torch.Tensor): 门控后的logits张量

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: 包含路由概率和路由映射的元组
        """
        # 使用你提供的Top-Any门控函数
        use_optimized = getattr(self.config, 'moe_use_optimized_topany', False)
        
        # 创建专家掩码 - 所有专家都是活跃的
        expert_mask = torch.ones(self.num_experts, device=logits.device)
        
        if use_optimized:
            l_aux, combine_weights, dispatch_mask, exp_counts = topanygating_opt(
                logits=logits,
                capacity_factor=self.config.moe_expert_capacity_factor,
                min_capacity=getattr(self.config, 'moe_min_capacity', 1),
                K=torch.ones(logits.shape[0], dtype=torch.int, device=logits.device) * self.topk,  # 使用配置的topk
                gate_tensor=logits,  # 传递logits作为gate_tensor用于diversity loss
                expert_mask=expert_mask,  # 传递专家掩码
                ep_group=None,
                max_expert_num=self.max_expert_num
            )
        else:
            l_aux, combine_weights, dispatch_mask, exp_counts = topanygating_opt(
                logits=logits,
                capacity_factor=self.config.moe_expert_capacity_factor,
                min_capacity=getattr(self.config, 'moe_min_capacity', 1),
                K=torch.ones(logits.shape[0], dtype=torch.int, device=logits.device) * self.topk,  # 使用配置的topk
                gate_tensor=logits,  # 传递logits作为gate_tensor用于diversity loss
                expert_mask=expert_mask,  # 传递专家掩码
                ep_group=None,
                max_expert_num=self.max_expert_num
            )
        
        # 将combine_weights和dispatch_mask转换为routing_probs和routing_map
        # combine_weights的形状是 [num_tokens, num_experts, capacity]
        # 我们需要将其转换为 [num_tokens, num_experts]
        routing_probs = combine_weights.sum(dim=2)  # 在容量维度上求和
        routing_map = dispatch_mask.sum(dim=2) > 0  # 在容量维度上检查是否有任何位置被激活

        # 保存激活指标
        current_tokens_per_expert = routing_map.sum(dim=0)
        save_moe_activation_metrics(
            layer_number=self.layer_number,
            num_layers=self.config.num_layers,
            tokens_per_expert=current_tokens_per_expert,
            routing_probs=routing_probs,
            num_experts=self.num_experts,
            routing_map=routing_map,  # 传入routing_map参数
            sequence_partition_group=None,
        )
        
        # 保存路由指标
        save_moe_routing_metrics(
            layer_number=self.layer_number,
            num_layers=self.config.num_layers,
            routing_probs=routing_probs,
            routing_map=routing_map,
            sequence_partition_group=None,
        )
        
        # 保存效率指标
        num_tokens = routing_map.shape[0]
        save_moe_efficiency_metrics(
            layer_number=self.layer_number,
            num_layers=self.config.num_layers,
            num_tokens=num_tokens,
            routing_probs=routing_probs,
            num_experts=self.num_experts,
            tokens_per_expert=current_tokens_per_expert,
            routing_map=routing_map,  # 传入routing_map参数
            sequence_partition_group=None,
        )

        # 应用辅助损失
        if self.training and torch.is_grad_enabled():
            routing_probs = self.apply_load_balancing_loss(
                activation=routing_probs, 
                load_balancing_loss_func=lambda **kwargs: l_aux
            )

        return routing_probs, routing_map

    def apply_load_balancing_loss(
        self, activation: torch.Tensor, load_balancing_loss_func: Callable
    ):
        """Calculate auxiliary loss, attach gradient function to activation and add to logging."""
        moe_aux_loss_coeff = self.config.moe_aux_loss_coeff
        if moe_aux_loss_coeff == 0:
            return activation
        sequence_partition_group = None
        if self.config.moe_token_dispatcher_type == "alltoall_seq":
            sequence_partition_group = parallel_state.get_context_parallel_group()
            moe_aux_loss_coeff /= parallel_state.get_tensor_model_parallel_world_size()
        elif parallel_state.get_tensor_and_context_parallel_world_size() > 1:
            sequence_partition_group = parallel_state.get_tensor_and_context_parallel_group()

        aux_loss = load_balancing_loss_func(
            moe_aux_loss_coeff=moe_aux_loss_coeff, sequence_partition_group=sequence_partition_group
        )
        save_to_aux_losses_tracker(
            "load_balancing_loss",
            aux_loss / moe_aux_loss_coeff,
            self.layer_number,
            self.config.num_layers,
            reduce_group=sequence_partition_group,
        )
        activation = MoEAuxLossAutoScaler.apply(activation, aux_loss)
        return activation

    def apply_z_loss(self, logits):
        """Encourages the router's logits to remain small to enhance stability.
        Please refer to the ST-MoE paper (https://arxiv.org/pdf/2202.08906.pdf) for details.

        Args:
            logits (torch.Tensor): The logits of the router.

        Returns:
            torch.Tensor: The logits after applying the z-loss.
        """
        if self.config.moe_z_loss_coeff is not None and self.training:
            moe_z_loss_coeff = (
                self.config.moe_z_loss_coeff
                / parallel_state.get_tensor_and_context_parallel_world_size()
            )
            z_loss = z_loss_func(logits, moe_z_loss_coeff)
            logits = MoEAuxLossAutoScaler.apply(logits, z_loss)
            save_to_aux_losses_tracker(
                "z_loss", z_loss / moe_z_loss_coeff, self.layer_number, self.config.num_layers
            )
        return logits
        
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
        参考TopKGate的实现方式，支持GAMoE门控和路由记录

        Args:
            input (torch.Tensor): 输入张量

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: 路由概率和路由映射
        """


        # 应用输入抖动
        input = self.apply_input_jitter(input)
        

        # === OURS: 根据门控网络类型计算logits ===
        if self.use_gamoe and self.gamoe_gate is not None:
            # 使用GAMoE门控网络
            
            logits, top_K = self.gamoe_gate(input)
            # 确保self.weight也参与计算，避免分布式训练梯度同步问题
            dummy_weight_usage = torch.sum(self.weight * 0.0)
            logits = logits + dummy_weight_usage * 0.0
            
        else:
     
            logits = self.gating(input)
    
        scores, routing_map = self.routing(logits)
        
        # === OURS: 路由记录逻辑 ===
        if self.record_routing and self.use_gamoe and self.gamoe_gate is not None:
            # 记录路由信息
            if self.routing_records is None:
                self.routing_records = torch.zeros(self.num_experts, device=scores.device)
            self.routing_records += routing_map.sum(dim=0).float()
            
            # 记录未路由的样本特征
            if self.sample_records is None:
                self.sample_records = torch.zeros(self.config.hidden_size, device=input.device)
            unrouted_mask = (routing_map.sum(dim=1) == 0).float()
            if unrouted_mask.sum() > 0:
                # 将input重塑为[num_tokens, hidden_size]以匹配routing_map的形状
                # input形状: [seq_length, bsz, hidden_size] -> [seq_length * bsz, hidden_size]
                input_reshaped = input.view(-1, input.size(-1))
                unrouted_features = (input_reshaped * unrouted_mask.unsqueeze(1)).sum(dim=0)
                self.sample_records += unrouted_features

        return scores, routing_map 

    # === OURS: 动态专家调整功能 ===
    def begin_record_routing(self):
        """开始记录路由信息，用于动态专家调整"""
        self.reset_record_routing()
        self.record_routing = True

    def end_record_routing(self):
        """结束记录路由信息"""
        self.record_routing = False
    
    def reset_record_routing(self):
        """重置路由记录"""

        self.routing_records = None  # 路由记录
        self.sample_records = None  # 样本记录

    def remove_experts(self):
        """
        移除使用率低的专家
        基于路由记录，将使用率低于阈值的专家标记为非活跃状态
        """
        # assert self.record_routing, "must record routing before removing experts"
        assert self.use_gamoe and self.gamoe_gate is not None, "gate network must have experts mask to allow adaptive process"
        if self.routing_records is None:
            return
        
        # 在所有专家并行进程间同步路由记录
        routing_records = simple_all_reduce(self.routing_records, self.ep_group)

        # 根据路由记录更新专家掩码
        # 如果某个专家的使用次数为负（低于阈值），则将其标记为非活跃
        signed_routing_records = torch.sign(routing_records)
        updated_experts_mask = self.gamoe_gate.experts_mask * signed_routing_records
        self.gamoe_gate.experts_mask.data = updated_experts_mask.to(self.gamoe_gate.experts_mask.device)

    def add_experts(self):
        """
        添加新的专家
        基于未路由样本的特征，激活新的专家来处理这些样本
        """
        assert self.record_routing, "must record routing before adding experts"
        assert self.use_gamoe and self.gamoe_gate is not None, "gate network must have experts mask to allow adaptive process"
        
        # 在所有专家并行进程间同步样本记录
        self.sample_records = simple_all_reduce(self.sample_records, self.ep_group)
        
        # 如果没有未路由的样本，不需要添加专家
        if self.sample_records is None or torch.sum(self.sample_records) == 0:
            return
        
        # 归一化样本记录，用作新专家的相似度矩阵
        normalized_sample_records = self.sample_records / torch.norm(self.sample_records)

        # 选择一个非活跃的专家进行激活
        non_active_experts = np.argwhere(self.gamoe_gate.experts_mask.cpu().numpy() == 0)
        if len(non_active_experts) > 0:
            new_expert_index = non_active_experts[0][0]
            # 激活专家
            self.gamoe_gate.experts_mask.data[new_expert_index] = 1.0
            # 设置新专家的相似度矩阵为归一化的样本特征
            self.gamoe_gate.sim_matrix.data[:, new_expert_index] = normalized_sample_records.data
            # 初始化新专家的门控阈值为0
            if new_expert_index < self.gamoe_gate.gates.shape[0]:
                self.gamoe_gate.gates.data[new_expert_index] = torch.tensor(0.0)
    
    def adaptive_update_experts(self):
        """
        自适应更新专家数量
        结合移除和添加操作，实现动态专家数量调整
        """

        
        # 检查是否启用了GAMoE门控网络
        if  self.gamoe_gate is None:
            print('Warning: GAMoE gate is not enabled, skipping adaptive update')
            return
            
        before_num = self.gamoe_gate.expert_num
        self.remove_experts()  # 移除使用率低的专家
        self.add_experts()     # 添加新的专家
        # 更新活跃专家数量
        self.gamoe_gate.expert_num = int(torch.sum(self.gamoe_gate.experts_mask))
        end_num = self.gamoe_gate.expert_num
        #print('Adaptive update: From {} experts -> {} experts'.format(before_num, end_num)) 