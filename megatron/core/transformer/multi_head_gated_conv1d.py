import math
import torch
import torch.nn as nn


class MultiHeadGatedConv1d(nn.Module):
    """多头门控卷积：使用多个门控头捕获不同的特征模式"""
    
    def __init__(self, in_channels, out_channels, kernel_size, num_heads=4, padding=0, bias=True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = out_channels // num_heads
        assert out_channels % num_heads == 0, "out_channels must be divisible by num_heads"
        
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding, bias=bias)
        
  
        self.gate_heads = nn.ModuleList([
            nn.Conv1d(in_channels, self.head_dim, kernel_size, padding, bias=bias)
            for _ in range(num_heads)
        ])
        
 
        self.gate_fusion = nn.Linear(num_heads, 1)
        
  
        nn.init.kaiming_uniform_(self.conv.weight, a=math.sqrt(5))
        for gate_head in self.gate_heads:
            nn.init.kaiming_uniform_(gate_head.weight, a=math.sqrt(5))
            if bias:
                nn.init.zeros_(gate_head.bias)
    
    def forward(self, x):
        conv_out = self.conv(x)
        

        gate_outputs = []
        for gate_head in self.gate_heads:
            gate_out = torch.sigmoid(gate_head(x))  # [B, head_dim, L]
            gate_outputs.append(gate_out)

        gates = torch.stack(gate_outputs, dim=-1)  # [B, head_dim, L, num_heads]
        gates = gates.transpose(1, 2)  # [B, L, head_dim, num_heads]
        gates = gates.reshape(-1, self.num_heads)  # [B*L*head_dim, num_heads]
        
        fused_gates = torch.sigmoid(self.gate_fusion(gates))  # [B*L*head_dim, 1]
        fused_gates = fused_gates.reshape(x.size(0), x.size(2), self.head_dim)  # [B, L, head_dim]
        fused_gates = fused_gates.transpose(1, 2)  # [B, head_dim, L]
        

        final_gates = fused_gates.repeat(1, self.num_heads, 1)  # [B, out_channels, L]
        
        return conv_out * final_gates
