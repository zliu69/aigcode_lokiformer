import torch
import torch.nn as nn
import math


class MultiHeadGatedConv1d(nn.Module):
    """修正后的多头门控因果卷积"""
    
    def __init__(self, in_channels, out_channels, kernel_size, num_heads=4, bias=True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = out_channels // num_heads
        self.kernel_size = kernel_size
        assert out_channels % num_heads == 0, "out_channels must be divisible by num_heads"
        
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, 
                             padding=kernel_size-1, bias=bias)
        
        self.gate_heads = nn.ModuleList([
            nn.Conv1d(in_channels, self.head_dim, kernel_size, 
                     padding=kernel_size-1, bias=bias)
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
        conv_out = conv_out[..., :x.size(-1)] 
        

        gate_outputs = []
        for gate_head in self.gate_heads:
            gate_out = gate_head(x)
            gate_out = gate_out[..., :x.size(-1)]  
            gate_outputs.append(torch.sigmoid(gate_out))
        
     
        gates = torch.stack(gate_outputs, dim=-1)  # [B, head_dim, L, num_heads]
        B, _, L, _ = gates.shape
        gates = gates.reshape(B*self.head_dim*L, self.num_heads)
        fused_gates = torch.sigmoid(self.gate_fusion(gates))  # [B*head_dim*L, 1]
        fused_gates = fused_gates.reshape(B, self.head_dim, L)
        
  
        final_gates = fused_gates.repeat(1, self.num_heads, 1)
        
        return conv_out * final_gates
