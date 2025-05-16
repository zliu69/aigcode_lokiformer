import triton
import triton.language as tl
import torch
import torch.nn.functional as F
import math
import time
from dataclasses import dataclass

@dataclass
class Config:
    params_dtype: torch.dtype = torch.float32

@triton.autotune(
    configs=[
        triton.Config({'BLOCK_S': 64, 'BLOCK_D': 64}, num_warps=4),
        triton.Config({'BLOCK_S': 128, 'BLOCK_D': 64}, num_warps=4),
        triton.Config({'BLOCK_S': 256, 'BLOCK_D': 32}, num_warps=8),
    ],
    key=['H', 'S', 'D', 'KX', 'KY'],
)
@triton.jit
def sparse_grouped_conv2d_kernel(
    x_ptr, w_ptr, out_ptr,
    B, H, S, D, KX, KY,
    stride_xb, stride_xh, stride_xs, stride_xd,
    stride_wg, stride_wk, stride_ww,
    stride_outb, stride_outh, stride_outs, stride_outd,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SPARSE_THRESHOLD: tl.constexpr,
    GROUP_SIZE: tl.constexpr = 1,
    USE_SPARSE_SKIP: tl.constexpr = True,
):
    # 三维并行化策略
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_s_block = tl.program_id(2)
    
    # 计算当前处理的块范围
    s_start = pid_s_block * BLOCK_S
    offsets = s_start + tl.arange(0, BLOCK_S)
    valid_mask = offsets < S
    
    # 加载输入块（调整内存访问顺序）
    x_block_ptr = tl.make_block_ptr(
        base=x_ptr + pid_b*stride_xb + pid_h*stride_xh,
        shape=(S, D),
        strides=(stride_xs, stride_xd),
        offsets=(s_start, 0),
        block_shape=(BLOCK_S, BLOCK_D),
        order=(0, 1)
    )
    
    # 初始化输入数据
    x = tl.load(x_block_ptr, mask=valid_mask[:, None], other=0.0)
    
    # 初始化累加器
    acc = tl.zeros((BLOCK_S, D), dtype=tl.float32)
    
    # 预计算卷积核中心偏移
    pad_center_x = KX // 2
    pad_center_y = KY // 2
    
    # 加载卷积核权重（优化后的内存布局）
    w = tl.load(w_ptr + pid_h*(KX*KY) + 
               tl.arange(0, KX)[:, None, None, None]*(KY) +
               tl.arange(0, KY)[None, :, None, None],
               shape=(KX, KY),
               eviction_policy='evict_last')
    
    # 优化后的卷积计算
    for kx in range(KX):
        for ky in range(KY):
            # 计算输入偏移（考虑same padding）
            s_offset = offsets + (kx - pad_center_x)
            valid_offset = (s_offset >= 0) & (s_offset < S)
            
            # 稀疏检测优化
            if USE_SPARSE_SKIP:
                x_part = tl.load(x_block_ptr, mask=valid_offset[:, None], other=0.0)
                zero_mask = tl.sum(tl.abs(x_part), axis=1) < SPARSE_THRESHOLD
                if tl.sum(zero_mask) == BLOCK_S:
                    continue
            
            # 加载输入数据块
            x_sub = tl.load(x_block_ptr, mask=valid_offset[:, None], other=0.0)
            
            # 获取当前权重值
            w_val = w[kx, ky]
            
            # 向量化乘加操作
            acc += x_sub * w_val
    
    # 存储结果（优化存储顺序）
    out_block_ptr = tl.make_block_ptr(
        base=out_ptr + pid_b*stride_outb + pid_h*stride_outh,
        shape=(S, D),
        strides=(stride_outs, stride_outd),
        offsets=(s_start, 0),
        block_shape=(BLOCK_S, BLOCK_D),
        order=(0, 1)
    )
    tl.store(out_block_ptr, acc.to(x.dtype), mask=valid_mask[:, None])

class SparseGroupedConv2D(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, config, groups=1):
        super().__init__()
        self.config = config
        self.kernel_size = kernel_size
        self.groups = groups
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # 验证分组数有效性
        assert in_channels % groups == 0, "in_channels must be divisible by groups"
        assert out_channels % groups == 0, "out_channels must be divisible by groups"
        
        # 结构化稀疏初始化（深度卷积模式）
        self.weight = torch.nn.Parameter(self._init_sparse_weight())
        
        # 稀疏性统计
        self.register_buffer('sparsity', torch.tensor(0.0))
        self.sparse_threshold = 1e-5

    def _init_sparse_weight(self):
        # 权重形状调整为[groups, KX, KY]
        weight_shape = (self.groups, self.kernel_size[0], self.kernel_size[1])
        w = torch.randn(weight_shape, device='cuda', dtype=self.config.params_dtype)
        # 使用He初始化
        fan_in = self.kernel_size[0] * self.kernel_size[1] * (self.in_channels // self.groups)
        return w * math.sqrt(2.0 / fan_in)
    
    def forward(self, x):
        B, C, H, W = x.shape  # 调整输入维度为标准格式
        output = torch.empty_like(x)
        
        # 动态稀疏性分析
        with torch.no_grad():
            non_zero = torch.count_nonzero(x, dim=(0, 2, 3))
            self.sparsity = 1 - non_zero.float().mean() / (B*H*W)
        
        # 调整内核参数
        grid = (B, self.groups, triton.cdiv(H*W, 128))
        sparse_grouped_conv2d_kernel[grid](
            x, self.weight, output,
            B, self.groups, H*W, C//self.groups,
            self.kernel_size[0], self.kernel_size[1],
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            self.weight.stride(0), self.weight.stride(1), self.weight.stride(2),
            output.stride(0), output.stride(1), output.stride(2), output.stride(3),
            SPARSE_THRESHOLD=self.sparse_threshold,
            GROUP_SIZE=1,  # 深度卷积模式
            USE_SPARSE_SKIP=True,
        )
        return output

def validate_sparse_conv():
    # 初始化
    config = Config()
    groups = 64
    conv = SparseGroupedConv2D(64, 64, (5, 11), config, groups=groups)
    x = torch.randn(2, 64, 2048, 64, device='cuda')
    
    # 计算参考输出
    with torch.no_grad():
        # 将权重转换为PyTorch需要的格式
        weight_4d = conv.weight.view(groups, 1, 5, 11)
        dense_out = F.conv2d(x, weight_4d, 
                            padding=(5//2, 11//2),
                            groups=groups)
        sparse_out = conv(x)
    
    # 误差检查
    abs_error = torch.max(torch.abs(dense_out - sparse_out))
    print(f'最大绝对误差: {abs_error.item():.2e}')
    
    # 性能测试
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(100):
        _ = conv(x)
    torch.cuda.synchronize()
    print(f'平均耗时: {(time.time()-start)*10:.2f}ms')