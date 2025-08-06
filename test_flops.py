import torch
import time

def benchmark_matmul(size=8192, dtype=torch.float16, repetitions=100):
    # 硬件信息检测
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA: {torch.version.cuda}, PyTorch: {torch.__version__}")
    print(f"Using dtype: {dtype}")

    # 初始化矩阵 (使用随机值避免优化干扰)
    a = torch.rand(size, size, device='cuda', dtype=dtype)
    b = torch.rand(size, size, device='cuda', dtype=dtype)

    # 预热 (避免首次启动延迟)
    torch.matmul(a, b)

    # 精确计时 (使用CUDA Event)
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    
    torch.cuda.synchronize()
    start_event.record()
    for _ in range(repetitions):
        c = torch.matmul(a, b)
    end_event.record()
    torch.cuda.synchronize()

    # 计算结果
    avg_time_ms = start_event.elapsed_time(end_event) / repetitions
    tflops = (2 * size ** 3) / (avg_time_ms * 1e-3 * 1e12)  # 转换为TFLOPs

    print("\n----- Results -----")
    print(f"Matrix size: {size}x{size}")
    print(f"Avg time per multiply: {avg_time_ms:.3f} ms")
    print(f"Estimated TFLOPs: {tflops:.1f}")

if __name__ == "__main__":
    # 启用硬件优化
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True  # 启用TF32 (A100/H100)
    
    # 测试FP16 (TensorCore加速)
    benchmark_matmul(dtype=torch.float16)
    
    # 可选：测试FP32 (对比基准)
    benchmark_matmul(dtype=torch.float32)