import torch
import torch.distributed as dist
import torch.distributed
try:
    from transformer_engine.pytorch.float8_tensor import Float8Tensor

    HAVE_TE_FLOAT8TENSOR = True
except (ImportError, ModuleNotFoundError):
    # Float8Tensor not found
    pass

import ctypes
lib_path = '/usr/local/lib/libmsamp_dist.so'
lib = ctypes.cdll.LoadLibrary(lib_path)

def run():
    # 获取当前进程的 rank
    rank = dist.get_rank()
    
    # 为每个进程设置不同的 GPU
    torch.cuda.set_device(rank)
        
    # #test1
    # num = torch.tensor([1,2,3,4],dtype=torch.float32).cuda()
    # num_sum = torch.zeros([2]).cuda()
    # if torch.distributed.get_rank() == 0:
    #     print(num)
    #     print(num_sum)
    #     print()
    # dist.all_reduce(num)
    # if torch.distributed.get_rank() == 0:
    #     print(num)
    #     print(num_sum)
    #     print("~~~~~~~~~~")
    
    # #test2
    # num = torch.tensor([1,2,3,4],dtype=torch.float32).cuda()
    # num_sum = torch.zeros([2]).cuda()
    # if torch.distributed.get_rank() == 0:
    #     print(num)
    #     print(num_sum)
    #     print()
    # dist.reduce_scatter_tensor(num_sum, num)
    # if torch.distributed.get_rank() == 0:
    #     print(num)
    #     print(num_sum)
    #     print("~~~~~~~~~~")
        
    # #test3
    # num = torch.tensor([1,2,3,4],dtype=torch.float32).cuda()
    # num_sum = torch.zeros([2]).cuda()
    # num_fp8 = Float8Tensor.to_float8(num)
    # num_fp8_sum = Float8Tensor.to_float8(num_sum)
    # if torch.distributed.get_rank() == 0:
    #     print(num_fp8)
    #     print(num_fp8_sum)
    #     print()
    # lib.enable_fp8_e4m3()
    # dist.all_reduce(num_fp8._data)
    # lib.disable_fp8()
    # if torch.distributed.get_rank() == 0:     
    #     print(num_fp8)
    #     print(num_fp8_sum)
    #     print("~~~~~~~~~~")
        
    # #test4
    # num = torch.tensor([1,2,3,4],dtype=torch.float32).cuda()
    # num_sum = torch.zeros([2]).cuda()
    # num_fp8 = Float8Tensor.to_float8(num)
    # num_fp8_sum = Float8Tensor.to_float8(num_sum)
    # if torch.distributed.get_rank() == 0:
    #     print(num_fp8)
    #     print(num_fp8_sum)
    #     print()
    # lib.enable_fp8_e4m3()
    # dist.reduce_scatter_tensor(num_fp8_sum._data, num_fp8._data)
    # lib.disable_fp8()
    # if torch.distributed.get_rank() == 0:     
    #     print(num_fp8)
    #     print(num_fp8_sum)
    #     print()
    
    #test3
    num = torch.tensor([1,2,3,4],dtype=torch.float32).cuda()
    num_fp8 = Float8Tensor.to_float8(num)
    if torch.distributed.get_rank() == 0:
        print(num_fp8._scale_inv)
        num_fp8._scale_inv = torch.tensor(2, dtype=torch.float32).cuda()
        
    if torch.distributed.get_rank() == 1:
        print("num",num)
        print("num_fp8",num_fp8)
        print("num_fp8._data",num_fp8._data)
        print()
    lib.enable_fp8_e4m3()
    dist.all_reduce(num_fp8._data)
    lib.disable_fp8()
    if torch.distributed.get_rank() == 1:     
        print("num",num)
        print("num_fp8",num_fp8)
        print("num_fp8._data",num_fp8._data)
        print()
    
# 初始化分布式环境
dist.init_process_group(backend='nccl')  # 使用 NCCL 后端，适用于多 GPU
run()
# 清理分布式环境
dist.destroy_process_group()