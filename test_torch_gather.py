import os
import torch
import torch.distributed as dist

def test_gather():
    # 初始化分布式环境
    dist.init_process_group(backend='nccl', world_size=8)
    rank = dist.get_rank()
    print("### rank: {}\n".format(rank))
    world_size = dist.get_world_size()
    print("### world_size: {}\n".format(world_size))
    print("### env device_count: {}\n".format(torch.cuda.device_count()))
    # 创建一个张量
    tensor = torch.randn(10, device=f"cuda:{rank % torch.cuda.device_count()}")
    print("### rank: {}, tensor: {}\n".format(rank, tensor))
    # 只在目标秩（rank 0）上定义 gather_list
    if rank == 0:
        gather_list = [torch.zeros_like(tensor) for _ in range(world_size)]
    else:
        gather_list = None

    # 所有进程将张量发送到 rank 0
    dist.gather(tensor, gather_list, dst=0)

    # 在 rank 0 上打印结果
    if rank == 0:
        print("Gathered tensors from all ranks:")
        for i, t in enumerate(gather_list):
            print(f"Rank {i}: {t}")

    # 清理分布式环境
    dist.destroy_process_group()

test_gather()