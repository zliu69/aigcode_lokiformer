import os
import torch
import torch.distributed as dist

rank = int(os.environ['RANK'])
local = int(os.environ['LOCAL_RANK'])

torch.cuda.set_device(local)
dist.init_process_group('nccl')

x = torch.ones(1, device='cuda')
dist.all_reduce(x)
print(f'R{rank} OK sum={x.item()}')

dist.destroy_process_group()
