import os
import torch
import re
import sys
import argparse

megatron_path = '/workspace/liyuchen/workspace/zm60b_sft/megatron_jamba'
sys.path.append(megatron_path)

# 定义相关路径和参数
# checkpoint_dir = '/sharedata/zimoliu/code/zimo_jamba_66b_test/examples/mamba_moe/checkpoints/jamba_60B_te_1node_pp8_ep1_official_ckpt0/iter_0000000'
# checkpoint_dir = '/sharedata/zimoliu/ckpts/jamba_60B_128k_v6_1node_pp8_ep1_official_ckpt38000/iter_0000000'

# 从外部传参获取 checkpoint_dir
parser = argparse.ArgumentParser(description='Merge pipeline-parallel checkpoints by remapping layer indices.')
parser.add_argument('--checkpoint_dir', required=True, help='Root directory containing per-PP-rank checkpoints')
args = parser.parse_args()

checkpoint_dir = os.path.join(args.checkpoint_dir, "iter_0000000")
layer_num_pattern = re.compile(r'layers\.(\d+)')

# 初始化一个列表来存储每个 checkpoint 的 state_dict
state_dict_list = []

# 遍历每个 pipeline parallel 的目录
for pp_rank in range(8):  # pipeline parallel size = 8
    # 构造每个 checkpoint 文件的路径
    checkpoint_path = os.path.join(checkpoint_dir, f'mp_rank_00_00{pp_rank}', 'model_optim_rng.pt')
    
    # 加载 checkpoint 文件
    print("### 加载ckpt : {}\n".format(checkpoint_path))
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state_dict = checkpoint['model']  # 假设 state_dict 在 'model' 键下

    # 遍历 state_dict 中的键值对
    for k, v in list(state_dict.items()):
        # 使用正则表达式匹配层数
        if v is not None:
            match = layer_num_pattern.search(k)
            if match:
                # 获取当前层的编号
                layer_num = int(match.group(1))
                # 修改层数，加上 pipeline parallel 的序号 * 4
                new_layer_num = layer_num + pp_rank * 4
                # 构造新的键
                new_k = layer_num_pattern.sub(f'layers.{new_layer_num}', k)
                # 更新 state_dict 中的键
                state_dict[new_k] = state_dict.pop(k)
        else:
            print("### pp rank: {}, discard _extra_state: {}".format(pp_rank, k))
            state_dict.pop(k)
            continue
    print("### pp rank: {}, state_dict: {}\n".format(pp_rank, state_dict))
    # 将修改后的 state_dict 添加到列表中
    state_dict_list.append(state_dict)

# 合并所有的 state_dict 到一个大的 state_dict
merged_state_dict = {}
for state_dict in state_dict_list:
    merged_state_dict.update(state_dict)

# 打印合并后的 state_dict 的部分信息（可选）
for k in list(merged_state_dict.keys())[:10]:  # 打印前 10 个键作为示例
    print("### all state dict: {}".format(k, merged_state_dict[k]))

# 保存合并后的 state_dict 到文件（可选）
# torch.save(merged_state_dict, '/sharedata/zimoliu/code/zimo_jamba_66b_test/examples/mamba_moe/checkpoints/jamba_60B_te_1node_pp8_ep1_official_ckpt0/merged_model_state_dict.pt')
# torch.save(merged_state_dict, '/workspace/zimoliu/ckpts/jamba_60B_128k_v6_1node_pp8_ep1_official_ckpt38000/merged_model_state_dict.pt')
torch.save(merged_state_dict, '/workspace/zimoliu/ckpts/jamba_60b_aws_oh_pp8_ep2_cp16_efa_512k_v1_32node_test/merged_model_state_dict.pt')