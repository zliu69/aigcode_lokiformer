#!/bin/bash
# Deprecated: replaced by reshape_single_node_deploy.sh one-click flow

# ===== 外部变量示例（可按需修改后直接运行） =====
# 并行/旧拓扑形状
export OLD_PP_NUM=${OLD_PP_NUM:-8}
export OLD_EP_NUM=${OLD_EP_NUM:-2}
export EXPERT_MODEL_PARALLEL_SIZE=${EXPERT_MODEL_PARALLEL_SIZE:-1}
export PIPELINE_MODEL_PARALLEL_SIZE=${PIPELINE_MODEL_PARALLEL_SIZE:-8}

# 分布式训练
export GPUS_PER_NODE=${GPUS_PER_NODE:-8}
export NUM_NODES=${NUM_NODES:-1}
export NODE_RANK=${NODE_RANK:-0}
export MASTER_ADDR=${MASTER_ADDR:-"localhost"}
export MASTER_PORT=${MASTER_PORT:-6000}

# 其它
export TAG=${TAG:-"test"}
export N_Nodes=${N_Nodes:-1}  # 单机=1 时跳过网络引导，多机≠1 时启用

# 与 load 脚本保持一致的检查点命名规则
CKPT_NAME=zm60b_sft_pp${OLD_PP_NUM}_ep${OLD_EP_NUM}_math_sft-"${TAG}"

# 运行重配置与加载流程（使用上述环境变量）
bash scripts/loadckpts_and_reconfig_parallel.sh 
# 处理成 ep=1 的形状（仅单机时执行后续转换）
# xxx 是要转换的权重路径

# if [ "${N_Nodes}" -eq 1 ]; then
# python tools/checkpoint/merge_and_convert.py --checkpoint_dir /sharedata/liyuchen/ckpts/${CKPT_NAME}/singleNodeReshaped/ --output /sharedata/liyuchen/ckpts/${CKPT_NAME}/hf

# # 转换成 hf 版本

# # cp /sharedata/zimoliu/ckpts/jamba_60b_aws_oh_pp8_ep4_efa_512k_sft_v1_16node_ckpt75000/hf/

# mkdir -p /sharedata/liyuchen/ckpts/${CKPT_NAME}/hf
# find /sharedata/zimoliu/ckpts/jamba_60b_aws_oh_pp8_ep4_efa_512k_sft_v1_16node_ckpt75000/hf/ \
#   -type f ! -name "*.safetensors" ! -name "model.safetensors.index.json" \
#   -exec cp {} /sharedata/liyuchen/ckpts/${CKPT_NAME}/hf \;

# # 复制非权重依赖文件到目标文件夹
# else
# printf "%s\n" "N_Nodes=${N_Nodes} (>1). Skip merge_and_convert and HF copy steps."
# fi

