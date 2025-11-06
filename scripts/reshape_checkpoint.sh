#!/bin/bash

# ============================================================================
# 统一的权重 reshape 脚本
# 支持两种场景：
#   1. 多节点场景：将权重从一种并行策略转换为另一种并行策略（用于继续训练）
#   2. 单机部署场景：将权重转换为 EP=1、PP=8 的单机可运行版本
#
# 使用方法：
#   多节点场景：
#     RESHAPE_MODE=multinode ./reshape_checkpoint.sh
#   单机部署场景：
#     RESHAPE_MODE=single_node_deploy ./reshape_checkpoint.sh
# ============================================================================

# ============================================================================
# 配置参数
# ============================================================================

# 外部可配置变量（可通过环境变量覆盖）
N_NODES=${N_Nodes:-1}
TAG=${TAG:-"test"}

# 分布式与并行相关
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
MASTER_PORT=${MASTER_PORT:-6000}
NUM_NODES=${NUM_NODES:-1}
NODE_RANK=${NODE_RANK:-0}
# 单机默认本地回环，避免空 MASTER_ADDR 导致 torchrun 卡住
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}

# 原始检查点的并行配置（需要转换的源配置）
OLD_PP_NUM=${OLD_PP_NUM:-8}
OLD_EP_NUM=${OLD_EP_NUM:-4}

# Reshape 模式：multinode 或 single_node_deploy
RESHAPE_MODE=${RESHAPE_MODE:-"multinode"}

# ============================================================================
# 根据模式设置目标并行配置
# ============================================================================
if [ "$RESHAPE_MODE" == "single_node_deploy" ]; then
    # 单机部署场景：固定为 EP=1, PP=8
    EXPERT_MODEL_PARALLEL_SIZE=${EXPERT_MODEL_PARALLEL_SIZE:-1}
    PIPELINE_MODEL_PARALLEL_SIZE=${PIPELINE_MODEL_PARALLEL_SIZE:-8}
    EXP_NAME="transform_model_shape_single_node"
    DEPLOY_SUFFIX="singleNodeReshaped"
    EVAL_ITERS=32
    echo "=== Reshape Mode: Single Node Deploy (EP=1, PP=8) ==="
elif [ "$RESHAPE_MODE" == "multinode" ]; then
    # 多节点场景：使用环境变量指定的配置
    EXPERT_MODEL_PARALLEL_SIZE=${EXPERT_MODEL_PARALLEL_SIZE:-2}
    PIPELINE_MODEL_PARALLEL_SIZE=${PIPELINE_MODEL_PARALLEL_SIZE:-8}
    EXP_NAME="transform_model_shape_multinode"
    DEPLOY_SUFFIX=""
    EVAL_ITERS=10
    echo "=== Reshape Mode: Multinode (EP=${EXPERT_MODEL_PARALLEL_SIZE}, PP=${PIPELINE_MODEL_PARALLEL_SIZE}) ==="
else
    echo "Error: Unknown RESHAPE_MODE=$RESHAPE_MODE"
    echo "Supported modes: multinode, single_node_deploy"
    exit 1
fi

# ============================================================================
# 网络配置（多节点场景需要）
# ============================================================================
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_SOCKET_NTHREADS=8
# export NCCL_DEBUG=INFO 
export NCCL_IB_DISABLE=1
export NCCL_TIMEOUT=30 


if [ "$N_NODES" -ne 1 ]; then    
    MAX_RETRIES=100  # 最大重试次数
    RETRY_INTERVAL=10  # 每次重试的间隔时间（秒）
    retry_count=0
    while true; do
        # 执行 nslookup 命令
        nslookup_output=$(nslookup "$MASTER_ADDR" 2>&1)
        nslookup_status=$?

        # 检查 nslookup 是否成功
        if [ $nslookup_status -eq 0 ]; then
            echo "Successfully resolved $MASTER_ADDR"
            break  # 成功解析后退出循环
        else
            echo "Failed to resolve $MASTER_ADDR (Attempt $retry_count/$MAX_RETRIES):"
            echo "$nslookup_output"
            retry_count=$((retry_count + 1))

            # 如果达到最大重试次数，退出脚本
            if [ $retry_count -ge $MAX_RETRIES ]; then
                echo "Failed to resolve $MASTER_ADDR after $MAX_RETRIES attempts. Exiting."
                exit 1
            fi

            # 等待一段时间后重试
            echo "Retrying in $RETRY_INTERVAL seconds..."
            sleep $RETRY_INTERVAL
        fi
    done
    sleep $RETRY_INTERVAL
    nslookup $MASTER_ADDR
    export MASTER_IP=$(nslookup $MASTER_ADDR | grep "Address:" | tail -n 1 | awk '{print $2}')
else
    echo "Single-node mode detected (N_Nodes=$N_NODES). Skipping network bootstrap."
fi



# ============================================================================
# 环境配置
# ============================================================================
export CUDA_PATH=/usr/local/cuda
export CUDA_HOME=/usr/local/cuda
export CUDNN_PATH=/usr
export CXX=/usr/bin/g++
export PATH=$CUDA_PATH/bin:$PATH
sysctl -w fs.file-max=102400
ulimit -n 65536
sysctl -w vm.max_map_count=262144


# ============================================================================
# 模型架构参数
# ============================================================================
TENSOR_MODEL_PARALLEL_SIZE=1
NUM_LAYERS=30
HIDDEN_SIZE=4096
FFN_HIDDEN_SIZE=8192
NUM_ATTENTION_HEADS=32
GLOBAL_BATCH_SIZE=16

# ============================================================================
# 数据路径配置
# ============================================================================
DATA_PATH="
/sharedata/zimoliu/data/res_stage_sft1/SFT_0624_1.0_0
"

TOKENIZER_PATH="/workspace/zimoliu/models/Qwen2.5-1.5B-Instruct-tokenizer"

# ============================================================================
# 分布式配置
# ============================================================================
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
MASTER_IP=${MASTER_IP:-"localhost"}
MASTER_PORT=${MASTER_PORT:-6000}
NUM_NODES=${NUM_NODES:-1}
NODE_RANK=${NODE_RANK:-0}
WORLD_SIZE=$(($GPUS_PER_NODE*$NUM_NODES))


# 检查点目录配置（可根据模式调整）
CKPTDIR=${CKPTDIR:-"zm60b_sftbaseline_pp8_ep2"}
if [ "$RESHAPE_MODE" == "single_node_deploy" ]; then
    # 单机部署场景：从 CKPTDIR 加载，保存到 CKPTDIR/singleNodeReshaped
    CHECKPOINT_LOAD_DIR=${CHECKPOINT_LOAD_DIR:-"/sharedata/liyuchen/ckpts/$CKPTDIR/"}
    CHECKPOINT_SAVE_DIR=${CHECKPOINT_SAVE_DIR:-"/sharedata/liyuchen/ckpts/$CKPTDIR/$DEPLOY_SUFFIX"}
else
    # 多节点场景：使用指定的加载和保存路径
    CHECKPOINT_LOAD_DIR=${CHECKPOINT_LOAD_DIR:-"/sharedata/zimoliu/ckpts/jamba_60b_aws_oh_pp8_ep4_efa_512k_sft_v1_16node"}
    CHECKPOINT_SAVE_DIR=${CHECKPOINT_SAVE_DIR:-"/sharedata/liyuchen/ckpts/$CKPTDIR"}
fi

# 打印环境变量的值
echo "=== Configuration ==="
echo "RESHAPE_MODE: $RESHAPE_MODE"
echo "GPUS_PER_NODE: $GPUS_PER_NODE"
echo "NUM_NODES: $NUM_NODES"
echo "NODE_RANK: $NODE_RANK"
echo "WORLD_SIZE: $WORLD_SIZE"
echo "OLD_PP_NUM: $OLD_PP_NUM"
echo "OLD_EP_NUM: $OLD_EP_NUM"
echo "NEW_PP_NUM: $PIPELINE_MODEL_PARALLEL_SIZE"
echo "NEW_EP_NUM: $EXPERT_MODEL_PARALLEL_SIZE"
echo "CHECKPOINT_LOAD_DIR: $CHECKPOINT_LOAD_DIR"
echo "CHECKPOINT_SAVE_DIR: $CHECKPOINT_SAVE_DIR"
echo "===================="

export NODE_RANK=$NODE_RANK
export NNODES=$NUM_NODES
export WORLD_SIZE=$WORLD_SIZE

# ============================================================================
# 目录配置
# ============================================================================
DATACACHE_DIR="./data-cache/${EXP_NAME}"
LOG_DIR="./logs/${EXP_NAME}_${NODE_RANK}"
mkdir -p ${LOG_DIR}
mkdir -p ${CHECKPOINT_SAVE_DIR}
mkdir -p ${DATACACHE_DIR}

# ============================================================================
# 训练参数
# ============================================================================
SEQ_LEN=4096
TRAIN_SAMPLES=409600000  # 1600b tokens
LR_WARMUP_SAMPLES=102400
LR_DECAY_SAMPLES=409574400 # TRAIN_SAMPLES - LR_WARMUP_SAMPLES

# ============================================================================
# 模型参数配置
# ============================================================================
GPT_MODEL_ARGS=(
    --hidden-size $HIDDEN_SIZE
    --ffn-hidden-size $FFN_HIDDEN_SIZE
    --swiglu
    --num-layers $NUM_LAYERS
    --jamba-parallel-scaling
    --old-pp-num $OLD_PP_NUM
    --old-ep-num $OLD_EP_NUM
    --num-attention-heads $NUM_ATTENTION_HEADS
    --normalization RMSNorm
    --position-embedding-type none
    --seq-length $SEQ_LEN
    --max-position-embeddings $SEQ_LEN
    --original-max-position-embeddings 524288
    --attention-backend fused # Can use (flash/fused/unfused/local)
    --tokenizer-type HuggingFaceTokenizer
    --tokenizer-model $TOKENIZER_PATH
    --attention-dropout 0.0
    --hidden-dropout 0.0

    --ckpt-format torch
    --use-distributed-optimizer

    --disable-bias-linear
    --untie-embeddings-and-output-weights

    # mla
    --multi-latent-attention
    --q-lora-rank 512
    --kv-lora-rank 512
    --qk-head-dim 128
    --qk-pos-emb-head-dim 64
    --v-head-dim 128
    --rotary-base 100000000

    # knowledge block
    --use-knowledge-block
    --knowledge-block-freq 4
    --knowledge-block-fields-num 64
    --knowledge-block-heads-num 32
    --knowledge-block-heads-dim 128
    
    --seed 3147

    --use-mcore-models
    --no-create-attention-mask-in-dataloader
    --decoder-last-pipeline-num-layers 2
    
)

MOE_ARGS=(
    --num-experts 16
    --moe-router-topk 2

    --moe-router-score-function sigmoid
    --moe-ffn-hidden-size $FFN_HIDDEN_SIZE
    --moe-shared-expert-intermediate-size $FFN_HIDDEN_SIZE
    --moe-shared-expert-overlap
    --moe-router-load-balancing-type none
    --moe-grouped-gemm
    --moe-token-dispatcher-type alltoall

    --input-conv-freq 4
    --conv-attention-kernel-size 4
    --moe-router-dtype fp32

    --moe-layer-recompute

)

MAMBA_ARGS=(
    --hybrid-attention-ratio 0.25
    --hybrid-mlp-ratio 0.5
)

if [ "$NUM_NODES" -eq 1 ]; then
    DISTRIBUTED_ARGS=(
        --nproc_per_node "$GPUS_PER_NODE"
        --standalone
    )
else
    DISTRIBUTED_ARGS=(
        --nproc_per_node "$GPUS_PER_NODE"
        --nnodes "$NUM_NODES"
        --node_rank "$NODE_RANK"
        --master_addr "$MASTER_ADDR"
        --master_port "$MASTER_PORT"
    )
fi

TRAINING_ARGS=(
    --micro-batch-size 1
    --global-batch-size $GLOBAL_BATCH_SIZE 
    --train-iters 100 
    
    --bf16
    --distributed-backend nccl
    
    --skip-train
    --no-load-optim
    --no-load-rng

)

MODEL_PARALLEL_ARGS=(
    --tensor-model-parallel-size $TENSOR_MODEL_PARALLEL_SIZE
    --expert-model-parallel-size $EXPERT_MODEL_PARALLEL_SIZE
    --pipeline-model-parallel-size $PIPELINE_MODEL_PARALLEL_SIZE
)

DATA_ARGS=(
    --data-path $DATA_PATH 
    --data-cache-path $DATACACHE_DIR
    --split 0,1,0
    --dataloader-type cyclic
    --s3
)

EVAL_AND_LOGGING_ARGS=(
    --log-interval 1
    --save-interval 500000
    --eval-interval 1
    --save $CHECKPOINT_SAVE_DIR 
    --load $CHECKPOINT_LOAD_DIR 
    --eval-iters $EVAL_ITERS
    --log-throughput
    --log-params-norm
)

LOG_FILE="${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log"  

echo "=== Starting Reshape Process ==="
echo "Log file: $LOG_FILE"
echo "torchrun args: ${DISTRIBUTED_ARGS[@]}"

torchrun ${DISTRIBUTED_ARGS[@]} pretrain_mamba_moe_exp.py \
    ${GPT_MODEL_ARGS[@]} \
    ${MOE_ARGS[@]} \
    ${MAMBA_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${MODEL_PARALLEL_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${EVAL_AND_LOGGING_ARGS[@]} 2>&1 | tee ${LOG_FILE}
