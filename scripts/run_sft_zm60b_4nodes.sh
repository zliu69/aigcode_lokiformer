#!/bin/bash
MAX_RETRIES=100  # 最大重试次数
RETRY_INTERVAL=10  # 每次重试的间隔时间（秒）

# 循环执行 nslookup，直到成功解析地址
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

export CUDA_PATH=/usr/local/cuda
export CUDA_HOME=/usr/local/cuda
export CUDNN_PATH=/usr
export CXX=/usr/bin/g++
export PATH=$CUDA_PATH/bin:$PATH
sysctl -w fs.file-max=102400
ulimit -n 65536
sysctl -w vm.max_map_count=262144



TENSOR_MODEL_PARALLEL_SIZE=1
CONTEXT_PARALLEL_SIZE=1
export EXPERT_MODEL_PARALLEL_SIZE=4
export PIPELINE_MODEL_PARALLEL_SIZE=8
export OLD_EP_NUM=4
export OLD_PP_NUM=8

NUM_LAYERS=30
HIDDEN_SIZE=4096
FFN_HIDDEN_SIZE=8192
NUM_ATTENTION_HEADS=32
GLOBAL_BATCH_SIZE=256


DATA_PATH=${DATA_PATH:-"/sharedata/liyuchen/data/MegatronDataset/tulu3-sft/tulu-sft-math-50k-diff_messages_document"}
echo "DATA PATH: ${DATA_PATH}"

TOKENIZER_PATH="/workspace/zimoliu/models/Qwen2.5-1.5B-Instruct-tokenizer"

export CUDA_DEVICE_MAX_CONNECTIONS=1


# export NCCL_IB_QPS_PER_CONNECTION=8
export NCCL_SOCKET_NTHREADS=8
# export NCCL_IB_SL=1
export NCCL_IB_DISABLE=0
export NCCL_TIMEOUT=600 

# export DS_BUILD_FUSED_ADAM=1
# export NCCL_PROTO=simple
# export NCCL_DEBUG=WARN
# export HCCL_OVER_OFI=1
# 使用efa
export FI_PROVIDER=efa
export FI_EFA_USE_DEVICE_RDMA=1
export FI_LOG_LEVEL=warn


# 从环境变量中读取值
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
# MASTER_ADDR=${MASTER_ADDR:-"localhost"}
MASTER_IP=${MASTER_IP:-"localhost"}
MASTER_PORT=${MASTER_PORT:-6000}
NUM_NODES=${NUM_NODES:-1}
NODE_RANK=${NODE_RANK:-0}
WORLD_SIZE=$(($GPUS_PER_NODE*$NUM_NODES))

# 打印环境变量的值
echo "GPUS_PER_NODE: $GPUS_PER_NODE"
echo "MASTER_IP: $MASTER_IP"
echo "MASTER_PORT: $MASTER_PORT"
echo "NUM_NODES: $NUM_NODES"
echo "NODE_RANK: $NODE_RANK"
echo "WORLD_SIZE: $WORLD_SIZE"

export MASTER_ADDR=$MASTER_IP
export MASTER_PORT=6000
export NODE_RANK=$NODE_RANK
export NNODES=$NUM_NODES
export WORLD_SIZE=$WORLD_SIZE

# Wait for master port to be reachable (for workers starting earlier than master)
# Configurable via MASTER_WAIT_RETRIES and MASTER_WAIT_INTERVAL seconds
MASTER_WAIT_RETRIES=${MASTER_WAIT_RETRIES:-180}
MASTER_WAIT_INTERVAL=${MASTER_WAIT_INTERVAL:-2}

wait_for_master() {
    local host="$1"
    local port="$2"
    local retries="$3"
    local interval="$4"
    echo "[wait] Waiting for master ${host}:${port} (retries=${retries}, interval=${interval}s)"
    local i=1
    while [ $i -le $retries ]; do
        # bash builtin /dev/tcp requires bash; returns 0 when connect succeeds
        if (echo > "/dev/tcp/${host}/${port}") >/dev/null 2>&1; then
            echo "[wait] Master ${host}:${port} is reachable."
            return 0
        fi
        echo "[wait] Attempt ${i}/${retries}... still waiting for ${host}:${port}"
        sleep "$interval"
        i=$((i+1))
    done
    echo "[wait] Timeout waiting for master ${host}:${port}. Exiting."
    exit 1
}


PROJECT_DIR="aws_mamba_moe"

echo "${TAG}"

export EXP_NAME="zm60b_sft_pp${PIPELINE_MODEL_PARALLEL_SIZE}_ep${EXPERT_MODEL_PARALLEL_SIZE}_math_sft-${TAG}"

echo "EXP_NAME=${EXP_NAME}"

LOG_DIR="./logs/${EXP_NAME}_${NODE_RANK}"
mkdir -p ${LOG_DIR}

# CHECKPOINT_DIR="./checkpoints/${EXP_NAME}"
CHECKPOINT_SAVE_DIR="/sharedata/liyuchen/ckpts/${EXP_NAME}"
mkdir -p ${CHECKPOINT_SAVE_DIR}

# CHECKPOINT_LOAD_DIR="/sharedata/liyuchen/ckpts/zm60b_sftbaseline_pp8_ep2"
CHECKPOINT_LOAD_DIR=/sharedata/zimoliu/ckpts/jamba_60b_aws_oh_pp8_ep4_efa_512k_sft_v1_16node
# "./checkpoints/${EXP_NAME}"
DATACACHE_DIR="./data-cache/${EXP_NAME}"
TENSORBOARD_DIR="./tensorboard/${EXP_NAME}"
WANDB_DIR="./wandb/${EXP_NAME}"

mkdir -p ${CHECKPOINT_SAVE_DIR}
mkdir -p ${DATACACHE_DIR}
mkdir -p ${TENSORBOARD_DIR}
mkdir -p ${WANDB_DIR}
# export TRITON_CACHE_DIR="./triton-cache/"
# export TRITON_CACHE_MANAGER="megatron.core.ssm.triton_cache_manager:ParallelFileCacheManager"


SEQ_LEN=8192
# SEQ_LEN=65536
# SEQ_LEN=131072
# TRAIN_SAMPLES=9600000  # 20b tokens
TRAIN_SAMPLES=${TRAIN_SAMPLES:-827274}
LR_WARMUP_SAMPLES=51200
LR_DECAY_SAMPLES=$((TRAIN_SAMPLES-LR_WARMUP_SAMPLES))  # TRAIN_SAMPLES - LR_WARMUP_SAMPLES






GPT_MODEL_ARGS=(
    --hidden-size $HIDDEN_SIZE
    --ffn-hidden-size $FFN_HIDDEN_SIZE
    --swiglu
    --num-layers $NUM_LAYERS
    
    
    # --local2te
    --num-attention-heads $NUM_ATTENTION_HEADS
    # --group-query-attention
    # --num-query-groups 8
    --normalization RMSNorm
    --position-embedding-type none
    # --no-position-embedding
    --seq-length $SEQ_LEN
    --max-position-embeddings $SEQ_LEN
    --original-max-position-embeddings 524288
    # --rotary-base 10000
    --attention-backend fused # Can use (flash/fused/unfused/local)
    # --use-flash-attn 
    # --vocab-size 151936
    --tokenizer-type HuggingFaceTokenizer
    --tokenizer-model $TOKENIZER_PATH
    --attention-dropout 0.0
    --hidden-dropout 0.0


    --ckpt-format torch
    --use-distributed-optimizer

    --use-precision-aware-optimizer
    --exp-avg-dtype fp16
    --exp-avg-sq-dtype fp16
    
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
    # # --knowledge-block-start-layer-idx 5
    --knowledge-block-fields-num 64
    --knowledge-block-heads-num 32
    --knowledge-block-heads-dim 128
    --seed 3147
    # --no-rope-fusion
    --use-mcore-models
    --no-create-attention-mask-in-dataloader
    --decoder-last-pipeline-num-layers 2
)

MOE_ARGS=(
    --num-experts 16
    --moe-router-topk 2
    # --moe-per-layer-logging

    # --moe-router-gating-score-type sigmoid
    --moe-router-score-function sigmoid
    --moe-ffn-hidden-size $FFN_HIDDEN_SIZE
    --moe-shared-expert-intermediate-size $FFN_HIDDEN_SIZE
    --moe-shared-expert-overlap
    --moe-router-load-balancing-type none
    # --moe-aux-loss-coeff 1e-8
    --moe-grouped-gemm
    --moe-token-dispatcher-type alltoall

    --input-conv-freq 4
    # --input-conv-start-layer-idx 5
    --conv-attention-kernel-size 4
    --moe-router-dtype fp32


    
)

MAMBA_ARGS=(
    --hybrid-attention-ratio 0.25
    --hybrid-mlp-ratio 0.5
)

DISTRIBUTED_ARGS=(
    --nproc_per_node $GPUS_PER_NODE 
    --nnodes $NUM_NODES 
    --node_rank $NODE_RANK
    --master_addr $MASTER_ADDR 
    --master_port $MASTER_PORT
)

TRAINING_ARGS=(
    --calculate-per-token-loss
    --micro-batch-size 4
    --global-batch-size $GLOBAL_BATCH_SIZE 
    
    --train-samples $TRAIN_SAMPLES
    --lr-warmup-samples $LR_WARMUP_SAMPLES
    --lr-decay-samples $LR_DECAY_SAMPLES
    # --lr-warmup-iters 100
    --weight-decay 0.1 
    # --optimizer muon
    --adam-beta1 0.9 
    --adam-beta2 0.95 
    --init-method-std 0.006 
    --clip-grad 1.0 
    --bf16
    # --fp8-format e4m3
    # --fp8-format hybrid
    # --lr 1.72e-4
    # --lr-decay-style linear 
    # --min-lr 5e-6
    --lr 5e-6
    --lr-decay-style constant
    # --min-lr 1e-5
    --distributed-backend nccl
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1

    --no-load-optim
    --no-load-rng
)

MODEL_PARALLEL_ARGS=(
    
    --tensor-model-parallel-size $TENSOR_MODEL_PARALLEL_SIZE
    --expert-model-parallel-size $EXPERT_MODEL_PARALLEL_SIZE
    --pipeline-model-parallel-size $PIPELINE_MODEL_PARALLEL_SIZE
    --context-parallel-size $CONTEXT_PARALLEL_SIZE


)

DATA_ARGS=(
    --data-path $DATA_PATH 
    --data-cache-path $DATACACHE_DIR
    # --vocab-file $VOCAB_FILE 
    # --merge-file $MERGE_FILE reset_position_ids
    --split 99,1,0
    # --split 0,1,0
    --dataloader-type cyclic
    --is-sft-dataset
    --s3
)

EVAL_AND_LOGGING_ARGS=(
    --log-interval 10
    --save-interval 500
    --eval-interval 500
    --save $CHECKPOINT_SAVE_DIR 
    --load $CHECKPOINT_LOAD_DIR 
    --eval-iters 16
    # --eval-and-save-only
    ### tensorboard & wandb
    --tensorboard-dir $TENSORBOARD_DIR 
    --log-timers-to-tensorboard
    # --timing-log-level 2
    --log-throughput
    --log-params-norm
    --wandb-project $PROJECT_DIR
    --wandb-exp-name $EXP_NAME
    --wandb-save-dir $WANDB_DIR
)

LOG_FILE="${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log"  
# For non-master ranks, block until master port is open to avoid early exit
if [[ "${NODE_RANK}" != "0" ]]; then
    wait_for_master "${MASTER_ADDR}" "${MASTER_PORT}" "${MASTER_WAIT_RETRIES}" "${MASTER_WAIT_INTERVAL}"
fi

torchrun ${DISTRIBUTED_ARGS[@]} pretrain_mamba_moe_exp.py \
    ${GPT_MODEL_ARGS[@]} \
    ${MOE_ARGS[@]} \
    ${MAMBA_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${MODEL_PARALLEL_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${EVAL_AND_LOGGING_ARGS[@]} 2>&1 | tee ${LOG_FILE}
