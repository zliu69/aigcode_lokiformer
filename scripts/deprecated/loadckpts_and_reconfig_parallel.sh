#!/bin/bash

# 外部可配置变量（可通过环境变量覆盖）
# 读取参数 N_Nodes，默认值为 1；当不等于 1 时启用网络相关配置
N_NODES=${N_Nodes:-1}
TAG=${TAG:-"test"}
# 分布式与并行相关
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
MASTER_PORT=${MASTER_PORT:-6000}
NUM_NODES=${NUM_NODES:-1}
NODE_RANK=${NODE_RANK:-0}
EXPERT_MODEL_PARALLEL_SIZE=${EXPERT_MODEL_PARALLEL_SIZE:-1}
PIPELINE_MODEL_PARALLEL_SIZE=${PIPELINE_MODEL_PARALLEL_SIZE:-8}
OLD_PP_NUM=${OLD_PP_NUM:-8}
OLD_EP_NUM=${OLD_EP_NUM:-2}

export CUDA_DEVICE_MAX_CONNECTIONS=1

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


export CUDA_PATH=/usr/local/cuda
export CUDA_HOME=/usr/local/cuda
export CUDNN_PATH=/usr
export CXX=/usr/bin/g++
export PATH=$CUDA_PATH/bin:$PATH
sysctl -w fs.file-max=102400
ulimit -n 65536
sysctl -w vm.max_map_count=262144
MODEL_SCALE="60b"

TENSOR_MODEL_PARALLEL_SIZE=1
NUM_LAYERS=30
HIDDEN_SIZE=4096
FFN_HIDDEN_SIZE=8192
NUM_ATTENTION_HEADS=32
GLOBAL_BATCH_SIZE=16



# DATA_DIR="/sharedata/sy/data/matrix-206b/"
DATA_PATH="
/sharedata/zimoliu/data/res_stage_256k/all_sampled_256k_20b/ChineseWebText2_0.75_0.056_0
"

TOKENIZER_PATH="/workspace/zimoliu/models/Qwen2.5-1.5B-Instruct-tokenizer"


# 从环境变量中读取值
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
# MASTER_ADDR=${MASTER_ADDR:-"localhost"}
MASTER_IP=${MASTER_IP:-"localhost"}
MASTER_PORT=${MASTER_PORT:-6000}
NUM_NODES=${NUM_NODES:-1}
NODE_RANK=${NODE_RANK:-0}
WORLD_SIZE=$(($GPUS_PER_NODE*$NUM_NODES))

# CKPTDIR=zm60b_pp${OLD_PP_NUM}_ep${OLD_EP_NUM}_sft-"${TAG}"
CKPTDIR=jamba_60b_aws_oh_pp8_ep2_efa_512k_sft_v1_8x2nodes
# 打印环境变量的值
echo "GPUS_PER_NODE: $GPUS_PER_NODE"
echo "NUM_NODES: $NUM_NODES"
echo "NODE_RANK: $NODE_RANK"
echo "WORLD_SIZE: $WORLD_SIZE"


export NODE_RANK=$NODE_RANK
export NNODES=$NUM_NODES
export WORLD_SIZE=$WORLD_SIZE


DATACACHE_DIR="./data-cache/${EXP_NAME}"
EXP_NAME="transform_model_shape"
LOG_DIR="./logs/${EXP_NAME}_${NODE_RANK}"
mkdir -p ${LOG_DIR}

# CHECKPOINT_DIR="./checkpoints/${EXP_NAME}"
# CHECKPOINT_SAVE_DIR="${CKPTDIR}/snver"
CHECKPOINT_SAVE_DIR=/sharedata/liyuchen/ckpts/$CKPTDIR/singleNodeReshaped
# CHECKPOINT_LOAD_DIR="/sharedata/zimoliu/ckpts/jamba_60b_aws_or_pp8_ep4_efa_sft_v2_8node"
CHECKPOINT_LOAD_DIR=/sharedata/liyuchen/ckpts/$CKPTDIR/
# CHECKPOINT_LOAD_DIR="/sharedata/zimoliu/ckpts/jamba_60b_aws_oh_pp8_ep4_efa_512k_sft_v1_16node"



mkdir -p ${CHECKPOINT_SAVE_DIR}
mkdir -p ${DATACACHE_DIR}



SEQ_LEN=4096
TRAIN_SAMPLES=409600000  # 1600b tokens
LR_WARMUP_SAMPLES=102400
LR_DECAY_SAMPLES=409574400 # TRAIN_SAMPLES - LR_WARMUP_SAMPLES




GPT_MODEL_ARGS=(
    --hidden-size $HIDDEN_SIZE
    --ffn-hidden-size $FFN_HIDDEN_SIZE
    --swiglu
    --num-layers $NUM_LAYERS
    # --old-num-layers 30
    # --old-encoder-num-layers 30
    # --jamba-use-upcycling
    --jamba-parallel-scaling
    # --old-decoder-last-pipeline-num-layers 2
    --old-pp-num $OLD_PP_NUM
    --old-ep-num $OLD_EP_NUM
    # --local2te
    --num-attention-heads $NUM_ATTENTION_HEADS
    # --group-query-attention
    # --num-query-groups 8
    --normalization RMSNorm
    --position-embedding-type none
    # --no-position-embedding
    --seq-length $SEQ_LEN
    --max-position-embeddings $SEQ_LEN
    # --original-max-position-embeddings 131072
    --original-max-position-embeddings 524288
    # --rotary-base 10000
    --attention-backend fused # Can use (flash/fused/unfused/local)
    # --use-flash-attn 
    # --vocab-size 151936
    --tokenizer-type HuggingFaceTokenizer
    --tokenizer-model $TOKENIZER_PATH
    --attention-dropout 0.0
    --hidden-dropout 0.0


    # --use-dist-ckpt
    # --auto-detect-ckpt-format
    --ckpt-format torch
    --use-distributed-optimizer
    # --no-gradient-accumulation-fusion


    # --add-qkv-bias
    --disable-bias-linear
    --untie-embeddings-and-output-weights
    # --cross-entropy-loss-fusion

    # mla
    --multi-latent-attention
    --q-lora-rank 512
    --kv-lora-rank 512
    --qk-head-dim 128
    --qk-pos-emb-head-dim 64
    --v-head-dim 128
    # --rotary-base 5000000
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

    --moe-layer-recompute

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
    --micro-batch-size 1
    --global-batch-size $GLOBAL_BATCH_SIZE 
    # --global-batch-size 32
    # --global-batch-size 256
    # --rampup-batch-size 16 16 5859375 
    --train-iters 100 
    
    # --clip-grad 1.0 
    --bf16
    # --fp8-format e4m3
    # --fp8-format hybrid
    # --lr 2.4e-4
    # --lr-decay-style cosine 
    # --min-lr 1.8e-4
    --distributed-backend nccl
    
    --skip-train
    --no-load-optim
    --no-load-rng

)

MODEL_PARALLEL_ARGS=(
    
    # --sequence-parallel
    --tensor-model-parallel-size $TENSOR_MODEL_PARALLEL_SIZE
    --expert-model-parallel-size $EXPERT_MODEL_PARALLEL_SIZE
    # --sequence-parallel
    --pipeline-model-parallel-size $PIPELINE_MODEL_PARALLEL_SIZE
    # --overlap-param-gather
    # --overlap-grad-reduce
    # --use-ring-exchange-p2p
    # --pipeline-model-parallel-size 1 

)

DATA_ARGS=(
    --data-path $DATA_PATH 
    --data-cache-path $DATACACHE_DIR
    # --vocab-file $VOCAB_FILE 
    # --merge-file $MERGE_FILE 
    # --split 99,1,0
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
    --eval-iters 32
    ### tensorboard & wandb
    # --timing-log-level 2
    --log-throughput
    --log-params-norm
)

LOG_FILE="${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log"  

torchrun ${DISTRIBUTED_ARGS[@]} pretrain_mamba_moe_exp.py \
    ${GPT_MODEL_ARGS[@]} \
    ${MOE_ARGS[@]} \
    ${MAMBA_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${MODEL_PARALLEL_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${EVAL_AND_LOGGING_ARGS[@]} 2>&1 | tee ${LOG_FILE}
    
