#!/bin/bash

# Use: ./train.sh <data-path> <tokenizer-path>

MODEL_SCALE="33b" # or "8B"

# embedding: 0.53b

# in moe setting  450M - 1.22b
# in moe setting  450M -> 2.5B
# in moe setting 8b -> 20.24B
# in moe setting 7b-> 16 experts, 7.52b, 48 layers, 2048 hidden, attn_heads = 16
# 13b v1 , 8 experts, 32 layers, 4096 hidden, attn_heads = 32 (12.3b 1.47 * 8 + 0.53)
# 1.2b, 8 experts, 48 layers. 1024 hidden, attn_heads = 16
# 2b,  16 experts, 48 layers. 1024 hidden, attn_heads = 16

case "${MODEL_SCALE}" in
    "356M")
        TENSOR_MODEL_PARALLEL_SIZE=1
        NUM_LAYERS=32
        HIDDEN_SIZE=1024
        NUM_ATTENTION_HEADS=8
        GLOBAL_BATCH_SIZE=2048
        ;;
    "1.2b") 
        TENSOR_MODEL_PARALLEL_SIZE=1
        NUM_LAYERS=48
        HIDDEN_SIZE=1024
        NUM_ATTENTION_HEADS=16
        GLOBAL_BATCH_SIZE=2048
        ;;
    "2b") 
        TENSOR_MODEL_PARALLEL_SIZE=1
        NUM_LAYERS=32
        HIDDEN_SIZE=2048
        NUM_ATTENTION_HEADS=16
        GLOBAL_BATCH_SIZE=512
        ;;
    "3b") 
        TENSOR_MODEL_PARALLEL_SIZE=1
        NUM_LAYERS=32
        HIDDEN_SIZE=2048
        NUM_ATTENTION_HEADS=16
        GLOBAL_BATCH_SIZE=512
    ;;
    "18b") 
        TENSOR_MODEL_PARALLEL_SIZE=2
        NUM_LAYERS=32
        HIDDEN_SIZE=5120
        NUM_ATTENTION_HEADS=16
        GLOBAL_BATCH_SIZE=512
    ;;
    # 33.64
    "33b") 
        TENSOR_MODEL_PARALLEL_SIZE=4
        NUM_LAYERS=48
        HIDDEN_SIZE=4096
        NUM_ATTENTION_HEADS=16
        GLOBAL_BATCH_SIZE=256
    ;;
    "7b") 
        TENSOR_MODEL_PARALLEL_SIZE=8
        NUM_LAYERS=48
        HIDDEN_SIZE=2048
        NUM_ATTENTION_HEADS=16
        GLOBAL_BATCH_SIZE=512
        ;;
    "13b") 
        TENSOR_MODEL_PARALLEL_SIZE=1
        NUM_LAYERS=32
        HIDDEN_SIZE=4096
        NUM_ATTENTION_HEADS=32
        GLOBAL_BATCH_SIZE=1024
        ;;
    "20.24b")
        TENSOR_MODEL_PARALLEL_SIZE=8
        NUM_LAYERS=56
        HIDDEN_SIZE=4096
        NUM_ATTENTION_HEADS=32
        GLOBAL_BATCH_SIZE=32
        ;;
    *)
        echo "Invalid version specified"
        exit 1
        ;;
esac

# DATA_PATH=$1
# TOKENIZER_PATH=$2
# order_data_path = ""
# /cpfs01/shared/public/msm/workspace/large-context-llm/Megatron-LM/exp-preprocess-data/matrix-206b
# /mnt/workspace/msm/workspace/large-context-llm/megatron-exp/exp-preprocess-data/matrix-206b

DATA_DIR="/sharedata/sy/data/matrix-206b"
DATA_PATH="
${DATA_DIR}/cc_en.0000_text_document 
${DATA_DIR}/cc_en.0001_text_document 
${DATA_DIR}/cc_en.0002_text_document 
${DATA_DIR}/cc_en.0003_text_document 
${DATA_DIR}/cc_en.0004_text_document
${DATA_DIR}/cc_zh.0000_text_document 
${DATA_DIR}/cc_zh.0001_text_document 
${DATA_DIR}/cc_zh.0002_text_document 
${DATA_DIR}/cc_zh.0003_text_document 
${DATA_DIR}/cc_zh.0004_text_document 
${DATA_DIR}/book_all.0000_text_document 
${DATA_DIR}/wiki_all.0000_text_document 
${DATA_DIR}/paper_all.0000_text_document 
${DATA_DIR}/code_code.0000_text_document 
${DATA_DIR}/code_code.0001_text_document 
${DATA_DIR}/code_code.0002_text_document 
${DATA_DIR}/cc_math.0000_text_document 
${DATA_DIR}/instruction_all.0000_text_document  
"
# VOCAB_FILE="/cpfs01/shared/public/sy/model/gpt2/vocab.json"
# MERGE_FILE="/cpfs01/shared/public/sy/model/gpt2/merges.txt"
TOKENIZER_PATH="/sharedata/sy/model/map_neo_7b"
PROJECT_DIR="mamba_moe"
EXP_NAME="hymba_moe_32_tp2_pp4_ep8_dp4_etp1_ms4_fp8_final"
# EXP_NAME="test_test_1"
LOG_DIR="./logs/${EXP_NAME}"
mkdir -p ${LOG_DIR}
# LOG_THROUGHPUT=true


# export NCCL_DEBUG=INFO
export NCCL_IB_SL=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_IB_TIMEOUT=19
export NCCL_IB_QPS_PER_CONNECTION=4
export NCCL_IB_DISABLE=0
# export NCCL_ALGO=Ring
# export NCCL_IB_DISABLE=0 

export WANDB_API_KEY=19951037768ea79387187864eaac6c8fb19c6fe5

CHECKPOINT_DIR="./checkpoints/${EXP_NAME}"
DATACACHE_DIR="./data-cache/${EXP_NAME}"
TENSORBOARD_DIR="./tensorboard/${EXP_NAME}"

mkdir -p ${CHECKPOINT_DIR}
mkdir -p ${DATACACHE_DIR}
mkdir -p ${TENSORBOARD_DIR}

# export TRITON_CACHE_DIR="./triton-cache/"
# export TRITON_CACHE_MANAGER="megatron.core.ssm.triton_cache_manager:ParallelFileCacheManager"

SEQ_LEN=4096
TRAIN_SAMPLES=50292968  # 206b tokens / 4096
LR_WARMUP_SAMPLES=40000
LR_DECAY_SAMPLES=50252968 # TRAIN_SAMPLES - LR_WARMUP_SAMPLES
# TRAIN_SAMPLES=2441406  # 10b tokens / 4096
# LR_WARMUP_SAMPLES=10000
# LR_DECAY_SAMPLES=2431406 # TRAIN_SAMPLES - LR_WARMUP_SAMPLES

# for contextual_parallel - context-parallel-size
# --position-embedding-type rope \
#        --rotary-base 30000 \
export GPUS_PER_NODE=8
# Change for multinode config
# MASTER_ADDR=${MASTER_ADDR:-"localhost"}
# MASTER_ADDR=${MASTER_ADDR:-$(hostname -I | awk '{print $1}')}
export MASTER_ADDR="10.0.0.240"  
export MASTER_PORT=6000
export NODE_RANK=0
export NNODES=1
export WORLD_SIZE=8
# MASTER_PORT=${MASTER_PORT:-"6000"}
# NNODES=${SLURM_NNODES:-"1"}
# NODE_RANK=${RANK:-"0"}
# WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))

# CHECKPOINT_PATH=$1
# TOKENIZER_MODEL=$2
# DATA_PATH=$3

# 分布式参数
DISTRIBUTED_ARGS=(
    --nproc_per_node $GPUS_PER_NODE
    --nnodes $NNODES
    --node_rank $NODE_RANK
    --master_addr $MASTER_ADDR
    --master_port $MASTER_PORT
)
MODEL_PARALLEL_ARGS=(
    --tensor-model-parallel-size ${TENSOR_MODEL_PARALLEL_SIZE}
    --sequence-parallel
    --pipeline-model-parallel-size 1
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    # --num-layers-per-virtual-pipeline-stage 6
    --distributed-backend nccl
    --use-distributed-optimizer
    # --use-precision-aware-optimizer
    # --exp-avg-dtype fp16 #fp8
    # --exp-avg-sq-dtype fp16 #fp8
    # --main-grads-dtype bf16
    # --overlap-param-gather
    # --overlap-grad-reduce
)
# 模型结构参数
MODEL_ARGS=(
    --use-mcore-models
    --untie-embeddings-and-output-weights
    --init-method-std 0.02
    --position-embedding-type none
    --num-layers ${NUM_LAYERS}
    --hidden-size ${HIDDEN_SIZE}
    --ffn-hidden-size 14336
    --num-attention-heads ${NUM_ATTENTION_HEADS}
    --group-query-attention
    --num-query-groups 8
    --hybrid-attention-ratio 0.08
    --hybrid-mlp-ratio 0.5
    --seq-length ${SEQ_LEN}
    --max-position-embeddings ${SEQ_LEN}
    --disable-bias-linear
    --normalization RMSNorm
    # --use-flash-attn
    --attention-backend unfused
)
# 训练参数
TRAINING_ARGS=(
    --micro-batch-size 2
    --global-batch-size ${GLOBAL_BATCH_SIZE}
    --lr 2.5e-4
    --min-lr 2.5e-5
    --lr-decay-style cosine
    --weight-decay 0.1
    --clip-grad 1.0
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --adam-beta1 0.9
    --adam-beta2 0.95
    --train-samples ${TRAIN_SAMPLES}
    --lr-warmup-samples ${LR_WARMUP_SAMPLES}
    --lr-decay-samples ${LR_DECAY_SAMPLES}
    --bf16
    --fp8-format hybrid
    # --fp8-param-gather
    # --recompute-granularity full
    # --recompute-method uniform
    # --recompute-num-layers 1
)
# 数据参数
DATA_ARGS=(
    --data-path ${DATA_PATH}
    --data-cache-path ${DATACACHE_DIR}
    --split 99,1,0
    --tokenizer-type HuggingFaceTokenizer
    --tokenizer-model ${TOKENIZER_PATH}
    --no-create-attention-mask-in-dataloader
)
# MoE参数
MOE_ARGS=(
    --num-experts 16
    --moe-router-topk 2
    --moe-router-load-balancing-type aux_loss
    --moe-aux-loss-coeff 1e-2
    --moe-grouped-gemm
    --moe-token-dispatcher-type alltoall
)

# 日志参数
LOGGING_ARGS=(
    --log-interval 1
    --save-interval 1000
    --eval-interval 1000
    --eval-iters 32
    --tensorboard-dir ${TENSORBOARD_DIR}
    --save ${CHECKPOINT_DIR}
    --load ${CHECKPOINT_DIR}
    --wandb-project ${PROJECT_DIR}
    --wandb-exp-name ${EXP_NAME}
    --log-timers-to-tensorboard
    --log-throughput
)
# options=" \
#        --tensor-model-parallel-size ${TENSOR_MODEL_PARALLEL_SIZE} \
#        --sequence-parallel \
#        --pipeline-model-parallel-size 1 \
#        --expert-model-parallel-size 8 \
#        --use-flash-attn \
#        --use-distributed-optimizer \
#        --overlap-param-gather \
#        --overlap-grad-reduce \
#        --untie-embeddings-and-output-weights \
#        --init-method-std 0.02 \
#        --position-embedding-type none \
#        --num-layers ${NUM_LAYERS} \
#        --hidden-size ${HIDDEN_SIZE} \
#        --ffn-hidden-size 14336 \
#        --num-attention-heads ${NUM_ATTENTION_HEADS} \
#        --group-query-attention \
#        --num-query-groups 8 \
#        --hybrid-attention-ratio 0.08 \
#        --hybrid-mlp-ratio 0.5 \
#        --seq-length ${SEQ_LEN} \
#        --max-position-embeddings ${SEQ_LEN} \
#        --train-samples ${TRAIN_SAMPLES} \
#        --lr-warmup-samples ${LR_WARMUP_SAMPLES} \
#        --lr-decay-samples ${LR_DECAY_SAMPLES} \
#        --save ${CHECKPOINT_DIR} \
#        --load ${CHECKPOINT_DIR} \
#        --data-path ${DATA_PATH} \
#        --data-cache-path ${DATACACHE_DIR} \
#        --split 99,1,0 \
#        --tokenizer-type HuggingFaceTokenizer \
#        --tokenizer-model ${TOKENIZER_PATH} \
#        --distributed-backend nccl \
#        --micro-batch-size 2 \
#        --global-batch-size ${GLOBAL_BATCH_SIZE} \
#        --lr 2.5e-4 \
#        --min-lr 2.5e-5 \
#        --lr-decay-style cosine \
#        --weight-decay 0.1 \
#        --clip-grad 1.0 \
#        --attention-dropout 0.0 \
#        --hidden-dropout 0.0 \
#        --disable-bias-linear \
#        --normalization RMSNorm \
#        --adam-beta1 0.9 \
#        --adam-beta2 0.95 \
#        --log-interval 10 \
#        --save-interval 1000 \
#        --eval-interval 1000 \
#        --eval-iters 32 \
#        --bf16 \
#        --use-mcore-models \
#        --no-create-attention-mask-in-dataloader \
#        --tensorboard-dir ${TENSORBOARD_DIR} \
#        --log-timers-to-tensorboard \
#        --log-throughput \
#        --num-experts 16 \
#        --moe-router-topk 2 \
#        --moe-router-load-balancing-type aux_loss \
#        --moe-aux-loss-coeff 1e-2 \
#        --moe-grouped-gemm \
#        --moe-token-dispatcher-type alltoall \
#        --overlap-param-gather \
#        --overlap-grad-reduce \
#        "
       
#     #    --context-parallel-size 8 " 
       
     
LOG_FILE="${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log"      

# torchrun --nproc_per_node 8 ../../pretrain_mamba.py ${options}
torchrun ${DISTRIBUTED_ARGS[@]} --log_dir ${LOG_DIR} ../../pretrain_mamba_moe.py \
    ${MODEL_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${MOE_ARGS[@]} \
    ${MODEL_PARALLEL_ARGS[@]} \
    ${LOGGING_ARGS[@]} 2>&1 | tee ${LOG_FILE}