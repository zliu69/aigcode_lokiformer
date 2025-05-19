#!/bin/bash

# Use: ./train_mixtral.sh <data-path> <tokenizer-path>

MODEL_SCALE="800M" # or "8B"

case "${MODEL_SCALE}" in
    "800M")
        TENSOR_MODEL_PARALLEL_SIZE=1
        NUM_LAYERS=48
        HIDDEN_SIZE=1024
        NUM_ATTENTION_HEADS=16
        NUM_EXPERTS=8
        GLOBAL_BATCH_SIZE=32
        ;;
    "8B")
        TENSOR_MODEL_PARALLEL_SIZE=8
        NUM_LAYERS=56
        HIDDEN_SIZE=4096
        NUM_ATTENTION_HEADS=32
        NUM_EXPERTS=8
        GLOBAL_BATCH_SIZE=32
        ;;
    *)
        echo "Invalid version specified"
        exit 1
        ;;
esac

# DATA_PATH=$1
# TOKENIZER_PATH=$2
DATA_PATH="/cpfs01/shared/public/sy/long_context/Megatron-LM/my-gpt2_text_document"
VOCAB_FILE="/cpfs01/shared/public/sy/model/gpt2/vocab.json"
MERGE_FILE="/cpfs01/shared/public/sy/model/gpt2//merges.txt"
TOKENIZER_PATH="/cpfs01/shared/public/sy/model/gpt2"
PROJECT_DIR="mixtral"
EXP_NAME="params_cnt_800M"
LOG_DIR="./logs"

export NCCL_IB_SL=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_IB_TIMEOUT=19
export NCCL_IB_QPS_PER_CONNECTION=4

CHECKPOINT_DIR="./checkpoints/${EXP_NAME}"
DATACACHE_DIR="./data-cache"
TENSORBOARD_DIR="./tensorboard/${EXP_NAME}"

mkdir -p ${CHECKPOINT_DIR}
mkdir -p ${DATACACHE_DIR}
mkdir -p ${TENSORBOARD_DIR}

SEQ_LEN=4096
TRAIN_SAMPLES=73242188  # 300B tokens / 4096
LR_WARMUP_SAMPLES=50000
LR_DECAY_SAMPLES=73192188 # TRAIN_SAMPLES - LR_WARMUP_SAMPLES

GPT_MODEL_ARGS=(
    --hidden-size $HIDDEN_SIZE
    --num-layers $NUM_LAYERS
    --num-attention-heads $NUM_ATTENTION_HEADS
    --normalization LayerNorm
    --position-embedding-type rotary
    --seq-length $SEQ_LEN
    --max-position-embeddings $SEQ_LEN
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --disable-bias-linear
    --untie-embeddings-and-output-weights
    --use-mcore-models
    --no-create-attention-mask-in-dataloader
)

MOE_ARGS=(
    --num-experts $NUM_EXPERTS
    --moe-router-topk 2
    --moe-router-score-function sigmoid
    --moe-ffn-hidden-size $((HIDDEN_SIZE * 4))
    --moe-shared-expert-intermediate-size $((HIDDEN_SIZE * 4))
    --moe-shared-expert-overlap
    --moe-router-load-balancing-type aux_loss
    --moe-aux-loss-coeff 1e-2
    --moe-grouped-gemm
    --moe-token-dispatcher-type alltoall
    --moe-layer-recompute
)

TRAINING_ARGS=(
    --micro-batch-size 4
    --global-batch-size $GLOBAL_BATCH_SIZE
    --train-samples $TRAIN_SAMPLES
    --lr-warmup-samples $LR_WARMUP_SAMPLES
    --lr-decay-samples $LR_DECAY_SAMPLES
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.95
    --init-method-std 0.02
    --clip-grad 1.0
    --bf16
    --lr 2.5e-4
    --lr-decay-style cosine
    --min-lr 2.5e-5
    --distributed-backend nccl
    --transformer-impl transformer_engine
    --use-flash-attn
    --use-rotary-pos-emb
    --rotary-percent 1.0
)

MODEL_PARALLEL_ARGS=(
    --tensor-model-parallel-size $TENSOR_MODEL_PARALLEL_SIZE
    --sequence-parallel
    --pipeline-model-parallel-size 1
    --use-distributed-optimizer
    --overlap-param-gather
    --overlap-grad-reduce
)

DATA_ARGS=(
    --data-path $DATA_PATH
    --data-cache-path $DATACACHE_DIR
    --split 99,1,0
    --tokenizer-type GPT2BPETokenizer
    --vocab-file $VOCAB_FILE
    --merge-file $MERGE_FILE
)

EVAL_AND_LOGGING_ARGS=(
    --log-interval 10
    --save-interval 2000
    --eval-interval 2000
    --save $CHECKPOINT_DIR
    --load $CHECKPOINT_DIR
    --eval-iters 32
    --tensorboard-dir $TENSORBOARD_DIR
    --log-timers-to-tensorboard
    --log-throughput
    --wandb-project $PROJECT_DIR
    --wandb-exp-name $EXP_NAME
)

LOG_FILE="${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log"      

torchrun --nproc_per_node 8 --log_dir ${LOG_DIR} ../../pretrain_gpt.py \
    ${GPT_MODEL_ARGS[@]} \
    ${MOE_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${MODEL_PARALLEL_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${EVAL_AND_LOGGING_ARGS[@]} 2>&1 | tee ${LOG_FILE} 