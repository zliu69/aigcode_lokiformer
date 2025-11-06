#!/bin/bash
# Debug script for train_valid_test_datasets_provider function

# Basic environment setup
export CUDA_PATH=/usr/local/cuda
export CUDA_HOME=/usr/local/cuda
export CUDNN_PATH=/usr
export CXX=/usr/bin/g++
export PATH=$CUDA_PATH/bin:$PATH
export CUDA_DEVICE_MAX_CONNECTIONS=1

# From environment variables
GPUS_PER_NODE=${GPUS_PER_NODE:-1}  # Use 1 GPU for debugging
MASTER_ADDR=${MASTER_ADDR:-"localhost"}
MASTER_IP=${MASTER_IP:-"localhost"}
MASTER_PORT=${MASTER_PORT:-6000}
NUM_NODES=${NUM_NODES:-1}
NODE_RANK=${NODE_RANK:-0}
WORLD_SIZE=$(($GPUS_PER_NODE*$NUM_NODES))

export MASTER_ADDR=$MASTER_IP
export MASTER_PORT=6000
export NODE_RANK=$NODE_RANK
export NNODES=$NUM_NODES
export WORLD_SIZE=$WORLD_SIZE

# Model config (minimal for dataset creation)
TENSOR_MODEL_PARALLEL_SIZE=1
CONTEXT_PARALLEL_SIZE=1
EXPERT_MODEL_PARALLEL_SIZE=1
PIPELINE_MODEL_PARALLEL_SIZE=1
NUM_LAYERS=30
HIDDEN_SIZE=4096
FFN_HIDDEN_SIZE=8192
NUM_ATTENTION_HEADS=32

# Data paths
DATA_PATH="/sharedata/liyuchen/data/MegatronDataset/tulu3-sft/tulu-sft-math-10k_messages_document"
TOKENIZER_PATH="/workspace/zimoliu/models/Qwen2.5-1.5B-Instruct-tokenizer"
DATACACHE_DIR="./data-cache/debug_datasets"
SEQ_LEN=4096
TRAIN_SAMPLES=5000

mkdir -p ${DATACACHE_DIR}

# Minimal model args needed for dataset creation
GPT_MODEL_ARGS=(
    --hidden-size $HIDDEN_SIZE
    --ffn-hidden-size $FFN_HIDDEN_SIZE
    --swiglu
    --num-layers $NUM_LAYERS
    --num-attention-heads $NUM_ATTENTION_HEADS
    --normalization RMSNorm
    --position-embedding-type none
    --seq-length $SEQ_LEN
    --max-position-embeddings $SEQ_LEN
    --original-max-position-embeddings 524288
    --attention-backend fused
    --tokenizer-type HuggingFaceTokenizer
    --tokenizer-model $TOKENIZER_PATH
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --use-distributed-optimizer
    --use-precision-aware-optimizer
    --exp-avg-dtype fp16
    --exp-avg-sq-dtype fp16
    --disable-bias-linear
    --untie-embeddings-and-output-weights
    --multi-latent-attention
    --q-lora-rank 512
    --kv-lora-rank 512
    --qk-head-dim 128
    --qk-pos-emb-head-dim 64
    --v-head-dim 128
    --rotary-base 100000000
    --use-knowledge-block
    --knowledge-block-freq 4
    --knowledge-block-fields-num 64
    --knowledge-block-heads-num 32
    --knowledge-block-heads-dim 128
    --seed 3147
    --use-mcore-models
    --no-create-attention-mask-in-dataloader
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

MODEL_PARALLEL_ARGS=(
    --tensor-model-parallel-size $TENSOR_MODEL_PARALLEL_SIZE
    --expert-model-parallel-size $EXPERT_MODEL_PARALLEL_SIZE
    --pipeline-model-parallel-size $PIPELINE_MODEL_PARALLEL_SIZE
    --context-parallel-size $CONTEXT_PARALLEL_SIZE
)

DATA_ARGS=(
    --data-path $DATA_PATH 
    --data-cache-path $DATACACHE_DIR
    --split 99,1,0
    --dataloader-type cyclic
    --is-sft-dataset
    --s3
)

TRAINING_ARGS=(
    --micro-batch-size 4
    --global-batch-size 128
    --train-samples $TRAIN_SAMPLES
    --bf16
    --lr 5e-6
    --lr-decay-style constant
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.95
    --init-method-std 0.006
    --clip-grad 1.0
    --distributed-backend nccl
)

echo "=========================================="
echo "Debugging train_valid_test_datasets_provider"
echo "=========================================="
echo "GPUS_PER_NODE: $GPUS_PER_NODE"
echo "MASTER_ADDR: $MASTER_ADDR"
echo "MASTER_PORT: $MASTER_PORT"
echo "DATA_PATH: $DATA_PATH"
echo "=========================================="

# Run debug script
torchrun ${DISTRIBUTED_ARGS[@]} debug_datasets.py \
    ${GPT_MODEL_ARGS[@]} \
    ${MOE_ARGS[@]} \
    ${MAMBA_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${MODEL_PARALLEL_ARGS[@]} \
    ${DATA_ARGS[@]}

echo "Debug session completed."

