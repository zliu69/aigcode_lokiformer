#!/bin/bash

# Runs the "6.7b" parameter model
# GPT-13B: 32 layers, 4096 hidden size, 32 attention heads

set -e

USAGE="usage: bash pretrain_6b7_megatron.sh [bf16|te|msamp]"

if [ "$#" -ne 1 ]; then
  echo $USAGE
  exit 1
fi

FP_TYPE=$1

export CUDA_DEVICE_MAX_CONNECTIONS=1
# export CUDA_VISIBLE_DEVICES=1
# GPUS_PER_NODE=1
GPUS_PER_NODE=8
# Change for multinode config
MASTER_ADDR=localhost
MASTER_PORT=6001
NUM_NODES=1
NODE_RANK=0
WORLD_SIZE=$(($GPUS_PER_NODE*$NUM_NODES))

VOCAB_FILE=./vocab.json
MERGE_FILE=./merges.txt
DATA_PATH=./my-gpt2_text_document

CHECKPOINT_PATH=./ckpt
TENSORBOARD_LOGS_PATH=./tensorboard

PROJECT_DIR="msamp"
EXP_NAME="megatron-latestf-te-${FP_TYPE}"

DISTRIBUTED_ARGS=(
    --nproc_per_node $GPUS_PER_NODE 
    --nnodes $NUM_NODES 
    --master_addr $MASTER_ADDR 
    --master_port $MASTER_PORT
)

GPT_MODEL_ARGS=(
    --num-layers 32
    --hidden-size 4096 
    --num-attention-heads 32 
    --seq-length 2048 
    --max-position-embeddings 2048 
    --transformer-impl transformer_engine
)

TRAINING_ARGS=(
    --micro-batch-size 1 
    --global-batch-size 2048
    --train-iters 500000 
    --weight-decay 0.1 
    --adam-beta1 0.9 
    --adam-beta2 0.95 
    --init-method-std 0.006
    --clip-grad 1.0 
    --bf16
    --lr 6.0e-5 
    --lr-decay-style cosine 
    --min-lr 6.0e-6
    --lr-warmup-fraction .001 
    --lr-decay-iters 430000 
)

MODEL_PARALLEL_ARGS=(
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 1
    --sequence-parallel
    --use-flash-attn
    --no-gradient-accumulation-fusion
    --use-distributed-optimizer
)

DATA_ARGS=(
    --data-path $DATA_PATH 
    --vocab-file $VOCAB_FILE 
    --merge-file $MERGE_FILE 
    --split 949,50,1
)

EVAL_AND_LOGGING_ARGS=(
    --log-interval 1
    --save-interval 100000000
    --eval-interval 100000000
    --save $CHECKPOINT_PATH 
    --load $CHECKPOINT_PATH 
    --eval-iters 10
    --tensorboard-dir $TENSORBOARD_LOGS_PATH 
    --wandb-project ${PROJECT_DIR}
    --wandb-exp-name ${EXP_NAME}
    --log-timers-to-tensorboard
    --log-throughput
)

if [ "$FP_TYPE" = "bf16" ]; then
    torchrun ${DISTRIBUTED_ARGS[@]} ../../pretrain_gpt.py \
        ${GPT_MODEL_ARGS[@]} \
        ${TRAINING_ARGS[@]} \
        ${MODEL_PARALLEL_ARGS[@]} \
        ${DATA_ARGS[@]} \
        ${EVAL_AND_LOGGING_ARGS[@]}

elif [ "$FP_TYPE" = "fp8" ]; then
    torchrun ${DISTRIBUTED_ARGS[@]} ../../pretrain_gpt.py \
        ${GPT_MODEL_ARGS[@]} \
        ${TRAINING_ARGS[@]} \
        ${MODEL_PARALLEL_ARGS[@]} \
        ${DATA_ARGS[@]} \
        ${EVAL_AND_LOGGING_ARGS[@]} \
        --fp8-param-gather \
        --fp8-format hybrid
        
elif [ "$FP_TYPE" = "msamp" ]; then
    torchrun ${DISTRIBUTED_ARGS[@]} ../../pretrain_gpt.py \
        ${GPT_MODEL_ARGS[@]} \
        ${TRAINING_ARGS[@]} \
        ${MODEL_PARALLEL_ARGS[@]} \
        ${DATA_ARGS[@]} \
        ${EVAL_AND_LOGGING_ARGS[@]} \
        --fp8-param-gather \
        --fp8-format hybrid \
        --msamp
else
    echo $USAGE
    exit 1
fi