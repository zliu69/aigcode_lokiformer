#!/bin/bash

# Runs the "175B" parameter model

# GPUS_PER_NODE=8
# # Change for multinode config
# MASTER_ADDR=localhost
# MASTER_PORT=6000
# NUM_NODES=1
# NODE_RANK=0
# WORLD_SIZE=$(($GPUS_PER_NODE*$NUM_NODES))
# MASTER_ADDR=${MASTER_ADDR:-"localhost"}
# MASTER_IP=${MASTER_IP:-"localhost"}
# MASTER_PORT=${MASTER_PORT:-6000}
# NUM_NODES=${NUM_NODES:-1}
# NODE_RANK=${NODE_RANK:-0}
# WORLD_SIZE=$(($GPUS_PER_NODE*$NUM_NODES))
# GPUS_PER_NODE=8
# export NCCL_IB_SL=1
# export CUDA_DEVICE_MAX_CONNECTIONS=1
# export NCCL_IB_TIMEOUT=19
# export NCCL_IB_QPS_PER_CONNECTION=4

# GPUS_PER_NODE=${GPUS_PER_NODE:-8}
# # MASTER_ADDR=${MASTER_ADDR:-"localhost"}
# MASTER_IP=${MASTER_IP:-"localhost"}
# MASTER_PORT=${MASTER_PORT:-6000}
# NUM_NODES=${NUM_NODES:-1}
# NODE_RANK=${NODE_RANK:-0}
# WORLD_SIZE=$(($GPUS_PER_NODE*$NUM_NODES))

# # 打印环境变量的值
# echo "GPUS_PER_NODE: $GPUS_PER_NODE"
# echo "MASTER_IP: $MASTER_IP"
# echo "MASTER_PORT: $MASTER_PORT"
# echo "NUM_NODES: $NUM_NODES"
# echo "NODE_RANK: $NODE_RANK"
# echo "WORLD_SIZE: $WORLD_SIZE"

# export MASTER_ADDR=$MASTER_IP
# export MASTER_PORT=6000
# export NODE_RANK=$NODE_RANK
# export NNODES=$NUM_NODES
# export WORLD_SIZE=$WORLD_SIZE


export CUDA_DEVICE_MAX_CONNECTIONS=1
GPUS_PER_NODE=8
# Change for multinode config
MASTER_ADDR=localhost
MASTER_PORT=6000
NUM_NODES=1
NODE_RANK=0
WORLD_SIZE=$(($GPUS_PER_NODE*$NUM_NODES))

EXP_NAME=zh2p-2
TENSORBOARD_DIR="./tensorboard/zb2h/${EXP_NAME}"
mkdir -p ${TENSORBOARD_DIR}

CHECKPOINT_PATH=/sharedata/mdy/models/mcore/mixtral/fa3+fp8
SAVE_PATH=/sharedata/mdy/models/mcore/mixtral/${EXP_NAME}

DATA_PATH="
/sharedata/mdy/data/pretrain/mixtral/fineweb_edu_zh_text_document
/sharedata/mdy/data/pretrain/mixtral/fineweb_edu_en_text_document
/sharedata/mdy/data/pretrain/mixtral/math220k_text_document"

DISTRIBUTED_ARGS=(
    --nproc_per_node $GPUS_PER_NODE 
    --nnodes $NUM_NODES 
    --node_rank $NODE_RANK
    --master_addr $MASTER_ADDR 
    --master_port $MASTER_PORT
)

MODEL_ARGS=(
    --use-mcore-models
    --disable-bias-linear
    --seq-length 4096
    --max-position-embeddings 32768
    --num-layers 32
    --hidden-size 4096
    --ffn-hidden-size 14336
    --num-attention-heads 32
    --init-method-std 0.01
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --normalization RMSNorm
    --position-embedding-type rope
    --swiglu
    --untie-embeddings-and-output-weights
    --group-query-attention
    --num-query-groups 8
    --no-masked-softmax-fusion
    --no-position-embedding
    --rotary-base 10000

    # --recompute-granularity full
    # --recompute-method uniform
    # --recompute-num-layers 1

    --tokenizer-type HuggingFaceTokenizer
    --tokenizer-model /sharedata/mdy/models/SauerkrautLM-Mixtral-8x7B-Instruct

    --log-throughput
    --log-timers-to-tensorboard
    --timing-log-level 2

    --attention-backend flash
    # --fp8-format e4m3

    --use-dist-ckpt
    --ckpt-fully-parallel-save
    --async-save

    --use-distributed-optimizer
    --use-precision-aware-optimizer
    --exp-avg-dtype fp16
    --exp-avg-sq-dtype fp16
    --main-grads-dtype bf16

    --seed 42
    --dataloader-type cyclic

    --overlap-param-gather
    --overlap-grad-reduce
    --use-mcore-models
    --no-create-attention-mask-in-dataloader
)

MOE_ARGS=(
    # --num-experts 8
    # --moe-router-topk 2
    # --moe-router-load-balancing-type aux_loss
    # --moe-aux-loss-coeff 1e-2
    # --moe-grouped-gemm
    # --moe-token-dispatcher-type alltoall
    --overlap-param-gather
    --overlap-grad-reduce
)

DATA_ARGS=(
    --data-path $DATA_PATH 
    # --vocab-file $VOCAB_FILE 
    # --merge-file $MERGE_FILE 
    --split 1000,0,0
)

TRAINING_ARGS=(
    --micro-batch-size 2
    --global-batch-size 256
    --train-iters 5000
    --weight-decay 0.1 
    --adam-beta1 0.9 
    --adam-beta2 0.95 
    --init-method-std 0.006 
    --clip-grad 1.0 
    --bf16
    --lr 5e-4 
    --lr-decay-style cosine 
    --min-lr 5e-5
    --lr-warmup-fraction .1 
    --lr-decay-iters 4000
)

MODEL_PARALLEL_ARGS=(
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 4
    # --num-layers-per-virtual-pipeline-stage 2
    # --expert-model-parallel-size 2
    --sequence-parallel
)

LOGGING_ARGS=(
    --log-interval 1
    # --eval-interval 1000 
    --save-interval 5000
    --save $SAVE_PATH
    # --load $CHECKPOINT_PATH 
    # --ckpt-step 500
    # --finetune
    # --eval-iters 10
    --tensorboard-dir $TENSORBOARD_DIR
)

# if [ -n "${WANDB_API_KEY}" ]; then
#     LOGGING_ARGS+=(
#         --wandb-project ${WANDB_PROJECT:-"Mixtral"}
#         --wandb-exp-name ${WANDB_NAME:-"Mixtral_8x7B"}
#     )
# fi


torchrun ${DISTRIBUTED_ARGS[@]} pretrain_gpt.py \
    ${MODEL_ARGS[@]} \
    ${MOE_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${MODEL_PARALLEL_ARGS[@]} \
    ${LOGGING_ARGS[@]}
