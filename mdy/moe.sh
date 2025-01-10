#!/bin/bash

# Runs the "175B" parameter model

export CUDA_DEVICE_MAX_CONNECTIONS=1

GPUS_PER_NODE=8
# Change for multinode config
MASTER_ADDR=localhost
MASTER_PORT=6000
NUM_NODES=1
NODE_RANK=0
WORLD_SIZE=$(($GPUS_PER_NODE*$NUM_NODES))

EXP_NAME=base_1Bx8
TENSORBOARD_DIR="./tensorboard-moe/${EXP_NAME}"
mkdir -p ${TENSORBOARD_DIR}

CHECKPOINT_PATH=/mnt/workspace/mdy/models/Qwen2.5-0.5B-Instruct
SAVE_PATH=/mnt/workspace/mdy/models/mcore/${EXP_NAME}
# TENSORBOARD_LOGS_PATH=$2 #<Specify path>
# VOCAB_FILE=$3 #<Specify path to file>/gpt2-vocab.json
# MERGE_FILE=$4 #<Specify path to file>/gpt2-merges.txt
DATA_PATH="1.0 /mnt/workspace/mdy/data/train_data/megatron_data_messages_document"

DATA_DIR="/cpfs01/shared/public/msm/workspace/large-context-llm/megatron-exp/exp-preprocess-data/matrix-206b"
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
DISTRIBUTED_ARGS=(
    --nproc_per_node $GPUS_PER_NODE 
    --nnodes $NUM_NODES 
    --master_addr $MASTER_ADDR 
    --master_port $MASTER_PORT
)

MODEL_ARGS=(
    --use-mcore-models
    --disable-bias-linear
    --seq-length 2048
    --max-position-embeddings 2048
    --num-layers 16
    --hidden-size 2048
    --ffn-hidden-size 4096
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

    --tokenizer-type HuggingFaceTokenizer
    --tokenizer-model /cpfs01/shared/public/sy/model/map_neo_7b

    # --use-bf16mv-optimizer
    # --main-grads-dtype bf16
)

MOE_ARGS=(
    --num-experts 8
    --moe-router-topk 2
    --moe-router-load-balancing-type aux_loss
    --moe-aux-loss-coeff 1e-2
    --moe-grouped-gemm
    --moe-token-dispatcher-type alltoall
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
    --micro-batch-size 10
    --global-batch-size 1440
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
    --pipeline-model-parallel-size 1
    --expert-model-parallel-size 1
    --use-distributed-optimizer
    # --sequence-parallel
)

LOGGING_ARGS=(
    --log-interval 1
    --save-interval 5000
    # --eval-interval 1000 
    --save $SAVE_PATH
    # --load $CHECKPOINT_PATH 
    # --ckpt-step 20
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
