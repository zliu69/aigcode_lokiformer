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

EXP_NAME=bf16_mv_grad_llama8b
TENSORBOARD_DIR="./tensorboard/${EXP_NAME}"
mkdir -p ${TENSORBOARD_DIR}

CHECKPOINT_PATH=/mnt/workspace/mdy/models/Qwen2.5-0.5B-Instruct
SAVE_PATH=/mnt/workspace/mdy/models/mcore-${EXP_NAME}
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

GPT_MODEL_ARGS=(
    --hidden-size 4096
    --ffn-hidden-size 14336
    --swiglu
    --num-layers 32
    --num-attention-heads 32
    --group-query-attention
    --num-query-groups 8
    --normalization RMSNorm
    --position-embedding-type rope
    --no-position-embedding
    --seq-length 2048 
    --max-position-embeddings 2048 
    --attention-backend auto # Can use (flash/fused/unfused/local)

    # --vocab-size 151936
    --tokenizer-type HuggingFaceTokenizer
    --tokenizer-model /cpfs01/shared/public/sy/model/map_neo_7b


    --attention-dropout 0.0
    --hidden-dropout 0.0


    --use-dist-ckpt
    --auto-detect-ckpt-format
    --use-distributed-optimizer
    --no-gradient-accumulation-fusion

    # --use-precision-aware-optimizer
    # --exp-avg-dtype fp16
    # --exp-avg-sq-dtype fp16
    --use-bf16mv-optimizer
    --main-grads-dtype bf16

    # --reset-position-ids
    # --reset-attention-mask

    --add-qkv-bias
    --disable-bias-linear
    --untie-embeddings-and-output-weights

    --seed 42
    --no-rope-fusion
)

TRAINING_ARGS=(
    --micro-batch-size 2
    --global-batch-size 16
    # --rampup-batch-size 16 16 5859375 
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
)

DATA_ARGS=(
    --data-path $DATA_PATH 
    # --vocab-file $VOCAB_FILE 
    # --merge-file $MERGE_FILE 
    --split 1000,0,0
)

EVAL_AND_LOGGING_ARGS=(
    --log-interval 1
    --save-interval 10
    # --eval-interval 1000 
    --save $SAVE_PATH
    # --load $CHECKPOINT_PATH 
    # --ckpt-step 20
    # --finetune
    # --eval-iters 10
    # --tensorboard-dir $TENSORBOARD_DIR
)

torchrun ${DISTRIBUTED_ARGS[@]} pretrain_gpt.py \
    ${GPT_MODEL_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${MODEL_PARALLEL_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${EVAL_AND_LOGGING_ARGS[@]}
