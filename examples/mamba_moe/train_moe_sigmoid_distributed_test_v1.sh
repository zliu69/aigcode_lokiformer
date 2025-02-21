#!/bin/bash

# Runs the "175B" parameter model

export NCCL_IB_SL=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_IB_TIMEOUT=19
export NCCL_IB_QPS_PER_CONNECTION=4

GPUS_PER_NODE=8
# Change for multinode config
MASTER_ADDR=localhost
MASTER_PORT=6000
NUM_NODES=1
NODE_RANK=0
WORLD_SIZE=$(($GPUS_PER_NODE*$NUM_NODES))


SEQ_LEN=2048
TRAIN_SAMPLES=50292968  # 206b tokens / 4096
LR_WARMUP_SAMPLES=40000
LR_DECAY_SAMPLES=50252968 

# CHECKPOINT_PATH=$1 #<Specify path>
# TENSORBOARD_LOGS_PATH=$2 #<Specify path>
# VOCAB_FILE=$3 #<Specify path to file>/gpt2-vocab.json
# MERGE_FILE=$4 #<Specify path to file>/gpt2-merges.txt
# DATA_PATH=$5 #<Specify path and file prefix>_text_document

DATA_DIR="/sharedata/sy/data/exp_data/matrix-206b"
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
# EXP_NAME="cgc_05B_share_exp_cgc_output_cat_ln_residual_tenorm_wo_mlp_pp1_vp1_tp1_ep8_bs4_sq2048"
EXP_NAME="moev2_05B_sigmoid_share1_moe2_output_stack_residual_tenorm_womlp_pp1_vp1_tp1_ep8_bs4_sq2048"
GROUP_NAME="mamba_moe_base"
LOG_DIR="./logs/${EXP_NAME}"
mkdir -p ${LOG_DIR}
# LOG_THROUGHPUT=true

CHECKPOINT_DIR="./checkpoints/${EXP_NAME}"
DATACACHE_DIR="./data-cache/${EXP_NAME}"
TENSORBOARD_DIR="./tensorboard/${EXP_NAME}"
WANDB_DIR="./wandb/${EXP_NAME}"

mkdir -p ${CHECKPOINT_DIR}
mkdir -p ${DATACACHE_DIR}
mkdir -p ${TENSORBOARD_DIR}
mkdir -p ${WANDB_DIR}

# export TRITON_CACHE_DIR="./triton-cache/"
# export TRITON_CACHE_MANAGER="megatron.core.ssm.triton_cache_manager:ParallelFileCacheManager"

GPT_MODEL_ARGS=(
    --hidden-size 2048
    --ffn-hidden-size 8192
    --swiglu
    --num-layers 8
    --num-attention-heads 16
    --group-query-attention
    --num-query-groups 8
    --normalization RMSNorm
    --position-embedding-type rope
    --no-position-embedding
    --seq-length 2048
    --max-position-embeddings 2048
    --rotary-base 10000
    # --attention-backend auto # Can use (flash/fused/unfused/local)

    # --vocab-size 151936
    --tokenizer-type HuggingFaceTokenizer
    --tokenizer-model $TOKENIZER_PATH
    --attention-dropout 0.0
    --hidden-dropout 0.0


    # --use-dist-ckpt
    # --auto-detect-ckpt-format
    --ckpt-format torch
    # --use-distributed-optimizer
    # --no-gradient-accumulation-fusion
    # --overlap-param-gather
    # --overlap-grad-reduce

    # --use-precision-aware-optimizer
    # --exp-avg-dtype fp16
    # --exp-avg-sq-dtype fp16
    # --use-bf16mv-optimizer
    # --main-grads-dtype bf16

    # --reset-position-ids
    # --reset-attention-mask

    # --add-qkv-bias
    --disable-bias-linear
    --untie-embeddings-and-output-weights
    # --cross-entropy-loss-fusion

    --seed 42
    # --no-rope-fusion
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
    --moe-per-layer-logging
    --moe-router-gating-score-type sigmoid
    --moe-output-connection-type stack
    --shared-experts-num 1

    # --cgc-experts-groups 4
    # --cgc-router-topk 1
    # --cgc-router-load-balancing-type aux_loss
    # --cgc-router-gating-score-type softmax
    --moe-router-pre-softmax
    # --experts-output-selector

    --input-conv-freq 4
    --conv-attention-kernel-size 4

)
# GPT_MODEL_ARGS=(
#     --num-layers 32 
#     --hidden-size 4096 
#     --num-attention-heads 96 
#     --seq-length 2048 
#     --max-position-embeddings 2048 
# )
DISTRIBUTED_ARGS=(
    --nproc_per_node $GPUS_PER_NODE 
    --nnodes $NUM_NODES 
    --master_addr $MASTER_ADDR 
    --master_port $MASTER_PORT
)

TRAINING_ARGS=(
    --micro-batch-size 4
    --global-batch-size 1024 
    # --global-batch-size 256
    # --rampup-batch-size 16 16 5859375 
    # --train-iters 
    --train-samples $TRAIN_SAMPLES
    --lr-warmup-samples $LR_WARMUP_SAMPLES
    --lr-decay-samples $LR_DECAY_SAMPLES
    --weight-decay 0.1 
    --adam-beta1 0.9 
    --adam-beta2 0.95 
    --init-method-std 0.006 
    --clip-grad 1.0 
    --bf16
    --lr 5.0e-4
    --lr-decay-style cosine 
    --min-lr 5.0e-5
    --distributed-backend nccl
    --recompute-activations
    # --recompute-granularity full
    # --distribute-saved-activations
    # --recompute-method uniform
    # --recompute-num-layers 2
    # --lr-warmup-fraction .001 
    # --lr-decay-iters 430000 
)

MODEL_PARALLEL_ARGS=(
	--tensor-model-parallel-size 1
	--pipeline-model-parallel-size 1
    # --num-layers-per-virtual-pipeline-stage 2
    --expert-model-parallel-size 8
    --use-distributed-optimizer
    --sequence-parallel
    # --pipeline-model-parallel-size 1 

)

DATA_ARGS=(
    --data-path $DATA_PATH 
    # --vocab-file $VOCAB_FILE 
    # --merge-file $MERGE_FILE 
    --split 99,1,0
)

EVAL_AND_LOGGING_ARGS=(
    --log-interval 10
    --save-interval 500
    --eval-interval 500
    --save $CHECKPOINT_DIR 
    --load $CHECKPOINT_DIR 
    --eval-iters 32
    ### tensorboard & wandb
    --tensorboard-dir $TENSORBOARD_DIR 
    --log-timers-to-tensorboard
    --log-throughput
    --log-params-norm
    --wandb-project $PROJECT_DIR
    --wandb-exp-name $EXP_NAME
    --wandb-entity liuzimo22
    --wandb-group $EXP_NAME
    --wandb-save-dir $WANDB_DIR
)

LOG_FILE="${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log"  

torchrun ${DISTRIBUTED_ARGS[@]} ../../pretrain_cgc.py \
    ${GPT_MODEL_ARGS[@]} \
    ${MOE_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${MODEL_PARALLEL_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${EVAL_AND_LOGGING_ARGS[@]} 2>&1 | tee ${LOG_FILE}
    
    