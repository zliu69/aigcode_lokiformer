#!/bin/bash

# Use: ./train.sh <data-path> <tokenizer-path>

# MODEL_SCALE="2b" # or "8B"
MODEL_SCALE="356M"
# MODEL_SCALE="20b"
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
        EXPERT_MODEL_PARALLEL_SIZE=8
        NUM_LAYERS=32
        HIDDEN_SIZE=1024
        FFN_HIDDEN_SIZE=4096
        NUM_ATTENTION_HEADS=8
        GLOBAL_BATCH_SIZE=1024
        ;;
    "1.2b") 
        TENSOR_MODEL_PARALLEL_SIZE=1
        EXPERT_MODEL_PARALLEL_SIZE=8
        NUM_LAYERS=48
        HIDDEN_SIZE=1024
        FFN_HIDDEN_SIZE=4096
        NUM_ATTENTION_HEADS=16
        GLOBAL_BATCH_SIZE=2048
        ;;
    "2b") 
        TENSOR_MODEL_PARALLEL_SIZE=1
        EXPERT_MODEL_PARALLEL_SIZE=8
        NUM_LAYERS=48
        HIDDEN_SIZE=1024
        FFN_HIDDEN_SIZE=4096
        NUM_ATTENTION_HEADS=16
        GLOBAL_BATCH_SIZE=512
        ;;
    "7b") 
        TENSOR_MODEL_PARALLEL_SIZE=8
        EXPERT_MODEL_PARALLEL_SIZE=8
        NUM_LAYERS=48
        HIDDEN_SIZE=2048
        FFN_HIDDEN_SIZE=8192
        NUM_ATTENTION_HEADS=16
        GLOBAL_BATCH_SIZE=512
        ;;
    "13b") 
        TENSOR_MODEL_PARALLEL_SIZE=8
        EXPERT_MODEL_PARALLEL_SIZE=8
        NUM_LAYERS=32
        HIDDEN_SIZE=4096
        FFN_HIDDEN_SIZE=16384
        NUM_ATTENTION_HEADS=32
        GLOBAL_BATCH_SIZE=1024
        ;;
    "20b")
        TENSOR_MODEL_PARALLEL_SIZE=8
        NUM_LAYERS=56
        HIDDEN_SIZE=4096
        FFN_HIDDEN_SIZE=16384
        NUM_ATTENTION_HEADS=32
        GLOBAL_BATCH_SIZE=1024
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

# DATA_DIR="/sharedata/sy/data/matrix-206b"
# DATA_PATH="
# ${DATA_DIR}/cc_en.0000_text_document 
# ${DATA_DIR}/cc_en.0001_text_document 
# ${DATA_DIR}/cc_en.0002_text_document 
# ${DATA_DIR}/cc_en.0003_text_document 
# ${DATA_DIR}/cc_en.0004_text_document
# ${DATA_DIR}/cc_zh.0000_text_document 
# ${DATA_DIR}/cc_zh.0001_text_document 
# ${DATA_DIR}/cc_zh.0002_text_document 
# ${DATA_DIR}/cc_zh.0003_text_document 
# ${DATA_DIR}/cc_zh.0004_text_document 
# ${DATA_DIR}/book_all.0000_text_document 
# ${DATA_DIR}/wiki_all.0000_text_document 
# ${DATA_DIR}/paper_all.0000_text_document 
# ${DATA_DIR}/code_code.0000_text_document 
# ${DATA_DIR}/code_code.0001_text_document 
# ${DATA_DIR}/code_code.0002_text_document 
# ${DATA_DIR}/cc_math.0000_text_document 
# ${DATA_DIR}/instruction_all.0000_text_document  
# "
# # VOCAB_FILE="/cpfs01/shared/public/sy/model/gpt2/vocab.json"
# # MERGE_FILE="/cpfs01/shared/public/sy/model/gpt2/merges.txt"
# TOKENIZER_PATH="/sharedata/sy/model/map_neo_7b"
# PROJECT_DIR="mamba_moe"
# EXP_NAME="hymba_moe_h200_bf16_new_megatron_baseline_v2"
# # EXP_NAME="test_test_1"
# LOG_DIR="./logs/${EXP_NAME}"
# mkdir -p ${LOG_DIR}
# LOG_THROUGHPUT=true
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
EXP_NAME="mamba_moev2_swiglu_test_sq2048_hs1024_ln32_05b_tp1_ep8_convatt_knatt_sy_megatron"

GROUP_NAME="mamba_moe_test"
LOG_DIR="./logs/${EXP_NAME}"
mkdir -p ${LOG_DIR}



export NCCL_IB_SL=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_IB_TIMEOUT=19
export NCCL_IB_QPS_PER_CONNECTION=4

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

# SEQ_LEN=4096
SEQ_LEN=2048
TRAIN_SAMPLES=50292968  # 206b tokens / 4096
LR_WARMUP_SAMPLES=40000
LR_DECAY_SAMPLES=50252968 # TRAIN_SAMPLES - LR_WARMUP_SAMPLES
# TRAIN_SAMPLES=2441406  # 10b tokens / 4096
# LR_WARMUP_SAMPLES=10000
# LR_DECAY_SAMPLES=2431406 # TRAIN_SAMPLES - LR_WARMUP_SAMPLES

# for contextual_parallel - context-parallel-size
# --position-embedding-type rope \
#        --rotary-base 30000 \

options=" \
        --tensor-model-parallel-size ${TENSOR_MODEL_PARALLEL_SIZE} \
        --expert-model-parallel-size ${EXPERT_MODEL_PARALLEL_SIZE} \
        --sequence-parallel \
        --pipeline-model-parallel-size 1 \
        --use-flash-attn \
        --swiglu \
        --use-distributed-optimizer \
        --ckpt-format torch \
        --overlap-param-gather \
        --overlap-grad-reduce \
        --untie-embeddings-and-output-weights \
        --init-method-std 0.006 \
        --position-embedding-type none \
        --num-layers ${NUM_LAYERS} \
        --hidden-size ${HIDDEN_SIZE} \
        --ffn-hidden-size ${FFN_HIDDEN_SIZE} \
        --num-attention-heads ${NUM_ATTENTION_HEADS} \
        --hybrid-attention-ratio 0.08 \
        --hybrid-mlp-ratio 0.5 \
        --seq-length ${SEQ_LEN} \
        --max-position-embeddings ${SEQ_LEN} \
        --train-samples ${TRAIN_SAMPLES} \
        --lr-warmup-samples ${LR_WARMUP_SAMPLES} \
        --lr-decay-samples ${LR_DECAY_SAMPLES} \
        --save ${CHECKPOINT_DIR} \
        --load ${CHECKPOINT_DIR} \
        --data-path ${DATA_PATH} \
        --data-cache-path ${DATACACHE_DIR} \
        --split 99,1,0 \
        --tokenizer-type HuggingFaceTokenizer \
        --tokenizer-model ${TOKENIZER_PATH} \
        --distributed-backend nccl \
        --micro-batch-size 4 \
        --global-batch-size ${GLOBAL_BATCH_SIZE} \
        --lr 5.0e-4 \
        --min-lr 5.0e-5 \
        --lr-decay-style cosine \
        --weight-decay 0.1 \
        --clip-grad 1.0 \
        --attention-dropout 0.0 \
        --hidden-dropout 0.0 \
        --disable-bias-linear \
        --normalization RMSNorm \
        --adam-beta1 0.9 \
        --adam-beta2 0.95 \
        --log-interval 10 \
        --save-interval 1000 \
        --eval-interval 500 \
        --eval-iters 32 \
        --bf16 \
        --use-mcore-models \
        --no-create-attention-mask-in-dataloader \
        --tensorboard-dir ${TENSORBOARD_DIR} \
        --wandb-project ${PROJECT_DIR} \
        --wandb-exp-name ${EXP_NAME} \
        --wandb-entity liuzimo22 \
        --wandb-group ${GROUP_NAME} \
        --wandb-save-dir ${WANDB_DIR} \
        --log-timers-to-tensorboard \
        --log-throughput \
        --num-experts 8 \
        --moe-router-topk 2 \
        --num-shared-experts 1 \
        --moe-router-score-function sigmoid \
        --moe-ffn-hidden-size ${FFN_HIDDEN_SIZE} \
        --moe-shared-expert-intermediate-size ${FFN_HIDDEN_SIZE} \
        --moe-shared-expert-overlap \
        --moe-router-load-balancing-type aux_loss \
        --moe-aux-loss-coeff 1e-2 \
        --moe-grouped-gemm \
        --moe-token-dispatcher-type alltoall \
        --overlap-param-gather \
        --overlap-grad-reduce \
        --multi-latent-attention \
        --q-lora-rank 512 \
        --kv-lora-rank 512 \
        --qk-head-dim 128 \
        --qk-pos-emb-head-dim 64 \
        --v-head-dim 128 \
        --use-knowledge-block \
        --knowledge-block-freq 16 \
        --knowledge-block-fields-num 32 \
        --knowledge-block-heads-num 32 \
        --knowledge-block-heads-dim 128 \
        --input-conv-freq 16 \
        --conv-attention-kernel-size 4
       "
       
    #    --context-parallel-size 8 " 
       
     
LOG_FILE="${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log"      

# torchrun --nproc_per_node 8 ../../pretrain_mamba.py ${options}
torchrun --nproc_per_node 8 --log_dir ${LOG_DIR} ../../pretrain_mamba_moe.py ${options} 2>&1 | tee ${LOG_FILE}