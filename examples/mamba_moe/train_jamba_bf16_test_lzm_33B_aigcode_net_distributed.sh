#!/bin/bash

# Use: ./train.sh <data-path> <tokenizer-path>

# MODEL_SCALE="2b" # or "8B"

# MODEL_SCALE="20b"
# embedding: 0.53b

# in moe setting  450M - 1.22b
# in moe setting  450M -> 2.5B
# in moe setting 8b -> 20.24B
# in moe setting 7b-> 16 experts, 7.52b, 48 layers, 2048 hidden, attn_heads = 16
# 13b v1 , 8 experts, 32 layers, 4096 hidden, attn_heads = 32 (12.3b 1.47 * 8 + 0.53)
# 1.2b, 8 experts, 48 layers. 1024 hidden, attn_heads = 16
# 2b,  16 experts, 48 layers. 1024 hidden, attn_heads = 16

MAX_RETRIES=60  # 最大重试次数
RETRY_INTERVAL=5  # 每次重试的间隔时间（秒）

# 循环执行 nslookup，直到成功解析地址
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

export MASTER_IP=$(nslookup $MASTER_ADDR | grep "Address:" | tail -n 1 | awk '{print $2}')
MODEL_SCALE="33b"
case "${MODEL_SCALE}" in
    "356M")
        TENSOR_MODEL_PARALLEL_SIZE=1
        EXPERT_MODEL_PARALLEL_SIZE=8
        PIPELINE_MODEL_PARALLEL_SIZE=1
        NUM_LAYERS=16
        HIDDEN_SIZE=1024
        FFN_HIDDEN_SIZE=4096
        NUM_ATTENTION_HEADS=8
        GLOBAL_BATCH_SIZE=1024
        ;;
    "1.2b") 
        TENSOR_MODEL_PARALLEL_SIZE=1
        EXPERT_MODEL_PARALLEL_SIZE=8
        PIPELINE_MODEL_PARALLEL_SIZE=1
        NUM_LAYERS=48
        HIDDEN_SIZE=1024
        FFN_HIDDEN_SIZE=4096
        NUM_ATTENTION_HEADS=16
        GLOBAL_BATCH_SIZE=2048
        ;;
    "2b") 
        TENSOR_MODEL_PARALLEL_SIZE=1
        EXPERT_MODEL_PARALLEL_SIZE=8
        PIPELINE_MODEL_PARALLEL_SIZE=1
        NUM_LAYERS=8
        HIDDEN_SIZE=5120
        FFN_HIDDEN_SIZE=14336
        NUM_ATTENTION_HEADS=16
        GLOBAL_BATCH_SIZE=512
        ;;
    "7b") 
        TENSOR_MODEL_PARALLEL_SIZE=8
        EXPERT_MODEL_PARALLEL_SIZE=8
        PIPELINE_MODEL_PARALLEL_SIZE=1
        NUM_LAYERS=48
        HIDDEN_SIZE=2048
        FFN_HIDDEN_SIZE=8192
        NUM_ATTENTION_HEADS=16
        GLOBAL_BATCH_SIZE=512
        ;;
    "20b") 
        TENSOR_MODEL_PARALLEL_SIZE=1
        EXPERT_MODEL_PARALLEL_SIZE=8
        PIPELINE_MODEL_PARALLEL_SIZE=1
        NUM_LAYERS=18
        HIDDEN_SIZE=4096
        FFN_HIDDEN_SIZE=8192
        NUM_ATTENTION_HEADS=32
        GLOBAL_BATCH_SIZE=256
        ;;
    "33b")
        TENSOR_MODEL_PARALLEL_SIZE=1
        EXPERT_MODEL_PARALLEL_SIZE=2
        PIPELINE_MODEL_PARALLEL_SIZE=4
        NUM_LAYERS=16
        HIDDEN_SIZE=4096
        FFN_HIDDEN_SIZE=8192
        NUM_ATTENTION_HEADS=32
        GLOBAL_BATCH_SIZE=16384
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
# DATA_DIR="/sharedata/sy/data/exp_data/matrix-206b"
DATA_DIR="/sharedata/sy/data/matrix-206b/"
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
# PROJECT_DIR="mamba_moe"
# EXP_NAME="jamba_moev2_convatt_knblock_mlav2_swiglu_test_sq4096_hs256_ln18_33b_tp1_ep8_megatron_h200v7_moerecompute_0303"

# GROUP_NAME="mamba_moe_test"
# LOG_DIR="./logs/${EXP_NAME}"
# mkdir -p ${LOG_DIR}



export NCCL_IB_SL=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_IB_TIMEOUT=19
export NCCL_IB_QPS_PER_CONNECTION=32
export NCCL_SOCKET_NTHREADS=8
# export NCCL_BLOCKING_WAIT=1

# export GPUS_PER_NODE=8
# # Change for multinode config
# export MASTER_ADDR="10.0.20.127"
# # export MASTER_ADDR=localhost
# export MASTER_PORT=6000
# export NUM_NODES=2
# export NODE_RANK=1
# export WORLD_SIZE=$(($GPUS_PER_NODE*$NUM_NODES))
# 从环境变量中读取值
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
# MASTER_ADDR=${MASTER_ADDR:-"localhost"}
MASTER_IP=${MASTER_IP:-"localhost"}
MASTER_PORT=${MASTER_PORT:-6000}
NUM_NODES=${NUM_NODES:-1}
NODE_RANK=${NODE_RANK:-0}
WORLD_SIZE=$(($GPUS_PER_NODE*$NUM_NODES))

# 打印环境变量的值
echo "GPUS_PER_NODE: $GPUS_PER_NODE"
echo "MASTER_IP: $MASTER_IP"
echo "MASTER_PORT: $MASTER_PORT"
echo "NUM_NODES: $NUM_NODES"
echo "NODE_RANK: $NODE_RANK"
echo "WORLD_SIZE: $WORLD_SIZE"

export MASTER_ADDR=$MASTER_IP
export MASTER_PORT=6000
export NODE_RANK=$NODE_RANK
export NNODES=$NUM_NODES
export WORLD_SIZE=$WORLD_SIZE


PROJECT_DIR="mamba_moe"
EXP_NAME="jamba_moev2_convatt_knblock_mlav2_swiglu_test_sq4096_hs4096_bs16384_mbs2_ln16_33b_tp1_ep1_pp4_sample_test_aigcode_net_dist_new_32n256gpu_v2"

GROUP_NAME="mamba_moe_test"
LOG_DIR="./logs/${EXP_NAME}_${NODE_RANK}"
mkdir -p ${LOG_DIR}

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
SEQ_LEN=4096
TRAIN_SAMPLES=50292968  # 206b tokens / 4096
LR_WARMUP_SAMPLES=40000
# LR_WARMUP_SAMPLES=200000
LR_DECAY_SAMPLES=50252968  # TRAIN_SAMPLES - LR_WARMUP_SAMPLES
# TRAIN_SAMPLES=2441406  # 10b tokens / 4096
# LR_WARMUP_SAMPLES=10000
# LR_DECAY_SAMPLES=2431406 # TRAIN_SAMPLES - LR_WARMUP_SAMPLES


# options=" \
#         --tensor-model-parallel-size ${TENSOR_MODEL_PARALLEL_SIZE} \
#         --expert-model-parallel-size ${EXPERT_MODEL_PARALLEL_SIZE} \
#         --sequence-parallel \
#         --pipeline-model-parallel-size 1 \
#         --use-flash-attn \
#         --swiglu \
#         --use-distributed-optimizer \
#         --ckpt-format torch \
#         --overlap-param-gather \
#         --overlap-grad-reduce \
#         --untie-embeddings-and-output-weights \
#         --init-method-std 0.006 \
#         --position-embedding-type none \
#         --num-layers ${NUM_LAYERS} \
#         --hidden-size ${HIDDEN_SIZE} \
#         --ffn-hidden-size ${FFN_HIDDEN_SIZE} \
#         --num-attention-heads ${NUM_ATTENTION_HEADS} \
#         --hybrid-attention-ratio 0.08 \
#         --hybrid-mlp-ratio 0.5 \
#         --seq-length ${SEQ_LEN} \
#         --max-position-embeddings ${SEQ_LEN} \
#         --train-samples ${TRAIN_SAMPLES} \
#         --lr-warmup-samples ${LR_WARMUP_SAMPLES} \
#         --lr-decay-samples ${LR_DECAY_SAMPLES} \
#         --save ${CHECKPOINT_DIR} \
#         --load ${CHECKPOINT_DIR} \
#         --data-path ${DATA_PATH} \
#         --data-cache-path ${DATACACHE_DIR} \
#         --split 99,1,0 \
#         --tokenizer-type HuggingFaceTokenizer \
#         --tokenizer-model ${TOKENIZER_PATH} \
#         --distributed-backend nccl \
#         --micro-batch-size 4 \
#         --global-batch-size ${GLOBAL_BATCH_SIZE} \
#         --lr 5.0e-4 \
#         --min-lr 5.0e-5 \
#         --lr-decay-style cosine \
#         --weight-decay 0.1 \
#         --clip-grad 1.0 \
#         --attention-dropout 0.0 \
#         --hidden-dropout 0.0 \
#         --disable-bias-linear \
#         --normalization RMSNorm \
#         --adam-beta1 0.9 \
#         --adam-beta2 0.95 \
#         --log-interval 10 \
#         --save-interval 1000 \
#         --eval-interval 500 \
#         --eval-iters 32 \
#         --bf16 \
#         --use-mcore-models \
#         --no-create-attention-mask-in-dataloader \
#         --tensorboard-dir ${TENSORBOARD_DIR} \
#         --wandb-project ${PROJECT_DIR} \
#         --wandb-exp-name ${EXP_NAME} \
#         --wandb-entity liuzimo22 \
#         --wandb-group ${GROUP_NAME} \
#         --wandb-save-dir ${WANDB_DIR} \
#         --log-timers-to-tensorboard \
#         --log-throughput \

#         --num-experts 8 \
#         --moe-router-topk 2 \
#         --num-shared-experts 1 \
#         --moe-router-score-function sigmoid \
#         --moe-ffn-hidden-size ${FFN_HIDDEN_SIZE} \
#         --moe-shared-expert-intermediate-size ${FFN_HIDDEN_SIZE} \
#         --moe-shared-expert-overlap \
#         --moe-router-load-balancing-type aux_loss \
#         --moe-aux-loss-coeff 1e-2 \
#         --moe-grouped-gemm \
#         --moe-token-dispatcher-type alltoall \

#         --overlap-param-gather \
#         --overlap-grad-reduce \
#         --multi-latent-attention \
#         --q-lora-rank 512 \
#         --kv-lora-rank 512 \
#         --qk-head-dim 128 \
#         --qk-pos-emb-head-dim 64 \
#         --v-head-dim 128 \
#         --use-knowledge-block \
#         --knowledge-block-freq 16 \
#         --knowledge-block-fields-num 32 \
#         --knowledge-block-heads-num 32 \
#         --knowledge-block-heads-dim 128 \
#         --input-conv-freq 16 \
#         --conv-attention-kernel-size 4
#        "
       
#     #    --context-parallel-size 8 " 
       
     
# LOG_FILE="${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log" 


GPT_MODEL_ARGS=(
    --hidden-size $HIDDEN_SIZE
    --ffn-hidden-size $FFN_HIDDEN_SIZE
    --swiglu
    --num-layers $NUM_LAYERS
    --num-attention-heads $NUM_ATTENTION_HEADS
    # --group-query-attention
    # --num-query-groups 8
    --normalization RMSNorm
    --position-embedding-type none
    # --no-position-embedding
    --seq-length $SEQ_LEN
    --max-position-embeddings $SEQ_LEN
    # --rotary-base 10000
    --attention-backend unfused # Can use (flash/fused/unfused/local)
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


    --use-precision-aware-optimizer
    --exp-avg-dtype fp16
    --exp-avg-sq-dtype fp16
    # --use-bf16mv-optimizer
    # --main-grads-dtype bf16

    # --reset-position-ids
    # --reset-attention-mask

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
    --rotary-base 10000

    # knowledge block
    --use-knowledge-block
    --knowledge-block-freq 4
    # --knowledge-block-start-layer-idx 5
    --knowledge-block-fields-num 64
    --knowledge-block-heads-num 32
    --knowledge-block-heads-dim 128
    
    --seed 42
    # --no-rope-fusion

    --use-mcore-models
    --no-create-attention-mask-in-dataloader
)

MOE_ARGS=(
    --num-experts 18
    --moe-router-topk 2
    # --moe-per-layer-logging

    # --moe-router-gating-score-type sigmoid
    --moe-router-score-function sigmoid
    --moe-ffn-hidden-size $FFN_HIDDEN_SIZE
    --moe-shared-expert-intermediate-size $FFN_HIDDEN_SIZE
    --moe-shared-expert-overlap
    --moe-router-load-balancing-type aux_loss
    --moe-aux-loss-coeff 1e-2
    --moe-grouped-gemm
    --moe-token-dispatcher-type alltoall

    --input-conv-freq 4
    # --input-conv-start-layer-idx 5
    --conv-attention-kernel-size 4

    # --moe-layer-recompute

    # --moe-shared-expert-intermediate-size 8192
    # --moe-shared-expert-overlap

    # --moe-router-gating-score-type softmax
    # --moe-output-connection-type stack
)

MAMBA_ARGS=(
    --hybrid-attention-ratio 0.25
    --hybrid-mlp-ratio 0.5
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
    --node_rank $NODE_RANK
    --master_addr $MASTER_ADDR 
    --master_port $MASTER_PORT
)

TRAINING_ARGS=(
    --micro-batch-size 2
    --global-batch-size $GLOBAL_BATCH_SIZE 
    # --global-batch-size 32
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
    # --recompute-activations

    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1

    # --distribute-saved-activations
   
    # --lr-warmup-fraction .001 
    # --lr-decay-iters 430000 
)

MODEL_PARALLEL_ARGS=(
	# --tensor-model-parallel-size 1
	# --pipeline-model-parallel-size 1
    # # --num-layers-per-virtual-pipeline-stage 2
    # --expert-model-parallel-size 8
    
    # --sequence-parallel
    --tensor-model-parallel-size $TENSOR_MODEL_PARALLEL_SIZE
    --expert-model-parallel-size $EXPERT_MODEL_PARALLEL_SIZE
    --sequence-parallel
    --pipeline-model-parallel-size $PIPELINE_MODEL_PARALLEL_SIZE
    --overlap-param-gather
    --overlap-grad-reduce
    # --use-ring-exchange-p2p
    # --pipeline-model-parallel-size 1 

)

DATA_ARGS=(
    --data-path $DATA_PATH 
    --data-cache-path $DATACACHE_DIR
    # --vocab-file $VOCAB_FILE 
    # --merge-file $MERGE_FILE 
    --split 99,1,0
    --dataloader-type cyclic
)

EVAL_AND_LOGGING_ARGS=(
    --log-interval 10
    --save-interval 1000 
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
    --wandb-group $GROUP_NAME
    --wandb-save-dir $WANDB_DIR
)

LOG_FILE="${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log"  

torchrun ${DISTRIBUTED_ARGS[@]} ../../pretrain_mamba_moe_exp.py \
    ${GPT_MODEL_ARGS[@]} \
    ${MOE_ARGS[@]} \
    ${MAMBA_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${MODEL_PARALLEL_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${EVAL_AND_LOGGING_ARGS[@]} 2>&1 | tee ${LOG_FILE}
    
    

# torchrun --nproc_per_node 8 ../../pretrain_mamba.py ${options}
# torchrun --nproc_per_node 8 --log_dir ${LOG_DIR} ../../pretrain_mamba_moe.py ${options} 2>&1 | tee ${LOG_FILE}