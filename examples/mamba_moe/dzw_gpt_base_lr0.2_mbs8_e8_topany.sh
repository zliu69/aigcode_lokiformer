#!/bin/bash
# MAX_RETRIES=100  # 最大重试次数
# RETRY_INTERVAL=10  # 每次重试的间隔时间（秒）

# # 循环执行 nslookup，直到成功解析地址
# retry_count=0
# while true; do
#     # 执行 nslookup 命令
#     nslookup_output=$(nslookup "$MASTER_ADDR" 2>&1)
#     nslookup_status=$?

#     # 检查 nslookup 是否成功
#     if [ $nslookup_status -eq 0 ]; then
#         echo "Successfully resolved $MASTER_ADDR"
#         break  # 成功解析后退出循环
#     else
#         echo "Failed to resolve $MASTER_ADDR (Attempt $retry_count/$MAX_RETRIES):"
#         echo "$nslookup_output"
#         retry_count=$((retry_count + 1))

#         # 如果达到最大重试次数，退出脚本
#         if [ $retry_count -ge $MAX_RETRIES ]; then
#             echo "Failed to resolve $MASTER_ADDR after $MAX_RETRIES attempts. Exiting."
#             exit 1
#         fi

#         # 等待一段时间后重试
#         echo "Retrying in $RETRY_INTERVAL seconds..."
#         sleep $RETRY_INTERVAL
#     fi
# done
# sleep $RETRY_INTERVAL
# nslookup $MASTER_ADDR
# export MASTER_IP=$(nslookup $MASTER_ADDR | grep "Address:" | tail -n 1 | awk '{print $2}')
export CUDA_PATH=/usr/local/cuda
export CUDA_HOME=/usr/local/cuda
export CUDNN_PATH=/usr
export CXX=/usr/bin/g++
export PATH=$CUDA_PATH/bin:$PATH


source /home/aigc/zimoliu/miniforge3/bin/activate
conda activate torch26_te24_cu126
sysctl -w fs.file-max=102400
ulimit -n 65536
sysctl -w vm.max_map_count=262144

MODEL_SCALE="356M"
case "${MODEL_SCALE}" in
    "356M")
        TENSOR_MODEL_PARALLEL_SIZE=1
        CONTEXT_PARALLEL_SIZE=1
        EXPERT_MODEL_PARALLEL_SIZE=4
        PIPELINE_MODEL_PARALLEL_SIZE=2
        NUM_LAYERS=8
        HIDDEN_SIZE=1024
        FFN_HIDDEN_SIZE=4096
        NUM_ATTENTION_HEADS=32
        GLOBAL_BATCH_SIZE=512
        ;;
    "1.2b") 
        TENSOR_MODEL_PARALLEL_SIZE=2
        EXPERT_MODEL_PARALLEL_SIZE=4
        PIPELINE_MODEL_PARALLEL_SIZE=1
        NUM_LAYERS=48
        HIDDEN_SIZE=1024
        FFN_HIDDEN_SIZE=4096
        NUM_ATTENTION_HEADS=16
        GLOBAL_BATCH_SIZE=2048
        ;;
    "2b") 
        TENSOR_MODEL_PARALLEL_SIZE=2
        EXPERT_MODEL_PARALLEL_SIZE=4
        PIPELINE_MODEL_PARALLEL_SIZE=1
        NUM_LAYERS=8
        HIDDEN_SIZE=5120
        FFN_HIDDEN_SIZE=14336
        NUM_ATTENTION_HEADS=16
        GLOBAL_BATCH_SIZE=512
        ;;
    "7b") 
        TENSOR_MODEL_PARALLEL_SIZE=4
        EXPERT_MODEL_PARALLEL_SIZE=2
        PIPELINE_MODEL_PARALLEL_SIZE=1
        NUM_LAYERS=48
        HIDDEN_SIZE=2048
        FFN_HIDDEN_SIZE=8192
        NUM_ATTENTION_HEADS=16
        GLOBAL_BATCH_SIZE=512
        ;;
    "20b") 
        TENSOR_MODEL_PARALLEL_SIZE=2
        EXPERT_MODEL_PARALLEL_SIZE=4
        PIPELINE_MODEL_PARALLEL_SIZE=1
        NUM_LAYERS=18
        HIDDEN_SIZE=4096
        FFN_HIDDEN_SIZE=8192
        NUM_ATTENTION_HEADS=32
        GLOBAL_BATCH_SIZE=256
        ;;
    "60b")
        TENSOR_MODEL_PARALLEL_SIZE=4
        EXPERT_MODEL_PARALLEL_SIZE=2
        PIPELINE_MODEL_PARALLEL_SIZE=1
        NUM_LAYERS=8
        HIDDEN_SIZE=2048
        FFN_HIDDEN_SIZE=8192
        NUM_ATTENTION_HEADS=16
        GLOBAL_BATCH_SIZE=1024
        ;;
    *)
        echo "Invalid version specified"
        exit 1
        ;;
esac

# DATA_DIR="/sharedata/sy/data/matrix-206b/"

DATA_PATH="
/sharedata/zimoliu/data/res_stage_256k/all_sampled_256k_20b/ChineseWebText2_0.75_0.056_0
/sharedata/zimoliu/data/res_stage_256k/all_sampled_256k_20b/Retrieve-Pile_0.5_sampled_0.025_0
/sharedata/zimoliu/data/res_stage_256k/all_sampled_256k_20b/DCLM-pro_0.6_tokens_0.0167_0
/sharedata/zimoliu/data/res_stage_256k/all_sampled_256k_20b/fineweb-edu-chinese-V2.1-4-5_1.0_0.114_0
/sharedata/zimoliu/data/res_stage_256k/all_sampled_256k_20b/PreSelect-100B_0.5_sampled_0.0513_0
/sharedata/zimoliu/data/res_stage_256k/all_sampled_256k_20b/long_opencoder_sampled_0.111_0
/sharedata/zimoliu/data/res_stage_256k/long_context/long_DCLM_pro_1.0_0
/sharedata/zimoliu/data/res_stage_256k/long_context/long_arxiv_1.0_0
/sharedata/zimoliu/data/res_stage_256k/long_context/long_freelaw_1.0_0
/sharedata/zimoliu/data/res_stage_256k/long_context/long_pg19_1.0_0
/sharedata/zimoliu/data/res_stage_256k/long_context/long_phil_papers_1.0_0
/sharedata/zimoliu/data/res_stage_256k/long_context/long_pubmed_1.0_0
/sharedata/zimoliu/data/res_stage_256k/long_context/long-fineweb-edu-chinese-V2.1_en_1.0_0
/sharedata/zimoliu/data/res_stage_256k/long_context/long-fineweb-edu-chinese-V2.1_zh_1.0_0

"
TOKENIZER_PATH="/workspace/zimoliu/models/Qwen2.5-1.5B-Instruct-tokenizer"

#export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
#export CUDA_LAUNCH_BLOCKING=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_SOCKET_NTHREADS=8
# export NCCL_IB_SL=1
export NCCL_IB_DISABLE=0
export NCCL_TIMEOUT=600 
# export NCCL_IB_GID_INDEX=3
# export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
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


PROJECT_DIR="MambaTest"
EXP_NAME="dzw_gpt_base_lr0.2_mbs8_e8_topany"
GROUP_NAME="MambaTest"
LOG_DIR="./logs/${EXP_NAME}_${NODE_RANK}"
mkdir -p ${LOG_DIR}

# CHECKPOINT_DIR="./checkpoints/${EXP_NAME}"
CHECKPOINT_SAVE_DIR="/sharedata/dzw/ckpts/${EXP_NAME}"
#CHECKPOINT_LOAD_DIR="./checkpoints/jamba_mla_sq4096_hs2048_bs2048_mbs2_ln8_1.2b_tp1_ep4_pp2_v2_SSMAX_v3"
DATACACHE_DIR="/sharedata/dzw/data-cache/${EXP_NAME}"
TENSORBOARD_DIR="./tensorboard/${EXP_NAME}"
WANDB_DIR="./wandb/${EXP_NAME}"
LOAD_CHECKPOINT_DIR="/sharedata/dzw/ckpts/${EXP_NAME}"



export WANDB_API_KEY=fe558e003538bae8b437d30d26dc874c6f5fc6d0

mkdir -p ${CHECKPOINT_SAVE_DIR}
mkdir -p ${DATACACHE_DIR}
mkdir -p ${TENSORBOARD_DIR}
mkdir -p ${WANDB_DIR}
mkdir -p ${LOAD_CHECKPOINT_DIR}
# export TRITON_CACHE_DIR="./triton-cache/"
# export TRITON_CACHE_MANAGER="megatron.core.ssm.triton_cache_manager:ParallelFileCacheManager"


SEQ_LEN=4096
TRAIN_SAMPLES=5600000 # 1600b tokens
LR_WARMUP_SAMPLES=640000
LR_DECAY_SAMPLES=25536000  # TRAIN_SAMPLES - LR_WARMUP_SAMPLES




GPT_MODEL_ARGS=(
    --hidden-size $HIDDEN_SIZE
    --ffn-hidden-size $FFN_HIDDEN_SIZE
    --swiglu
    --num-layers $NUM_LAYERS
    --num-attention-heads $NUM_ATTENTION_HEADS
    --normalization LayerNorm
    --position-embedding-type rope
    --seq-length $SEQ_LEN
    --max-position-embeddings $SEQ_LEN
    --attention-backend fused
    --tokenizer-type HuggingFaceTokenizer
    --tokenizer-model $TOKENIZER_PATH
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --use-dist-ckpt
    --auto-detect-ckpt-format
    --ckpt-format torch
    --use-distributed-optimizer
    --disable-bias-linear
    --untie-embeddings-and-output-weights
    --use-mcore-models
    --no-create-attention-mask-in-dataloader


    # --recompute-activations
    # --recompute-granularity full


)

MOE_ARGS=(
    --num-experts 8
    --moe-router-topk 2
    --moe-router-score-function sigmoid
    --moe-ffn-hidden-size $FFN_HIDDEN_SIZE
    --moe-shared-expert-intermediate-size $FFN_HIDDEN_SIZE
    --moe-shared-expert-overlap
    --moe-router-load-balancing-type aux_loss
    --moe-aux-loss-coeff 1e-2
    --moe-grouped-gemm
    --moe-token-dispatcher-type alltoall


    --moe-router-type topany
    --moe-max-expert-num 3
    --moe-gate-init-t 0.9
    --moe-use-optimized-topany
    --moe-min-capacity 1
    --moe-router-enable-expert-bias
    --moe-use-gamoe-gate

)

TRAINING_ARGS=(
    --micro-batch-size 8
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
    --lr 3e-4
    --lr-decay-style cosine
    --min-lr 1e-5
    --distributed-backend nccl
    # --use-flash-attn
    --transformer-impl transformer_engine
    

)

MODEL_PARALLEL_ARGS=(
    --tensor-model-parallel-size $TENSOR_MODEL_PARALLEL_SIZE
    --pipeline-model-parallel-size $PIPELINE_MODEL_PARALLEL_SIZE
    --sequence-parallel
    --use-distributed-optimizer
    --overlap-param-gather
    --overlap-grad-reduce
    --encoder-tensor-model-parallel-size 0
    --encoder-pipeline-model-parallel-size 0
    --context-parallel-size 1
)

DATA_ARGS=(
    --data-path $DATA_PATH
    --data-cache-path $DATACACHE_DIR
    --split 99,1,0
    --dataloader-type cyclic
    --num-workers 8
    --s3
)

EVAL_AND_LOGGING_ARGS=(
    --log-interval 10
    --save-interval 1000
    --eval-interval 1000
    --save $CHECKPOINT_SAVE_DIR
    --load $LOAD_CHECKPOINT_DIR
    --eval-iters 128
    --timing-log-level 2
    --timing-log-option minmax
    --tensorboard-dir $TENSORBOARD_DIR
    --log-timers-to-tensorboard
    --log-throughput
    --log-params-norm
    --log-timers-to-tensorboard
    --no-barrier-with-level-1-timing
    --wandb-project $PROJECT_DIR
    --wandb-exp-name $EXP_NAME
    --wandb-entity yteam
    --wandb-group $GROUP_NAME
    --wandb-save-dir $WANDB_DIR
)

LOG_FILE="${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log"

# 添加分布式训练参数
DISTRIBUTED_ARGS=(
    --nproc_per_node $GPUS_PER_NODE
    --nnodes $NUM_NODES
    --node_rank $NODE_RANK
    --master_addr $MASTER_ADDR
    --master_port $MASTER_PORT
)




torchrun ${DISTRIBUTED_ARGS[@]} ../../pretrain_gpt.py \
    ${GPT_MODEL_ARGS[@]} \
    ${MOE_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${MODEL_PARALLEL_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${EVAL_AND_LOGGING_ARGS[@]} 2>&1 | tee ${LOG_FILE}
