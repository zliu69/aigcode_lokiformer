#!/bin/bash
MAX_RETRIES=100  # 最大重试次数
RETRY_INTERVAL=10  # 每次重试的间隔时间（秒）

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
sleep $RETRY_INTERVAL
nslookup $MASTER_ADDR
export MASTER_IP=$(nslookup $MASTER_ADDR | grep "Address:" | tail -n 1 | awk '{print $2}')

export CUDA_PATH=/usr/local/cuda
export CUDA_HOME=/usr/local/cuda
export CUDNN_PATH=/usr
export CXX=/usr/bin/g++
export PATH=$CUDA_PATH/bin:$PATH
sysctl -w fs.file-max=102400
ulimit -n 65536
sysctl -w vm.max_map_count=262144
MODEL_SCALE="60b"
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
        EXPERT_MODEL_PARALLEL_SIZE=2
        PIPELINE_MODEL_PARALLEL_SIZE=4
        NUM_LAYERS=4
        HIDDEN_SIZE=4096
        FFN_HIDDEN_SIZE=8192
        NUM_ATTENTION_HEADS=32
        GLOBAL_BATCH_SIZE=256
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
    "60b")
        TENSOR_MODEL_PARALLEL_SIZE=1
        CONTEXT_PARALLEL_SIZE=8
        EXPERT_MODEL_PARALLEL_SIZE=4
        PIPELINE_MODEL_PARALLEL_SIZE=4
        NUM_LAYERS=30
        HIDDEN_SIZE=4096
        FFN_HIDDEN_SIZE=8192
        NUM_ATTENTION_HEADS=32
        GLOBAL_BATCH_SIZE=32
        ;;
    *)
        echo "Invalid version specified"
        exit 1
        ;;
esac


# DATA_DIR="/sharedata/sy/data/matrix-206b/"
DATA_PATH="
/sharedata/zimoliu/scripts/data_process/res_stage_256k_512k/all_sampled_256k_512k_25b/ChineseWebText2_0.75_0.056_0
/sharedata/zimoliu/scripts/data_process/res_stage_256k_512k/all_sampled_256k_512k_25b/DCLM-pro_0.6_tokens_0.0167_0
/sharedata/zimoliu/scripts/data_process/res_stage_256k_512k/all_sampled_256k_512k_25b/long_opencoder_sampled_0.2_0
/sharedata/zimoliu/scripts/data_process/res_stage_256k_512k/all_sampled_256k_512k_25b/long_context/long_freelaw_1.0_0
/sharedata/zimoliu/scripts/data_process/res_stage_256k_512k/all_sampled_256k_512k_25b/long_context/long_pg19_1.0_0
/sharedata/zimoliu/scripts/data_process/res_stage_256k_512k/all_sampled_256k_512k_25b/long_context/long_phil_papers_1.0_0
/sharedata/zimoliu/scripts/data_process/res_stage_256k_512k/all_sampled_256k_512k_25b/long_context/long_pubmed_1.0_0
/sharedata/zimoliu/scripts/data_process/res_stage_256k_512k/all_sampled_256k_512k_25b/long_context/long-fineweb-edu-chinese-V2.1_en_1.0_0
/sharedata/zimoliu/scripts/data_process/res_stage_256k_512k/all_sampled_256k_512k_25b/long_context/long-fineweb-edu-chinese-V2.1_zh_1.0_0
/sharedata/zimoliu/scripts/data_process/res_stage_256k_512k/all_sampled_256k_512k_25b/PreSelect-100B_0.5_sampled_0.0513_0
/sharedata/zimoliu/scripts/data_process/res_stage_256k_512k/all_sampled_256k_512k_25b/Retrieve-Pile_0.5_sampled_0.025_0
/sharedata/zimoliu/scripts/data_process/res_stage_256k_512k/all_sampled_256k_512k_25b/fineweb-edu-chinese-V2.1-4-5_1.0_0.114_0
/sharedata/zimoliu/scripts/data_process/res_stage_256k_512k/all_sampled_256k_512k_25b/long_context/long_DCLM_pro_1.0_0
/sharedata/zimoliu/scripts/data_process/res_stage_256k_512k/all_sampled_256k_512k_25b/long_context/long_arxiv_1.0_0
"
# /sharedata/zimoliu/scripts/data_process/res_stage_sft1_plus/SFT_0715_1.0_0
# /sharedata/zimoliu/data/all_sampled_256k_20b/ChineseWebText2_0.75_0.056_0
# /sharedata/zimoliu/data/all_sampled_256k_20b/DCLM-pro_0.6_tokens_0.0167_0
# /sharedata/zimoliu/data/all_sampled_256k_20b/PreSelect-100B_0.5_sampled_0.0513_0
# /sharedata/zimoliu/data/all_sampled_256k_20b/Retrieve-Pile_0.5_sampled_0.025_0
# /sharedata/zimoliu/data/all_sampled_256k_20b/fineweb-edu-chinese-V2.1-4-5_1.0_0.114_0
# /sharedata/zimoliu/data/all_sampled_256k_20b/long_opencoder_sampled_0.111_0
# /sharedata/zimoliu/data/long_context/long_DCLM_pro_1.0_0
# /sharedata/zimoliu/data/long_context/long_arxiv_1.0_0

# /sharedata/zimoliu/data/long_context/long_freelaw_1.0_0
# /sharedata/zimoliu/data/long_context/long_pg19_1.0_0
# /sharedata/zimoliu/data/long_context/long_phil_papers_1.0_0
# /sharedata/zimoliu/data/long_context/long_pubmed_1.0_0
# /sharedata/zimoliu/data/long_context/long-fineweb-edu-chinese-V2.1_en_1.0_0
# /sharedata/zimoliu/data/long_context/long-fineweb-edu-chinese-V2.1_zh_1.0_0

# /sharedata/data/pretrain/indexed_data/long_context/long-fineweb-edu-chinese-V2.1/128k_512k_text_document
# /sharedata/zimoliu/data/megatron-format-dataset/instruction/WizardLM_evol_instruct_V2_196k_sft/WizardLM_evol_instruct_V2_conversations_document
# /sharedata/zimoliu/data/megatron-format-dataset/instruction/WizardLM_evol_instruct_V2_196k_sft/WizardLM_evol_instruct_V2_conversations_document


# /sharedata/zimoliu/scripts/data_process/res_stage_annealing/ChineseWebText2-0.9_0.25_0
# /sharedata/zimoliu/scripts/data_process/res_stage_annealing/PreSelect-100B_0.5_0
# /sharedata/zimoliu/scripts/data_process/res_stage_annealing/Retrieve-Pile_0.5_0
# /sharedata/zimoliu/scripts/data_process/res_stage_annealing/fineweb-edu-chinese-V2.1-4-5_1.0_0
# /sharedata/zimoliu/scripts/data_process/res_stage_annealing/instruction_and_math_0523_1.0_0
# /sharedata/zimoliu/scripts/data_process/res_stage_annealing/opencoder-fineweb-code-corpus_0.2_0
# /sharedata/zimoliu/scripts/data_process/res_stage_annealing/opencoder_annealing_corpus_1.0_0


# /sharedata/zimoliu/scripts/data_process/validation_dataset_res/FineFineWeb_1.0_0
# /sharedata/zimoliu/scripts/data_process/validation_dataset_res/fineweb-edu-chinese-V2.1_1.0_0


# /sharedata/zimoliu/scripts/data_process/res_stage3/wikimedia-wikipedia-wiki_zh_1.0_0
# /sharedata/zimoliu/data/megatron-format-dataset/math/GSM8K_zh/GSM8K_zh_text_document
# /sharedata/zimoliu/data/megatron-format-dataset/math/MATH-Hard/MATH-Hard_text_document
# /sharedata/zimoliu/data/megatron-format-dataset/math/MetaMathQA-40K/MetaMathQA-40K_text_document
# /sharedata/zimoliu/scripts/data_process/res_stage3/AutoMathText_1.0_0
# /sharedata/zimoliu/scripts/data_process/res_stage3/CNNovel125K_0.2_0
# /sharedata/zimoliu/scripts/data_process/res_stage3/ChineseWebText2_0.75_0
# /sharedata/zimoliu/scripts/data_process/res_stage3/ChineseWebText2_0.75_1
# /sharedata/zimoliu/scripts/data_process/res_stage3/ChineseWebText2_0.75_2
# /sharedata/zimoliu/data/megatron-format-dataset/math/MetaMathQA_GSM8K_zh/MetaMathQA_GSM8K_zh_text_document
# /sharedata/zimoliu/data/megatron-format-dataset/math/orca-math-word-problems-100k-en-zh-mix/orca-math-word-problems-100k-en-zh-mix_text_document
# /sharedata/zimoliu/data/megatron-format-dataset/math/orca-math-word-problems-200k/orca-math-word-problems-200k_text_document
# /sharedata/zimoliu/scripts/data_process/res_stage3/DCLM-pro_0.4_0
# /sharedata/zimoliu/scripts/data_process/res_stage3/DCLM-pro_0.4_1
# /sharedata/zimoliu/data/megatron-format-dataset/instruction/Magpie-Qwen2-Pro-200K-Chinese/Magpie-Qwen2-Pro-200K-Chinese_text_document
# /sharedata/zimoliu/data/megatron-format-dataset/instruction/Magpie-Qwen2.5-Coder-Pro-300K-v0.1/Magpie-Qwen2.5-Coder-Pro-300K-v0.1_text_document
# /sharedata/zimoliu/data/megatron-format-dataset/instruction/Magpie-Qwen2.5-Math-Pro-300K-v0.1/Magpie-Qwen2.5-Math-Pro-300K-v0.1_text_document
# /sharedata/zimoliu/data/megatron-format-dataset/instruction/Magpie-Qwen2.5-Pro-300K-Filtered/Magpie-Qwen2.5-Pro-300K-Filtered_text_document
# /sharedata/zimoliu/scripts/data_process/res_stage3/FineFineWeb_0.05_0
# /sharedata/zimoliu/scripts/data_process/res_stage3/FineFineWeb_0.05_1
# /sharedata/zimoliu/scripts/data_process/res_stage3/Retrieve-Pile_0.5_0
# /sharedata/zimoliu/scripts/data_process/res_stage3/TxT360_0.5_0
# /sharedata/zimoliu/scripts/data_process/res_stage3/finemath_1.0_0
# /sharedata/zimoliu/scripts/data_process/res_stage3/fineweb-edu-chinese-V2.1_1.0_0
# /sharedata/zimoliu/scripts/data_process/res_stage3/open-web-math-pro_1.0_0
# /sharedata/zimoliu/scripts/data_process/res_stage3/open-web-math_1.0_0
# /sharedata/zimoliu/scripts/data_process/res_stage3/opencoder-fineweb-math-corpus_1.0_0
# /sharedata/zimoliu/scripts/data_process/res_stage3/opencoder_0.7_0
# /sharedata/zimoliu/scripts/data_process/res_stage3/opencoder_0.7_1
# /sharedata/zimoliu/scripts/data_process/res_stage3/opencoder_0.7_2
# /sharedata/zimoliu/scripts/data_process/res_stage3/opencoder_0.7_3
# VOCAB_FILE="/cpfs01/shared/public/sy/model/gpt2/vocab.json"
# MERGE_FILE="/cpfs01/shared/public/sy/model/gpt2/merges.txt"
# TOKENIZER_PATH="/sharedata/sy/model/map_neo_7b"
TOKENIZER_PATH="/workspace/zimoliu/models/Qwen2.5-1.5B-Instruct-tokenizer"

export CUDA_DEVICE_MAX_CONNECTIONS=1
# export NCCL_IB_TIMEOUT=19
# export NCCL_IB_QPS_PER_CONNECTION=8
export NCCL_SOCKET_NTHREADS=8
# export NCCL_IB_SL=1
export NCCL_IB_DISABLE=0
export NCCL_TIMEOUT=6000

# export DS_BUILD_FUSED_ADAM=1
# export NCCL_PROTO=simple
export NCCL_DEBUG=INFO
# export HCCL_OVER_OFI=1
# 使用efa
export FI_PROVIDER=efa
# export NCCL_IGNORE_DISABLED_P2P=1
## 如果拉起的集群为A100/H100（P4d/P5机型）节点，可以设置如下的NCCL参数启用RDMA，以获得多机多卡训练时节点GPU更大的网络吞吐量
export FI_EFA_USE_DEVICE_RDMA=1
# export CUDA_LAUNCH_BLOCKING=1
# export TORCH_USE_CUDA_DSA=1
# export NCCL_LAUNCH_MODE=PARALLEL
# export CUDNN_LOGERR_DBG=1
# export CUDNN_LOGDEST_DBG=stderr
# export NCCL_DEBUG=INFO
# export NCCL_SOCKET_IFNAME=eth0
# export NCCL_IB_HCA=mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_3:1,mlx5_6:1,mlx5_7:1
# # ,mlx5_8:1
# # export NCCL_DEBUG_SUBSYS=INIT,ENV,GRAPH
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


PROJECT_DIR="aws_mamba_moe"
EXP_NAME="jamba_60b_aws_or_pp4_ep4_efa_256k_v2_16node"
GROUP_NAME="jamba_aws_or_test"
LOG_DIR="./logs/${EXP_NAME}_${NODE_RANK}"
mkdir -p ${LOG_DIR}

# CHECKPOINT_DIR="./checkpoints/${EXP_NAME}"
CHECKPOINT_SAVE_DIR="/sharedata/zimoliu/ckpts/${EXP_NAME}"
# CHECKPOINT_LOAD_DIR="/sharedata/zimoliu/code/previous_ckpt/jamba_60B_fp8_e4m3_tev21_official_mbs4_gpu256_continue_from_te_ckpt9000_v2"
# CHECKPOINT_LOAD_DIR="/sharedata/zimoliu/code/previous_ckpt/jamba_60B_long_context_test_32k_cp2_pp4_ep4_v2"
# CHECKPOINT_LOAD_DIR="/sharedata/zimoliu/code/previous_ckpt/jamba_60B_te_2node_pp4_ep4_official_ckpt0"
# CHECKPOINT_LOAD_DIR="/sharedata/zimoliu/code/previous_ckpt/jamba_60B_te_2node_pp4_ep4_official_ckpt0"
CHECKPOINT_LOAD_DIR="/sharedata/zimoliu/ckpts/jamba_60b_aws_or_pp4_ep4_efa_256k_v2_16node"

# "./checkpoints/${EXP_NAME}"
DATACACHE_DIR="./data-cache/${EXP_NAME}"
TENSORBOARD_DIR="./tensorboard/${EXP_NAME}"
WANDB_DIR="./wandb/${EXP_NAME}"

mkdir -p ${CHECKPOINT_SAVE_DIR}
mkdir -p ${DATACACHE_DIR}
mkdir -p ${TENSORBOARD_DIR}
mkdir -p ${WANDB_DIR}
# export TRITON_CACHE_DIR="./triton-cache/"
# export TRITON_CACHE_MANAGER="megatron.core.ssm.triton_cache_manager:ParallelFileCacheManager"


SEQ_LEN=262144
# SEQ_LEN=65536
# SEQ_LEN=131072
# TRAIN_SAMPLES=9600000  # 20b tokens
TRAIN_SAMPLES=96000
LR_WARMUP_SAMPLES=1600
LR_DECAY_SAMPLES=94400  # TRAIN_SAMPLES - LR_WARMUP_SAMPLES
# LR_DECAY_SAMPLES=409497600
# LR_WARMUP_SAMPLES=102400
# # LR_DECAY_SAMPLES=409574400 # TRAIN_SAMPLES - LR_WARMUP_SAMPLES
# LR_DECAY_SAMPLES=409497600 # TRAIN_SAMPLES - LR_WARMUP_SAMPLES




GPT_MODEL_ARGS=(
    --hidden-size $HIDDEN_SIZE
    --ffn-hidden-size $FFN_HIDDEN_SIZE
    --swiglu
    --num-layers $NUM_LAYERS
    # --old-num-layers 30
    # --old-encoder-num-layers 30
    # --jamba-use-upcycling
    # --old-decoder-last-pipeline-num-layers 2
    # --old-pp-num 8
    # --old-ep-num 4
    # --local2te
    --num-attention-heads $NUM_ATTENTION_HEADS
    # --group-query-attention
    # --num-query-groups 8
    --normalization RMSNorm
    --position-embedding-type none
    # --no-position-embedding
    --seq-length $SEQ_LEN
    --max-position-embeddings $SEQ_LEN
    --original-max-position-embeddings $SEQ_LEN
    # --rotary-base 10000
    --attention-backend fused # Can use (flash/fused/unfused/local)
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
    --rotary-base 50000000

    # knowledge block
    --use-knowledge-block
    --knowledge-block-freq 4
    # # --knowledge-block-start-layer-idx 5
    --knowledge-block-fields-num 64
    --knowledge-block-heads-num 32
    --knowledge-block-heads-dim 128
    
    --seed 3147
    # --no-rope-fusion

    --use-mcore-models
    --no-create-attention-mask-in-dataloader

    --decoder-last-pipeline-num-layers 6
    
)

MOE_ARGS=(
    --num-experts 16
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
    --moe-router-dtype fp32

    # --moe-layer-recompute

    # --moe-shared-expert-intermediate-size 8192
    # --moe-shared-expert-overlap

    # --moe-router-gating-score-type softmax
    # --moe-output-connection-type stack
    # --moe-expert-capacity-factor 1.0
    # --moe-z-loss-coeff 1e-3
    # --moe-token-drop-policy position
    # --moe-pad-expert-input-to-capacity
    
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
    --micro-batch-size 1
    --global-batch-size $GLOBAL_BATCH_SIZE 
    # --global-batch-size 32
    # --global-batch-size 256
    # --rampup-batch-size 16 16 5859375 
    # --train-iters 100 
    --train-samples $TRAIN_SAMPLES
    --lr-warmup-samples $LR_WARMUP_SAMPLES
    --lr-decay-samples $LR_DECAY_SAMPLES
    --weight-decay 0.1 
    # --optimizer muon
    --adam-beta1 0.9 
    --adam-beta2 0.95 
    --init-method-std 0.006 
    --clip-grad 1.0 
    --bf16
    # --fp8-format e4m3
    # --fp8-format hybrid
    # --lr 1.72e-4
    # --lr-decay-style linear 
    # --min-lr 0.72e-4
    --lr 3e-5
    --lr-decay-style cosine
    --min-lr 1e-5
    --distributed-backend nccl
    # --recompute-activations

    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1

    # --distribute-saved-activations
   
    # --lr-warmup-fraction .001 
    # --lr-decay-iters 430000 

    # --defer-embedding-wgrad-compute
    # --wgrad-deferral-limit 8
    # --transformer-impl local
    # --no-persist-layer-norm

    # --account-for-embedding-in-pipeline-split
    # --account-for-loss-in-pipeline-split
    # --skip-train
    # --no-load-optim
    # --no-load-rng
    # --override-opt_param-scheduler
)

MODEL_PARALLEL_ARGS=(
	# --tensor-model-parallel-size 1
	# --pipeline-model-parallel-size 1
    # # --num-layers-per-virtual-pipeline-stage 2
    # --expert-model-parallel-size 8
    
    # --sequence-parallel
    --tensor-model-parallel-size $TENSOR_MODEL_PARALLEL_SIZE
    --expert-model-parallel-size $EXPERT_MODEL_PARALLEL_SIZE
    # --sequence-parallel
    --pipeline-model-parallel-size $PIPELINE_MODEL_PARALLEL_SIZE
    --context-parallel-size $CONTEXT_PARALLEL_SIZE
    # --overlap-param-gather
    # --overlap-grad-reduce
    # --use-ring-exchange-p2p
    # --pipeline-model-parallel-size 1 

)

DATA_ARGS=(
    --data-path $DATA_PATH 
    --data-cache-path $DATACACHE_DIR
    # --vocab-file $VOCAB_FILE 
    # --merge-file $MERGE_FILE 
    --split 99,1,0
    # --split 0,1,0
    --dataloader-type cyclic
    # --is-sft-dataset
    --s3
)

EVAL_AND_LOGGING_ARGS=(
    --log-interval 10
    --save-interval 250
    --eval-interval 1000
    --save $CHECKPOINT_SAVE_DIR 
    --load $CHECKPOINT_LOAD_DIR 
    --eval-iters 32
    # --eval-and-save-only
    ### tensorboard & wandb
    --tensorboard-dir $TENSORBOARD_DIR 
    --log-timers-to-tensorboard
    # --timing-log-level 2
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
    
