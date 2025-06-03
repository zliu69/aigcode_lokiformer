#!/bin/bash

sysctl -w fs.file-max=102400
ulimit -n 65536
sysctl -w vm.max_map_count=262144

LOG_DIR="./logs/${EXP_NAME}_${NODE_RANK}"
mkdir -p ${LOG_DIR}

export CUDA_DEVICE_MAX_CONNECTIONS=1
# export NCCL_IB_TIMEOUT=19
# export NCCL_IB_QPS_PER_CONNECTION=8
# export NCCL_SOCKET_NTHREADS=8
# export NCCL_IB_SL=1

# 从环境变量中读取值
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
MASTER_ADDR=${MASTER_ADDR:-"localhost"}
# MASTER_IP=${MASTER_IP:-"localhost"}
MASTER_PORT=${MASTER_PORT:-6080}
NUM_NODES=${NUM_NODES:-1}
NODE_RANK=${NODE_RANK:-0}
WORLD_SIZE=$(($GPUS_PER_NODE*$NUM_NODES))

# 打印环境变量的值
echo "GPUS_PER_NODE: $GPUS_PER_NODE"
echo "MASTER_ADDR: $MASTER_ADDR"
echo "MASTER_PORT: $MASTER_PORT"
echo "NUM_NODES: $NUM_NODES"
echo "NODE_RANK: $NODE_RANK"
echo "WORLD_SIZE: $WORLD_SIZE"

export MASTER_ADDR=$MASTER_ADDR
export MASTER_PORT=6080
export NODE_RANK=$NODE_RANK
export NNODES=$NUM_NODES
export WORLD_SIZE=$WORLD_SIZE

DISTRIBUTED_ARGS=(
    --nproc_per_node $GPUS_PER_NODE 
    --nnodes $NUM_NODES 
    --node_rank $NODE_RANK
    --master_addr $MASTER_ADDR 
    --master_port $MASTER_PORT
)


LOG_FILE="${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log"  

torchrun ${DISTRIBUTED_ARGS[@]} ../../generate_from_hf_model_for_aigcoder.py 2>&1 | tee ${LOG_FILE}
    
