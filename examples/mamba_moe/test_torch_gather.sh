#!/bin/bash
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_IB_TIMEOUT=19
export NCCL_IB_QPS_PER_CONNECTION=8
export NCCL_SOCKET_NTHREADS=8
# export NCCL_IB_SL=1
export NCCL_IB_DISABLE=1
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

# torchrun --nproc_per_node=<NUM_GPUS_PER_NODE> --nnodes=<NUM_NODES> --node_rank=<NODE_RANK> --master_addr=<MASTER_NODE_ADDR> --master_port=<MASTER_NODE_PORT> ../../test_gather.py
LOG_DIR="./logs/${EXP_NAME}_${NODE_RANK}"
mkdir -p ${LOG_DIR}

DISTRIBUTED_ARGS=(
    --nproc_per_node $GPUS_PER_NODE 
    --nnodes $NUM_NODES 
    --node_rank $NODE_RANK
    --master_addr $MASTER_ADDR 
    --master_port $MASTER_PORT
)

LOG_FILE="${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log" 

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun ${DISTRIBUTED_ARGS[@]} ../../test_torch_gather.py 2>&1 | tee ${LOG_FILE}