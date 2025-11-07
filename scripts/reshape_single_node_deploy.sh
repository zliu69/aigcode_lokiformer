#!/bin/bash
set -euo pipefail

# ============================================================================
# 一键单机部署：将权重 reshape 为 EP=1、PP=8，并可选转换为 HF 结构
# 参考 scripts/convert_megatronckpt_to_hf.sh 的变量与流程
#
# 使用示例：
#   TAG=myexp OLD_PP_NUM=8 OLD_EP_NUM=4 ./scripts/reshape_single_node_deploy.sh
#   或直接覆盖 CKPTDIR：CKPTDIR=my_ckpt ./scripts/reshape_single_node_deploy.sh
# ============================================================================

CKPT_NAME=${CKPT_NAME:-zm60b_sft_pp8_ep2_math_sft-test-50k-diffv2-4k}
# 并行/旧拓扑（源权重形状）
export OLD_PP_NUM=${OLD_PP_NUM:-8}
export OLD_EP_NUM=${OLD_EP_NUM:-2}

# 目标（单机部署固定）
export EXPERT_MODEL_PARALLEL_SIZE=${EXPERT_MODEL_PARALLEL_SIZE:-1}
export PIPELINE_MODEL_PARALLEL_SIZE=${PIPELINE_MODEL_PARALLEL_SIZE:-8}

# 分布式（单机可直接使用默认值）
export GPUS_PER_NODE=${GPUS_PER_NODE:-8}
export NUM_NODES=${NUM_NODES:-1}
export NODE_RANK=${NODE_RANK:-0}
export MASTER_ADDR=${MASTER_ADDR:-"localhost"}
export MASTER_PORT=${MASTER_PORT:-6000}

# 其它
export TAG=${TAG:-"test"}
export N_Nodes=${N_Nodes:-1}  # 单机=1 时执行后续 HF 转换

# 路径与命名
CKPT_BASE_DIR=${CKPT_BASE_DIR:-"/sharedata/liyuchen/ckpts"}
CKPT_NAME=${CKPT_NAME:-zm60b_sft_pp${OLD_PP_NUM}_ep${OLD_EP_NUM}_math_sft-test-"${TAG}"} # /sharedata/liyuchen/ckpts/zm60b_sft_pp8_ep2_math_sft-test-50k
CKPTDIR=${CKPTDIR:-"${CKPT_NAME}"}
HF_TEMPLATE_DIR=${HF_TEMPLATE_DIR:-"/sharedata/zimoliu/ckpts/jamba_60b_aws_oh_pp8_ep4_efa_512k_sft_v1_16node_ckpt75000/hf"} 

echo "=== One-click Single-node Reshape ==="
echo "OLD_PP_NUM=${OLD_PP_NUM} OLD_EP_NUM=${OLD_EP_NUM}"
echo "TARGET: PP=${PIPELINE_MODEL_PARALLEL_SIZE} EP=${EXPERT_MODEL_PARALLEL_SIZE}"
echo "TAG=${TAG} N_Nodes=${N_Nodes}"
echo "CKPT_BASE_DIR=${CKPT_BASE_DIR} CKPTDIR=${CKPTDIR}"

# 第一步：进行 reshape（保存到 ${CKPT_BASE_DIR}/${CKPTDIR}/singleNodeReshaped）
export RESHAPE_MODE=single_node_deploy
export CHECKPOINT_LOAD_DIR=${CHECKPOINT_LOAD_DIR:-"${CKPT_BASE_DIR}/${CKPTDIR}"}
export CHECKPOINT_SAVE_DIR=${CHECKPOINT_SAVE_DIR:-"${CKPT_BASE_DIR}/${CKPTDIR}/singleNodeReshaped/"}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 若目标输出目录已存在且非空，则跳过第一步 reshape
if [ -d "${CHECKPOINT_SAVE_DIR}" ] && [ -n "$(ls -A "${CHECKPOINT_SAVE_DIR}" 2>/dev/null)" ]; then
  echo "Output dir exists and non-empty, skip reshape: ${CHECKPOINT_SAVE_DIR}"
else
  "${SCRIPT_DIR}/reshape_checkpoint.sh"
fi

# 第二步：单机时，合并并转换为 HF 结构
if [ "${N_Nodes}" -eq 1 ]; then
  echo "=== Merge and convert to HF ==="
  MERGE_SRC_DIR=$CHECKPOINT_SAVE_DIR
  HF_OUT_DIR="${CKPT_BASE_DIR}/${CKPTDIR}/hf"
  mkdir -p "${HF_OUT_DIR}"

  python tools/checkpoint/merge_and_convert.py \
    --checkpoint_dir "${MERGE_SRC_DIR}" \
    --output "${HF_OUT_DIR}" \
    --pp-size ${PIPELINE_MODEL_PARALLEL_SIZE} \
    --layers-per-stage 4

  # 复制非权重依赖文件（若模板存在）
  if [ -d "${HF_TEMPLATE_DIR}" ]; then
    echo "Copying non-weight files from template: ${HF_TEMPLATE_DIR}"
    find "${HF_TEMPLATE_DIR}" \
      -type f ! -name "*.safetensors" ! -name "model.safetensors.index.json" \
      -exec cp {} "${HF_OUT_DIR}" \;
  else
    echo "HF_TEMPLATE_DIR not found, skip copying auxiliary files: ${HF_TEMPLATE_DIR}"
  fi
else
  echo "N_Nodes=${N_Nodes} (>1). Skip HF merge/convert."
fi

echo "=== Done. Reshaped at: ${CKPT_BASE_DIR}/${CKPTDIR}/singleNodeReshaped ==="
echo "HF output (if single-node): ${CKPT_BASE_DIR}/${CKPTDIR}/hf"
