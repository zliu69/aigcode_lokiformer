#!/bin/bash

# ============================================================================
# 多节点 reshape 快捷脚本
# 用于将权重从一种并行策略转换为另一种并行策略（用于继续训练）
#
# 使用方法：
#   ./reshape_multinode.sh
#   或通过环境变量覆盖默认配置：
#   EXPERT_MODEL_PARALLEL_SIZE=2 PIPELINE_MODEL_PARALLEL_SIZE=8 ./reshape_multinode.sh
# ============================================================================

# 设置 reshape 模式
export RESHAPE_MODE=multinode

# 调用统一的 reshape 脚本
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"$SCRIPT_DIR/reshape_checkpoint.sh" "$@"

