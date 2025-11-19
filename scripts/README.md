# scripts 目录说明

本目录脚本分为三类：改权重 shape、处理数据、训练任务。环境由 Docker 镜像统一管理，无需本地安装依赖；开机后可直接运行脚本。

## 改权重 shape（部署/继续训练）
- `reshape_checkpoint.sh`：统一的 reshape 主脚本（核心实现，支持多/单机两种模式）。
- `reshape_multinode.sh`：多节点快捷入口，设置必要的并行参数后调用主脚本。
- `reshape_single_node_deploy.sh`：单机一键入口，输出 EP=1、PP=8 的可部署权重，并在单机环境自动生成 HF 结构。

详尽用法如下（原 README_RESHAPE.md 已合并至此）：

### 使用方式

#### 方式一：使用快捷脚本（推荐）

多节点场景：

```bash
# 将权重从一种并行策略转换为另一种并行策略（用于继续训练）
./reshape_multinode.sh

# 通过环境变量自定义目标并行配置
EXPERT_MODEL_PARALLEL_SIZE=2 PIPELINE_MODEL_PARALLEL_SIZE=8 ./reshape_multinode.sh
```

单机部署场景（一键）：

```bash
# 将权重 reshape 为 EP=1、PP=8，并在单机环境下自动合并并生成 HF 结构
./reshape_single_node_deploy.sh

# 通过环境变量指定/覆盖参数
TAG=myexp OLD_PP_NUM=8 OLD_EP_NUM=4 ./reshape_single_node_deploy.sh
CKPTDIR=jamba_60b_aws_oh_pp8_ep2_efa_512k_sft_v1_8x2nodes ./reshape_single_node_deploy.sh
```

#### 方式二：直接使用主脚本

```bash
# 多节点场景
RESHAPE_MODE=multinode ./reshape_checkpoint.sh

# 单机部署场景
RESHAPE_MODE=single_node_deploy ./reshape_checkpoint.sh
```

### 可配置环境变量

通用配置：
- `RESHAPE_MODE`：reshape 模式，`multinode` 或 `single_node_deploy`
- `OLD_PP_NUM`：原始检查点的 Pipeline Parallel 数量（默认：8）
- `OLD_EP_NUM`：原始检查点的 Expert Parallel 数量（默认：4）
- `CHECKPOINT_LOAD_DIR`：检查点加载路径
- `CHECKPOINT_SAVE_DIR`：检查点保存路径
- `CKPTDIR`：检查点目录名称（用于单机部署场景）

多节点配置：
- `EXPERT_MODEL_PARALLEL_SIZE`：目标 EP 数量（默认：2）
- `PIPELINE_MODEL_PARALLEL_SIZE`：目标 PP 数量（默认：8）
- `NUM_NODES`：节点数量
- `NODE_RANK`：当前节点 rank
- `GPUS_PER_NODE`：每个节点的 GPU 数量
- `MASTER_ADDR`：主节点地址
- `MASTER_PORT`：主节点端口

单机部署配置：
- 固定为 `EXPERT_MODEL_PARALLEL_SIZE=1`，`PIPELINE_MODEL_PARALLEL_SIZE=8`
- 额外变量：`CKPT_BASE_DIR`（默认 `/sharedata/liyuchen/ckpts`），`HF_TEMPLATE_DIR`（用于复制 tokenizer 等非权重文件）

### 迁移说明

从旧脚本迁移：

原 `reshape_parallel_multinode.sh` 用户：

```bash
# 旧方式
./reshape_parallel_multinode.sh

# 新方式（等价）
./reshape_multinode.sh
# 或
RESHAPE_MODE=multinode EXPERT_MODEL_PARALLEL_SIZE=2 PIPELINE_MODEL_PARALLEL_SIZE=8 ./reshape_checkpoint.sh
```

原 `loadckpts_and_reconfig_parallel.sh` 用户（已弃用）：

```bash
# 旧方式
./loadckpts_and_reconfig_parallel.sh

# 新方式（等价）
./reshape_single_node_deploy.sh  # 一键 reshape + HF 转换
# 或
RESHAPE_MODE=single_node_deploy CKPTDIR=your_checkpoint_dir ./reshape_checkpoint.sh
```

### 注意事项
- 确保 `CHECKPOINT_LOAD_DIR` 和 `CHECKPOINT_SAVE_DIR` 路径正确。
- 多节点场景需要正确配置网络环境（`MASTER_ADDR` 等）。
- 单机部署场景会自动将保存路径设置为 `$CKPT_BASE_DIR/$CKPTDIR/singleNodeReshaped`，并在单机时写入 HF 结构到 `$CKPT_BASE_DIR/$CKPTDIR/hf`。

## 处理数据（准备/调试）
- `process_math_sft_data.sh`：数学 SFT 数据处理入口。

新增工具（位于 `tools/`）：
- `merge_jsonl.py`：将多个/目录下所有 `.jsonl`（支持 `.jsonl.gz`）合并为单一文件，流式处理，不占用过多内存。
- `normalize_mixed_jsonl.py`：将混合格式 JSONL 归一化为统一的 `conversations` 结构，兼容 ShareGPT、OpenAI `messages`、以及常见的单轮/多轮字段。

使用示例：
- 合并目录下的所有 JSONL：
  ```bash
  python tools/merge_jsonl.py \
    --root /sharedata/zimoliu/data/sft_data_sample/v1_2025_1105 \
    --output /sharedata/zimoliu/data/sft_data_sample/v1_2025_1105/merged_all.jsonl
  ```

- 合并多个路径上的 JSONL 文件：
  ```bash
  python tools/merge_jsonl.py \
    --inputs /path/a.jsonl /path/b.jsonl /path/c.jsonl \
    --output /sharedata/zimoliu/data/sft_data_sample/v1_2025_1105/merged_selected.jsonl
  ```

- 对混合格式的 JSONL 进行归一化：
  ```bash
  python tools/normalize_mixed_jsonl.py \
    --input /sharedata/liyuchen/data/zm60b_math_sft/zm1105+qmathmixv2+mathbench8xoss.jsonl \
    --output /sharedata/liyuchen/data/zm60b_math_sft/zm1105+qmathmixv2+mathbench8xoss-normalized.jsonl \
    --default-system "You are a helpful assistant." \
    --report-samples 8 \
    --report-json data-cache/skip_report.json
  ```

归一化支持的主要格式说明：
- ShareGPT：`{"conversations": [{"from": "human"|"gpt", "value": "..."}, ...]}`
- OpenAI Chat：`{"messages": [{"role": "user"|"assistant"|"system", "content": "..."}, ...]}`
- 单轮样式（顶层字段配对，均可识别）：
  - `prompt+response`、`question+answer/solution`、`instruction+output/response`、`input+target/answer`、`prompt+answer`、`query+response`
- 多轮会话（会话数组）：
  - `session: [{query|prompt, response|answer}, ...]`

将归一化后的文件用于原流程：
- `tools/preprocess_math_data_conversations_sft.py` 读取归一化后的文件：
  ```bash
  python tools/preprocess_math_data_conversations_sft.py \
    --input /path/normalized.jsonl \
    --json-keys conversations \
    --output-prefix /sharedata/liyuchen/data/MegatronDataset/... \
    --workers 32 --tokenizer-type HuggingFaceTokenizer \
    --tokenizer-model /workspace/zimoliu/models/Qwen2.5-1.5B-Instruct-tokenizer
  ```

示例（根据数据路径与需求自定义环境变量后运行脚本）。

## 训练任务（启动/评测）
- `run_sft_zm60b.sh`：SFT 训练示例入口（包装常用参数与并行设置）。
- 也可直接调用仓库根目录的 Python 脚本（如 `pretrain_gpt.py` 等），按需传入参数。

## 约定与环境
- 运行环境由 Docker 统一提供；请避免在脚本中增加临时依赖安装步骤。
- 常用数据/检查点/日志等路径遵循项目约定；若需覆盖请通过环境变量传入（如 `CKPT_BASE_DIR`、`DATA_CACHE_DIR`、`LOG_DIR` 等）。

## 废弃脚本
- 位于 `scripts/deprecated/`，保留历史对照（如旧的多节点/单机 reshape 脚本）。优先使用上述统一入口。
