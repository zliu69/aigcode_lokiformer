#!/usr/bin/env bash
# sample_merge_ratio_varied_seed_fixed.sh
# 用法:
#   ./sample_merge_ratio_varied_seed_fixed.sh <输出文件> <随机种子> <文件1> <比例1> [<文件2> <比例2> ...]
# 例:
#   ./sample_merge_ratio_varied_seed_fixed.sh merged.jsonl 42 \
#     data/file1.jsonl 0.1 data/file2.jsonl 0.05

set -u

if [ "$#" -lt 4 ]; then
  echo "用法: $0 <输出文件> <随机种子> <文件1> <比例1> [<文件2> <比例2> ...]"
  exit 1
fi

OUT=$1
SEED=$2
shift 2

# 清空输出文件
: > "$OUT"

# 检查 shuf/gshuf 能力
SHUF_CMD="shuf"
SHUF_HAS_RANDOM_SOURCE=false
SHUF_HAS_SEED=false
if command -v shuf >/dev/null 2>&1; then
  if shuf --help 2>&1 | grep -q 'random-source'; then
    SHUF_HAS_RANDOM_SOURCE=true
  fi
  if shuf --help 2>&1 | grep -q -- '--seed'; then
    SHUF_HAS_SEED=true
  fi
fi
if command -v gshuf >/dev/null 2>&1; then
  SHUF_CMD="gshuf"
  SHUF_HAS_SEED=true
fi

total_written=0

while [ "$#" -gt 1 ]; do
  FILE=data/$1
  RATIO=$2
  shift 2

  if [ ! -f "$FILE" ]; then
    echo "⚠️ 文件不存在: $FILE" >&2
    continue
  fi

  total_lines_in_file=$(wc -l < "$FILE")
  # 计算 n（向下取整），至少 1 行（如果文件非空）
  n=$(awk -v t="$total_lines_in_file" -v r="$RATIO" 'BEGIN{n=int(t*r); if(n<1 && t>0) n=1; print n}')
  if [ "$n" -ge "$total_lines_in_file" ]; then
    # 直接复制整个文件（避免 shuf 问题）
    cat "$FILE" > /tmp/sample_$$
    sample_count="$total_lines_in_file"
  else
    echo "采样 $FILE 的 $n/$total_lines_in_file 条 (比例=$RATIO, 种子=$SEED)..."
    # 临时采样文件
    TMP_SAMPLE=$(mktemp)
    sample_success=false

    if $SHUF_HAS_RANDOM_SOURCE; then
      # GNU shuf 支持 --random-source，生成字节流作为随机源（足够大）
      SEED_FILE=$(mktemp)
      # 生成 1MB 的伪随机字节（确定性），满足 shuf --random-source 需求
      python3 - <<PY > "$SEED_FILE"
import random,sys
random.seed($SEED)
# 写 1_000_000 字节
sys.stdout.buffer.write(bytes([random.randrange(256) for _ in range(1000000)]))
PY
      if shuf --random-source="$SEED_FILE" -n "$n" "$FILE" > "$TMP_SAMPLE" 2>/tmp/shuf_err.$$; then
        sample_success=true
      else
        echo "⚠️ shuf --random-source 失败: see /tmp/shuf_err.$$" >&2
      fi
      rm -f "$SEED_FILE" /tmp/shuf_err.$$
    elif $SHUF_HAS_SEED; then
      # 支持 --seed（gshuf 或 shuf --seed）
      if "$SHUF_CMD" --seed="$SEED" -n "$n" "$FILE" > "$TMP_SAMPLE" 2>/tmp/shuf_err.$$; then
        sample_success=true
      else
        echo "⚠️ $SHUF_CMD --seed 失败: see /tmp/shuf_err.$$" >&2
      fi
      rm -f /tmp/shuf_err.$$
    else
      # 回退：使用 awk 实现确定性的 reservoir sampling (srand(seed))
      # 该实现是确定性的（在同一 awk 实现下）
      awk -v N="$n" -v SEED="$SEED" 'BEGIN{srand(SEED)}
      {
        if (NR<=N) {a[NR]=$0}
        else {
          j = int(rand()*NR) + 1
          if (j <= N) a[j] = $0
        }
      }
      END {
        for(i=1;i<=N;i++){
          if(i in a) print a[i]
        }
      }' "$FILE" > "$TMP_SAMPLE"
      # 检查是否采样到 N 条（如果文件行数 < N，awk 可能少于 N）
      got=$(wc -l < "$TMP_SAMPLE")
      if [ "$got" -ge 1 ]; then
        sample_success=true
      else
        sample_success=false
      fi
    fi

    if $sample_success; then
      sample_count=$(wc -l < "$TMP_SAMPLE")
      mv "$TMP_SAMPLE" /tmp/sample_$$
    else
      echo "⚠️ 采样 $FILE 失败，跳过该文件。" >&2
      rm -f "$TMP_SAMPLE" 2>/dev/null || true
      continue
    fi
  fi

  # 将临时采样追加到输出文件
  cat /tmp/sample_$$ >> "$OUT"
  rm -f /tmp/sample_$$

  total_written=$((total_written + sample_count))
  echo "已写入 $sample_count 行，累计写入 $total_written 行。"
done

echo "✅ 合并完成: $OUT"
echo "总行数 (统计): $total_written"
# 也显示实际文件统计以作对比
echo "总行数 (wc -l): $(wc -l < "$OUT")"