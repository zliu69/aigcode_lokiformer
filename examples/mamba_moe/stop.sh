#!/bin/bash

echo "正在杀掉所有与训练相关的python进程..."

# 定义要杀掉的进程关键词列表
keywords=("pretrain" "mamba" "megatron" "train" "torchrun" "python3.10" "wandb")

# 记录被杀掉的进程数量
killed_count=0

for keyword in "${keywords[@]}"; do
    echo "检查包含 '$keyword' 关键词的进程..."
    
    # 获取包含关键词的进程PID
    pids=$(ps aux | grep python | grep "$keyword" | grep -v grep | awk '{print $2}')
    
    if [ -n "$pids" ]; then
        echo "找到以下进程: $pids"
        echo "$pids" | xargs -r kill -9
        count=$(echo "$pids" | wc -w)
        killed_count=$((killed_count + count))
        echo "已杀掉 $count 个包含 '$keyword' 的进程"
    else
        echo "未找到包含 '$keyword' 的进程"
    fi
done

# 额外检查torchrun进程
echo "检查torchrun进程..."
torchrun_pids=$(ps aux | grep torchrun | grep -v grep | awk '{print $2}')
if [ -n "$torchrun_pids" ]; then
    echo "找到torchrun进程: $torchrun_pids"
    echo "$torchrun_pids" | xargs -r kill -9
    torchrun_count=$(echo "$torchrun_pids" | wc -w)
    killed_count=$((killed_count + torchrun_count))
    echo "已杀掉 $torchrun_count 个torchrun进程"
fi

echo "总共杀掉了 $killed_count 个进程"
echo "已完成进程清理。"

# 最后检查是否还有残留进程
echo "检查是否还有残留的训练进程..."
remaining=$(ps aux | grep -E "(python|torchrun)" | grep -E "(pretrain|mamba|megatron|train)" | grep -v grep)
if [ -n "$remaining" ]; then
    echo "警告：仍有残留进程："
    echo "$remaining"
else
    echo "所有训练进程已清理完毕。"
fi
