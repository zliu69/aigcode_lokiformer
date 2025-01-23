# 介绍

- sft dataset，用于sft训练

# 使用方法

## 1
- 将"sft_process_data.py"放到”Megatron-LM/tools/“下面，在encode的类方法中，实现token和label的转换
    - input：可以是一个json文件或者多个，存储messages数据
    - output：输出文件夹
    - tokenizer：huggingface-tokenizer的路径

```bash
python tools/sft_process_data.py \
    --input /mnt/workspace/mdy/data/train_data/low_math/\* \
    --output /mnt/workspace/mdy/data/train_data/test \
    --tokenizer /mnt/workspace/mdy/models/Qwen2.5-0.5B-Instruct \
    --workers 32
```

## 2
- 将"sft_gpt_datasets.py"和"sft_indexed_datasets.py"放到”Megatron-LM/megatron/core/datasets/“下面

## 3
- 修改启动脚本，将"pretrain_gpt.py"中的dataset进行替换
![alt text](image-1.png)
- 修改模型注册时的模块信息，将“attention_mask_type”从“causal”变为“padding causal”
![alt text](image-2.png)

# 数据检验
- 查看数据转换是否有问题，将"read_sft_ds.py"放到”Megatron-LM“下面，
```bash
python read_sft_ds.py \
    --tokenizer /mnt/workspace/mdy/models/Qwen2.5-0.5B-Instruct \
    --data-prefix /mnt/workspace/mdy/data/train_data/test/part_0000 \
    --skip-special-tokens
```

