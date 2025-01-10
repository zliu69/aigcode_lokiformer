#!/bin/bash
set -f

INPUT=/mnt/workspace/mdy/models/Qwen2.5-0.5B-Instruct
OUTPUT=/mnt/workspace/mdy/models/Qwen2.5-0.5B-Instruct-mcore
MODEL_IMPL=transformer_engine
TP=1
PP=1

python tools/checkpoint/convert.py \
    --model-type GPT \
    --loader llama_mistral \
    --saver mcore \
    --load-dir $INPUT \
    --save-dir $OUTPUT \
    --model-size qwen2.5-7B \
    --checkpoint-type hf \
    --tokenizer-model $INPUT \
    --saver-transformer-impl $MODEL_IMPL \
    --target-tensor-parallel-size $TP \
    --target-pipeline-parallel-size $PP \
    --bf16
