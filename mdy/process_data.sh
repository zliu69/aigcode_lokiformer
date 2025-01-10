INPUT=/mnt/workspace/mdy/data/train_data/intruct_v1.json
OUTPUT=/mnt/workspace/mdy/data/train_data/megatron_data
TOKENIZER=/mnt/workspace/mdy/models/Qwen2.5-0.5B-Instruct
WORKERS=8

python tools/my_process_data.py \
    --input $INPUT \
    --output-prefix $OUTPUT \
    --json-keys messages \
    --tokenizer-type HuggingFaceTokenizer \
    --tokenizer-model $TOKENIZER \
    --workers $WORKERS
