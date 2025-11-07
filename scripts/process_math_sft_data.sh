# dataset_name=$1

# rm /sharedata/liyuchen/data/MegatronDataset/tulu3-sft/${dataset_name}*

# dataset_name=qwmath-mixture-v1
# input_file=data/${dataset_name}.jsonl

# python tools/preprocess_math_data_conversations_sft.py \
#     --input $input_file \
#     --json-keys session \
#     --output-prefix /sharedata/liyuchen/data/qMath_mix/$dataset_name \
#     --workers 32 --tokenizer-type HuggingFaceTokenizer \
#     --tokenizer-model /workspace/zimoliu/models/Qwen2.5-1.5B-Instruct-tokenizer



dataset_name=tulu-sft-math-50k
python tools/preprocess_math_data_conversations_sft.py \
    --input /sharedata/liyuchen/data/tulu3-sft-math/${dataset_name}.jsonl \
    --json-keys messages \
    --output-prefix /sharedata/liyuchen/data/MegatronDataset/tulu3-sft/${dataset_name}-diffv2 \
    --workers 32 --tokenizer-type HuggingFaceTokenizer \
    --tokenizer-model /workspace/zimoliu/models/Qwen2.5-1.5B-Instruct-tokenizer


# python -m ipdb tools/preprocess_math_data_conversations_sft.py \
#     --input /sharedata/liyuchen/data/tulu3-sft-math/tulu-sft-math-10k.jsonl \
#     --json-keys messages \
#     --output-prefix /sharedata/liyuchen/data/MegatronDataset/tulu3-sft/tulu-sft-math-10k \
#     --tokenizer-type HuggingFaceTokenizer \
#     --tokenizer-model /workspace/zimoliu/models/Qwen2.5-1.5B-Instruct-tokenizer \
#     --worker 1 \
#     --debug 