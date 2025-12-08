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



# dataset_name=qwmath-mixture-v2
# python tools/preprocess_math_data_conversations_sft.py \
#     --input data/$dataset_name.jsonl \
#     --json-keys session \
#     --output-prefix /sharedata/liyuchen/data/MegatronDataset/qMath_mix/${dataset_name} \
#     --workers 32 --tokenizer-type HuggingFaceTokenizer \
#     --tokenizer-model /workspace/zimoliu/models/Qwen2.5-1.5B-Instruct-tokenizer


# python -m ipdb tools/preprocess_math_data_conversations_sft.py \
#     --input /sharedata/liyuchen/data/tulu3-sft-math/tulu-sft-math-10k.jsonl \
#     --json-keys messages \
#     --output-prefix /sharedata/liyuchen/data/MegatronDataset/tulu3-sft/tulu-sft-math-10k \
#     --tokenizer-type HuggingFaceTokenizer \
#     --tokenizer-model /workspace/zimoliu/models/Qwen2.5-1.5B-Instruct-tokenizer \
#     --worker 1 \
#     --debug 

# dataset_name=v1_2025_1105_zm_part
dataset_name=qmathmixv2+mathbench32x
python tools/preprocess_math_data_conversations_sft.py \
    --input /sharedata/liyuchen/data/zm60b_math_sft/${dataset_name}-normalized.jsonl \
    --output-prefix /sharedata/liyuchen/data/MegatronDataset/ablations/${dataset_name} \
    --workers 32 --tokenizer-type HuggingFaceTokenizer \
    --tokenizer-model /workspace/zimoliu/models/Qwen2.5-1.5B-Instruct-tokenizer


# python tools/normalize_mixed_jsonl.py \
#     --input /path/in.jsonl --output /path/out_normalized.jsonl \
#     --report-samples 8 --report-json /tmpworkspace/skip_report.json    