chmod +x scripts/sample_merge_ratio.sh

scripts/sample_merge_ratio.sh data/qwmath-mixture-v1.jsonl 42 \
    quark_rft_v5_40k_dedup.jsonl 0.2 \
    qwenmath_sft_v7_300k.jsonl 0.1

