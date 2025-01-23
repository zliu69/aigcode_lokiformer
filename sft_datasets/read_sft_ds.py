from megatron.core.datasets import sft_datasets
from megatron.core.datasets import sft_indexed_dataset
from transformers import AutoTokenizer
from megatron.training.tokenizer.tokenizer import _HuggingFaceTokenizer
from megatron.core.datasets.utils import Split
import numpy as np
import random
import argparse



parser = argparse.ArgumentParser()
parser.add_argument('--tokenizer', type=str, default='/mnt/workspace/mdy/models/Qwen2.5-0.5B-Instruct') 
parser.add_argument('--data-prefix', type=str, default='/mnt/workspace/mdy/data/train_data/megatron_data_messages_document')
parser.add_argument('--skip-special-tokens', action='store_true')
args = parser.parse_args()

index_ds = sft_indexed_dataset.IndexedDataset(args.data_prefix)
tokenizer = _HuggingFaceTokenizer(args.tokenizer)
config = sft_datasets.GPTDatasetConfig(tokenizer=tokenizer, random_seed=42, sequence_length=2048,
                                    reset_attention_mask=False, create_attention_mask=False, 
                                    reset_position_ids=False, eod_mask_loss=False)

indices = np.arange(0,len(index_ds.sequence_lengths))
ds = sft_datasets.GPTDataset(index_ds, args.data_prefix, indices, 5000, Split.train, config)


counts = len(index_ds.sequence_lengths)
print('*'*50 + f' 数据总数量: {counts}')

inp = '0'
while inp != 'q':
    sample_idx = random.randint(0, counts-1)
    sample = ds[sample_idx]

    print('\n'*3 + '*'*80 + f' sample dict:')
    print(sample)
    print('\n'*3 + '*'*80 + f' decoding content: ')
    print(tokenizer.detokenize(sample['tokens'], skip_special_tokens=args.skip_special_tokens))
    print('\n'*3 + '*'*80 + f' decoding content which not mask labels: ')
    print(tokenizer.detokenize(sample['tokens'][sample['labels']!=-100], skip_special_tokens=args.skip_special_tokens))

    inp = input('input “q” will be quited, other will continue: ')

'''
python read_sft_ds.py \
    --tokenizer /mnt/workspace/mdy/models/Qwen2.5-0.5B-Instruct \
    --data-prefix /mnt/workspace/mdy/data/train_data/test/part_0000 \
    --skip-special-tokens
'''