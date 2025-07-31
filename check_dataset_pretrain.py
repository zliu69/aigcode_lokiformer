from megatron.core.datasets import indexed_dataset
from transformers import AutoTokenizer
import argparse
import random

parser = argparse.ArgumentParser()
parser.add_argument('--tokenizer', type=str, default='/mnt/workspace/mdy/models/Qwen2.5-0.5B-Instruct') 
parser.add_argument('--data-prefix', type=str, default='/mnt/workspace/mdy/data/train_data/megatron_data_messages_document')
parser.add_argument('--show-token-ids', action='store_true')
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
mmap_file = indexed_dataset._MMapBinReader(args.data_prefix + '.bin')
idx_file = indexed_dataset._IndexReader(args.data_prefix + '.idx', False)

counts = idx_file.sequence_count
print('*'*50 + f' 数据总数量: {counts}')
print("### idx_file document_indices: {}, sequence_lengths: {}\n".format(idx_file.document_indices, idx_file.sequence_lengths))
inp = '0'
sample_idx = counts-1
while inp != 'q':
    # sample_idx = random.randint(0, counts-1)
    
    token_ids = mmap_file.read(idx_file.dtype, idx_file.sequence_lengths[sample_idx], idx_file.sequence_pointers[sample_idx])
    print('*'*50 + f' sample_idx: {sample_idx}' + ' / ' + f'{counts}')
    if args.show_token_ids:
        print('*'*50 + f' token_ids:')
        print(token_ids)
        print("len: {}\n".format(len(token_ids)))

        # half_len = int(len(token_ids)/2)
        # origin_ids = token_ids[:half_len]
        # label_ids = token_ids[half_len:]
        # # 复制数组
        # label_ids_copy = label_ids.copy()

        # # 修改副本
        # label_ids_copy[label_ids_copy == -100] = 0
        print("first 100 token: {}\n".format(token_ids[:100]))
        print("last 10 token: {}\n".format(token_ids[-10:]))
        # print('*'*50 + f' decoding contents:')

        # print("origin ids decoding: {}\n".format(tokenizer.decode(origin_ids, skip_special_tokens=False)))
        # print("label ids decoding: {}\n".format(tokenizer.decode(label_ids_copy, skip_special_tokens=False)))
    print('*'*50 + f' decoding contents:')
    print(tokenizer.decode(token_ids, skip_special_tokens=False))
    sample_idx = sample_idx - 1
    inp = input('input “q” will be quited, other will continue: ')

# '''
# python check_data.py \
#     --tokenizer /mnt/workspace/mdy/models/Qwen2.5-0.5B-Instruct \
#     --data-prefix /mnt/workspace/mdy/data/train_data/megatron_data_messages_document
#     --show-token-ids
# '''