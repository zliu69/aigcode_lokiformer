# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.

"""Processing large data for pretraining."""
import argparse
import json
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__),
                                             os.path.pardir)))
import time
import glob
import numpy as np
import multiprocessing

from megatron.core.datasets import sft_indexed_dataset as indexed_dataset

from transformers import AutoTokenizer


# https://stackoverflow.com/questions/33139531/preserve-empty-lines-with-nltks-punkt-tokenizer



class Encoder(object):
    def __init__(self, args):
        self.args = args

    def initializer(self):
        # Use Encoder class as a container for global data
        Encoder.tokenizer = AutoTokenizer.from_pretrained(self.args.tokenizer, trust_remote_code=True)

    def encode(self, json_line):
        data = json.loads(json_line)

        text = data['messages']

        input_ids = Encoder.tokenizer.apply_chat_template(text, tokenize=True, add_generation_prompt=False, return_tensors='np')[0]
        labels = np.full_like(input_ids, -100)

        bos_token_id = 151644
        eos_token_id = 151645
        start_locs = np.where(input_ids==bos_token_id)[0]
        offset = 3
        end_locs = np.where(input_ids==eos_token_id)[0]
        for idx in range(2, len(start_locs), 2):
            start = start_locs[idx]
            end = end_locs[idx]
            labels[start+offset:end+1] = input_ids[start+offset:end+1]

        return input_ids, labels, [len(input_ids)], len(json_line)


class Partition(object):
    def __init__(self, args, workers):
        self.args = args
        self.workers = workers

    def print_processing_stats(self, count, proc_start, total_bytes_processed):
        if count % self.args.log_interval == 0:
            current = time.time()
            elapsed = current - proc_start
            mbs = total_bytes_processed/elapsed/1024/1024
            print(f"Processed {count} documents",
                  f"({count/elapsed} docs/s, {mbs} MB/s).",
                  file=sys.stderr)


    def process_json_file(self, file_name):
        input_file_name, output_prefix = file_name
        if not os.path.exists(output_prefix):
            os.mkdir(output_prefix)

        output_prefix = os.path.join(output_prefix, input_file_name.split('/')[-1].split('.')[0])
        print("Opening", input_file_name)
        fin = open(input_file_name, 'r', encoding='utf-8')

        startup_start = time.time()
        encoder = Encoder(self.args)
        pool = multiprocessing.Pool(self.workers, initializer=encoder.initializer)
        encoded_docs = pool.imap(encoder.encode, fin, 32)

        token_bin_files = f"{output_prefix}_token.bin"
        label_bin_files = f"{output_prefix}_label.bin"
        index_idx_files = f"{output_prefix}_index.idx"
        
        tokenizer = AutoTokenizer.from_pretrained(self.args.tokenizer, trust_remote_code=True)
        builder = indexed_dataset.IndexedDatasetBuilder(
            token_bin_files, label_bin_files,
            dtype=indexed_dataset.DType.optimal_dtype(tokenizer.vocab_size),
        )

        startup_end = time.time()
        proc_start = time.time()
        total_bytes_processed = 0
        print("Time to startup:", startup_end - startup_start)
        for i, (tokens, labels, sentence_lens, bytes_processed) in enumerate(encoded_docs, start=1):
            total_bytes_processed += bytes_processed
            builder.add_document(tokens, labels, sentence_lens)
            self.print_processing_stats(i, proc_start, total_bytes_processed)

        fin.close()
        builder.finalize(index_idx_files)


def get_args():
    parser = argparse.ArgumentParser()
    group = parser.add_argument_group(title='input data')
    group.add_argument('--input', type=str, required=True,
                       help='Path to input JSON')
    group.add_argument('--output', type=str, required=True,
                       help='Path to binary output file without suffix')
    group.add_argument('--tokenizer', type=str, required=True)
    group = parser.add_argument_group(title='runtime')
    group.add_argument('--workers', type=int, required=True,
                       help=('Number of worker processes to launch.'
                             'A good default for fast pre-processing '
                             'is: (workers * partitions) = available CPU cores.'))
    group.add_argument('--log-interval', type=int, default=1000,
                       help='Interval between progress updates')
    args = parser.parse_args()

    return args




def main():
    args = get_args()
    
    in_ss_out_names = []
    for file_path in glob.glob(args.input):
        file_names = {
            'partition': file_path,
            'output_prefix': args.output}
        in_ss_out_names.append(file_names)


    partition = Partition(args, int(args.workers/len(in_ss_out_names)))

    processes = []
    for name in in_ss_out_names:
        p = multiprocessing.Process(target=partition.process_json_file,
                                    args=((name['partition'], name['output_prefix']),))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()



if __name__ == '__main__':

    main()

'''
python tools/sft_process_data.py \
    --input /mnt/workspace/mdy/data/train_data/low_math/\* \
    --output /mnt/workspace/mdy/data/train_data/test \
    --tokenizer /mnt/workspace/mdy/models/Qwen2.5-0.5B-Instruct \
    --workers 32

'''
