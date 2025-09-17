import os
import sys
import json
import argparse
from tqdm import tqdm  # 引入 tqdm
import torch

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir))
)

from megatron.core.datasets.indexed_dataset import (
    IndexedDataset,
    IndexedDatasetBuilder,
    get_bin_path,
    get_idx_path,
)

from megatron.core.datasets import indexed_dataset


def get_args():
    parser = argparse.ArgumentParser()

    group = parser.add_argument_group(title="input data")
    group.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to directory containing all document files to merge or path to .txt file with absolute paths",
    )

    group = parser.add_argument_group(title="output data")
    group.add_argument(
        "--output-prefix",
        type=str,
        required=True,
        help="Path to binary output file without suffix",
    )

    group = parser.add_argument_group(title="miscellaneous")
    group.add_argument(
        "--multimodal",
        action="store_true",
        help="Whether the datasets are assumed to be multimodal"
    )

    group.add_argument(
        "--max-file-size",
        type=int,
        default=500 * 1024 * 1024 * 1024,  # 500 GB
        help="Maximum size of a single output file in bytes"
    )

    args = parser.parse_args()

    assert os.path.exists(
        args.input
    ), f"ERROR: {args.input} does not exist"

    return args


def read_paths_from_json(file_path):
    """
    从 .txt 文件中读取路径。
    """
    paths = []
    with open(file_path, "r", encoding="utf-8") as f:
        for json_line in f.readlines():
            paths.append(json.loads(json_line))
        # paths = [line.strip() for line in f.readlines()]
    return paths


def main():
    args = get_args()

    if os.path.isfile(args.input):
        # 如果 input 是一个 .txt 文件，读取其中的路径
        paths = read_paths_from_json(args.input)
    else:
        # 如果 input 是一个目录，读取目录下的所有 .txt 文件中的路径
        paths = []
        for root, _, files in os.walk(args.input):
            for file in files:
                if file.endswith(".json") or file.endswith(".jsonl"):
                    js_path = os.path.join(root, file)
                    paths.extend(read_paths_from_json(js_path))


    prefixes = []
    sample_ids_lst = []
    for path in paths:
        prefix = path["file_prefix"]
        sample_ids = path["document_index"]
        # prefix, ext = os.path.splitext(path)

        if prefix in prefixes:
            continue

        # if not os.path.isfile(path):
        #     continue

        ext_pair = ".bin" 
        # if ext == ".idx" else ".idx"
        assert os.path.isfile(
            prefix + ext_pair
        ), f"ERROR: {ext_pair} file not provided for {prefix}"

        ext_pair = ".idx" 
        # if ext == ".idx" else ".idx"
        assert os.path.isfile(
            prefix + ext_pair
        ), f"ERROR: {ext_pair} file not provided for {prefix}"

        prefixes.append(prefix)
        sample_ids_lst.append(sample_ids)


        
        

    builder = None
    current_file_size = 0
    file_counter = 0

    for idx, prefix in tqdm(enumerate(prefixes), desc="Processing prefixes"):
        print(f"Processing: {prefix}\n")

        if builder is None or current_file_size > args.max_file_size:
            if builder is not None:
                print("saving ... {}_{}\n".format(args.output_prefix, file_counter))
                builder.finalize(get_idx_path(f"{args.output_prefix}_{file_counter}"))
                file_counter += 1
                current_file_size = 0
                builder = None

            dataset = IndexedDataset(prefix, multimodal=args.multimodal)
            builder = IndexedDatasetBuilder(
                get_bin_path(f"{args.output_prefix}_{file_counter}"),
                dtype=dataset.index.dtype,
                multimodal=args.multimodal
            )
            del dataset
            

        # builder.add_index(prefix)
        mmap_file = indexed_dataset._MMapBinReader(prefix + '.bin')
        idx_file = indexed_dataset._IndexReader(prefix + '.idx', False)

        # for sample_idx in sample_ids_lst[idx]:
        for sample_idx in tqdm(
                    sample_ids_lst[idx],
                    desc=f"Sampling {os.path.basename(prefix)}",
                    unit="doc",
                    leave=False          # 完成后自动清除，避免外层进度条刷屏
            ):
            token_ids = torch.tensor(mmap_file.read(idx_file.dtype, idx_file.sequence_lengths[sample_idx], idx_file.sequence_pointers[sample_idx]))
            builder.add_document([token_ids], [idx_file.sequence_lengths[sample_idx]])

        current_file_size = os.path.getsize(get_bin_path(f"{args.output_prefix}_{file_counter}"))

    # if builder is not None:
    builder.finalize(get_idx_path(f"{args.output_prefix}_{file_counter}"))
    # builder = None
    # # for prefix in sorted(prefixes):
    # for prefix in tqdm(sorted(prefixes), desc="Processing prefixes"):
    #     print("processing :{}\n".format(prefix))
    #     if builder is None:
    #         dataset = IndexedDataset(prefix, multimodal=args.multimodal)
    #         builder = IndexedDatasetBuilder(
    #             get_bin_path(args.output_prefix), dtype=dataset.index.dtype, multimodal=args.multimodal
    #         )
    #         del dataset

    #     builder.add_index(prefix)

    # builder.finalize(get_idx_path(args.output_prefix))

    


if __name__ == '__main__':
    main()