# import os
# import sys
# import json
# import argparse

# sys.path.append(
#     os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir))
# )

# from megatron.core.datasets.indexed_dataset import (
#     IndexedDataset,
#     IndexedDatasetBuilder,
#     get_bin_path,
#     get_idx_path,
# )


# def get_args():
#     parser = argparse.ArgumentParser()

#     group = parser.add_argument_group(title="input data")
#     group.add_argument(
#         "--input",
#         type=str,
#         required=True,
#         help="Path to directory containing all document files to merge",
#     )

#     group = parser.add_argument_group(title="output data")
#     group.add_argument(
#         "--output-prefix",
#         type=str,
#         required=True,
#         help="Path to binary output file without suffix",
#     )

#     group = parser.add_argument_group(title="miscellaneous")
#     group.add_argument(
#         "--multimodal",
#         action="store_true",
#         help="Whether the datasets are assumed to be multimodal"
#     )

#     args = parser.parse_args()

#     assert os.path.isdir(
#         args.input
#     ), f"ERROR: {args.input} is not a directory or does not exist"

#     assert os.path.isdir(
#         os.path.dirname(args.output_prefix)
#     ), f"ERROR: {os.path.dirname(args.output_prefix)} is not a directory or does not exist"

#     return args


# def main():
#     args = get_args()

#     prefixes = set()
#     for basename in os.listdir(args.input):
#         prefix, ext = os.path.splitext(basename)

#         if prefix in prefixes:
#             continue

#         if not os.path.isfile(os.path.join(args.input, basename)):
#             continue

#         ext_pair = ".bin" if ext == ".idx" else ".idx"
#         assert os.path.isfile(
#             os.path.join(args.input, prefix) + ext_pair
#         ), f"ERROR: {ext_pair} file not provided for {os.path.join(args.input, prefix)}"

#         prefixes.add(prefix)

#     builder = None
#     for prefix in sorted(prefixes):
#         if builder is None:
#             dataset = IndexedDataset(os.path.join(args.input, prefix), multimodal=args.multimodal)
#             builder = IndexedDatasetBuilder(
#                 get_bin_path(args.output_prefix), dtype=dataset.index.dtype, multimodal=args.multimodal
#             )
#             del dataset

#         builder.add_index(os.path.join(args.input, prefix))

#     builder.finalize(get_idx_path(args.output_prefix))


# if __name__ == '__main__':

#     main()


import os
import sys
import json
import argparse
from tqdm import tqdm  # 引入 tqdm

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir))
)

from megatron.core.datasets.indexed_dataset import (
    IndexedDataset,
    IndexedDatasetBuilder,
    get_bin_path,
    get_idx_path,
)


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


def read_paths_from_txt(file_path):
    """
    从 .txt 文件中读取路径。
    """
    with open(file_path, "r", encoding="utf-8") as f:
        paths = [line.strip() for line in f.readlines()]
    return paths


def main():
    args = get_args()

    if os.path.isfile(args.input):
        # 如果 input 是一个 .txt 文件，读取其中的路径
        paths = read_paths_from_txt(args.input)
    else:
        # 如果 input 是一个目录，读取目录下的所有 .txt 文件中的路径
        paths = []
        for root, _, files in os.walk(args.input):
            for file in files:
                if file.endswith(".txt"):
                    txt_path = os.path.join(root, file)
                    paths.extend(read_paths_from_txt(txt_path))

    prefixes = set()
    for prefix in paths:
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

        prefixes.add(prefix)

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

    builder = None
    current_file_size = 0
    file_counter = 0

    for prefix in tqdm(prefixes, desc="Processing prefixes"):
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
            

        builder.add_index(prefix)
        current_file_size += os.path.getsize(prefix + ".bin")

    # if builder is not None:
    builder.finalize(get_idx_path(f"{args.output_prefix}_{file_counter}"))


if __name__ == '__main__':
    main()