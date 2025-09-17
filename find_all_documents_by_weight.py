
import os
import sys
import random
from tqdm import tqdm 
import json
from megatron.core.datasets import indexed_dataset

def collect_bin_files_with_idx(directory):
    """
    遍历目录，收集所有 .bin 文件的绝对路径（去掉 .bin 后缀），并确保同级目录下存在对应的 .idx 文件。

    参数:
        directory (str): 目标文件夹路径。

    返回:
        list: 所有符合条件的 .bin 文件的绝对路径（去掉 .bin 后缀）。
    """
    bin_file_paths = []
    if os.path.isdir(directory):
        for root, _, files in os.walk(directory):
            for file in files:
            # for bin_file in bin_files:
                if file.endswith(".bin"):
                    bin_file_path = os.path.join(root, file)
                    idx_file = bin_file_path.replace(".bin", ".idx")
                    if os.path.exists(idx_file):  # 确保同级目录下存在对应的 .idx 文件
                        path_without_extension = os.path.splitext(bin_file_path)[0]  # 去掉 .bin 后缀
                        bin_file_paths.append(path_without_extension)
    elif os.path.isfile(directory):
        assert directory.endswith(".bin")
        bin_file_path = directory
        idx_file = bin_file_path.replace(".bin", ".idx")
        if os.path.exists(idx_file):  # 确保同级目录下存在对应的 .idx 文件
            path_without_extension = os.path.splitext(bin_file_path)[0]  # 去掉 .bin 后缀
            bin_file_paths.append(path_without_extension)

    return bin_file_paths


def sample_idx_from_bin_file_list(bin_file_list, sample_weight):
    """
    遍历目录list，读取.idx 文件长度，采样后记录序号在json中。

    参数:
        bin_file_list (list[str]): 目标文件夹路径。
        sample_weight (float): 采样权重

    返回:
        json_list: {"dir": "bin_file_dir_prefix", "sampled_docs_idx": [int]}。
    """
    
    sampled_data = []
    # for pref in bin_file_list:
    for pref in tqdm(bin_file_list, desc="Sampling documents"):
        if sample_weight > 1.0:
            num_documents_to_sample = int(sample_weight)
        else:
            num_documents_to_sample = None
        idx_path = pref + ".idx"
        idx_file = indexed_dataset._IndexReader(idx_path, False)
        print("idx file path: {}\n".format(idx_file))
        sample_counts = idx_file.sequence_count
        print("sample_counts: {}\n".format(sample_counts))
        # 按照 document_weight 随机选取document
        if not num_documents_to_sample:
            if int(sample_counts * sample_weight) < 1:
                num_documents_to_sample = 1
            else:
                num_documents_to_sample = int(sample_counts * sample_weight)
        else:
            assert num_documents_to_sample <= sample_counts
        print("sample_weight: {}, num_documents_to_sample: {}\n".format(sample_weight, num_documents_to_sample))
        sampled_document_indices = random.sample(range(sample_counts), num_documents_to_sample)

        sampled_data.append({
                "file_prefix": pref,
                "document_index": sampled_document_indices
            })

    return sampled_data

def save_to_json(data, output_file):
    """
    将收集到的路径写入 json 文件，每行一个路径。

    参数:
        data (json list): 需要写入的路径列表。
        output_file (str): 输出的文件路径。
    """
    docs_count = 0
    with open(output_file, 'w', encoding='utf-8') as output_file:
        # 每个新的 JSON 对象写入一行
        for item in data:
            # 确保支持非 ASCII 字符
            docs_count = docs_count + len(item["document_index"])
            output_file.write(json.dumps(item, ensure_ascii=False) + '\n')  # 换行分隔每个 JSON 对象
    print("Docs num in total: {}".format(docs_count))

if __name__ == "__main__":
    if len(sys.argv) != 5:
        print("Usage: python script.py <file_dir_prefix> <weight> <sample_weight> <output_dir>")
        sys.exit(1)

    file_dir_prefix = sys.argv[1]
    weight = float(sys.argv[2])
    sample_weight = float(sys.argv[3])
    output_dir_prefix = sys.argv[4]
    # if "opencoder/java" in file_dir_prefix and "javascript" not in file_dir_prefix:
    #     print("only java in file dir need to down sample")
    #     weight = weight * 0.5
    # if "opencoder/html" in file_dir_prefix and "javascript" not in file_dir_prefix:
    #     print("only html in file dir need to down sample")
    #     weight = weight * 0.1
    print("output_dir_prefix: {}\n".format(output_dir_prefix))
    if not (0.0 <= weight <= 1.0):
        print("Error: Weight must be a float between 0.0 and 1.0")
        sys.exit(1)

    # if not (0.0 <= sample_weight <= 1.0):
    #     print("Error: Sample weight must be a float between 0.0 and 1.0")
    #     sys.exit(1)

    bin_file_list = collect_bin_files_with_idx(file_dir_prefix)
    random.shuffle(bin_file_list)  # 打乱顺序
    if len(bin_file_list) * weight > 1:
        selected_files = bin_file_list[:int(len(bin_file_list) * weight)]  # 根据 weight 筛选文件
    else:
        selected_files = bin_file_list[:1]

    res_json_lst = sample_idx_from_bin_file_list(selected_files, sample_weight)
    output_json = os.path.join(output_dir_prefix, "{}_output.json".format(file_dir_prefix.split("/")[-1],))
    print("output_txt dir: {}\n".format(output_json))

    save_to_json(res_json_lst, output_json)

    print(f"json 文件已保存到 {output_json}, 目录个数: {len(res_json_lst)}")
