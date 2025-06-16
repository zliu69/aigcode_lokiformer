
import os
import sys
import random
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


def merge_json_files_to_dict(input_path):
    """
    读取指定路径下的所有 .json 或 .jsonl 文件，解析每行的内容，并将它们合并成一个字典。
    每行的格式为：
    {
        "file_prefix": pref,
        "document_index": sampled_document_indices
    }

    参数:
        input_path (str): 包含 .json 或 .jsonl 文件的目录路径。

    返回:
        dict: 合并后的字典，键是 file_prefix，值是 sampled_document_indices。
    """
    merged_dict = {}

    # 遍历指定路径下的所有文件
    for filename in os.listdir(input_path):
        if filename.endswith(".json") or filename.endswith(".jsonl"):
            file_path = os.path.join(input_path, filename)
            print(f"Processing file: {file_path}")
            
            # 打开并读取文件
            with open(file_path, 'r', encoding='utf-8') as file:
                for line in file:
                    try:
                        # 解析 JSON 行
                        data = json.loads(line)
                        # 提取 file_prefix 和 sampled_document_indices
                        file_prefix = data["file_prefix"]
                        sampled_document_indices = data["document_index"]
                        
                        # 将数据添加到字典中
                        if file_prefix in merged_dict:
                            merged_dict[file_prefix].extend(sampled_document_indices)
                        else:
                            merged_dict[file_prefix] = sampled_document_indices
                    except json.JSONDecodeError as e:
                        print(f"Error decoding JSON from file {file_path}: {e}")
                    except KeyError as e:
                        print(f"Missing key in JSON data from file {file_path}: {e}")
    for k, v in merged_dict.items():
        print("pref: {}, len: {}\n".format(k, len(v)))
    return merged_dict


def sample_idx_from_bin_file_list(bin_file_list, sample_weight, merged_dict):
    """
    遍历目录list，读取.idx 文件长度，采样后记录序号在json中。

    参数:
        bin_file_list (list[str]): 目标文件夹路径。
        sample_weight (float): 采样权重

    返回:
        json_list: {"dir": "bin_file_dir_prefix", "sampled_docs_idx": [int]}。
    """
    
    sampled_data = []
    for pref in bin_file_list:
        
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
        
        if pref not in merged_dict:
            sampled_document_indices = random.sample(range(sample_counts), num_documents_to_sample)

            sampled_data.append({
                    "file_prefix": pref,
                    "document_index": sampled_document_indices
                })
        else:    
            # 创建一个包含所有可能序号的集合
            all_indices_set = set(range(sample_counts))
            # 计算未使用的序号集合
            used_indices_set = set(merged_dict[pref])
            available_indices_set = all_indices_set - used_indices_set
            print("all_indices_set: {}, used_indices_set: {}, available_indices_set: {}\n".format(len(all_indices_set), len(used_indices_set), len(available_indices_set)))
            # 检查是否有足够的可用序号
            if len(available_indices_set) < num_documents_to_sample:
                # raise ValueError(f"Not enough available indices to sample {num_documents_to_sample} documents. "
                #                 f"Only {len(available_indices_set)} available indices left.")
                num_documents_to_sample = len(available_indices_set)
            # 从可用序号集合中随机采样
            sampled_document_indices = random.sample(available_indices_set, num_documents_to_sample)
            
            # # 更新已用序号集合
            # used_indices_set.update(sampled_document_indices)
            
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
    if len(sys.argv) != 6:
        print("Usage: python script.py <file_dir_prefix> <weight> <sample_weight> <output_dir> <previous_dir>")
        sys.exit(1)

    file_dir_prefix = sys.argv[1]
    weight = float(sys.argv[2])
    sample_weight = float(sys.argv[3])
    output_dir_prefix = sys.argv[4]
    previous_dir = sys.argv[5]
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
    merge_dict = merge_json_files_to_dict(previous_dir)
    bin_file_list = collect_bin_files_with_idx(file_dir_prefix)
    random.shuffle(bin_file_list)  # 打乱顺序
    if len(bin_file_list) * weight > 1:
        selected_files = bin_file_list[:int(len(bin_file_list) * weight)]  # 根据 weight 筛选文件
    else:
        selected_files = bin_file_list[:1]

    res_json_lst = sample_idx_from_bin_file_list(selected_files, sample_weight, merge_dict)
    output_json = os.path.join(output_dir_prefix, "{}_output.json".format(file_dir_prefix.split("/")[-1],))
    print("output_txt dir: {}\n".format(output_json))

    save_to_json(res_json_lst, output_json)

    print(f"json 文件已保存到 {output_json}, 目录个数: {len(res_json_lst)}")
