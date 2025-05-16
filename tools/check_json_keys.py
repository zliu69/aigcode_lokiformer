import os
import json

def check_json_files(directory, keys):
    """
    检查指定目录下的所有.json或.jsonl文件，确保每个文件的第一个JSON对象包含所有指定的键。
    如果某个文件的第一个JSON对象不包含所有键，则打印出该文件的路径。

    :param directory: 要检查的目录路径
    :param keys: 需要检查的键列表
    """
    # 遍历指定目录下的所有文件
    for root, _, files in os.walk(directory):
        for file in files:
            if file.endswith('.json') or file.endswith('.jsonl'):
                file_path = os.path.join(root, file)
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        # 读取第一个JSON对象
                        first_json = json.loads(f.readline().strip())
                        # 检查是否包含所有指定的键
                        for key in keys:
                            if key not in first_json:
                                print(f"不包含所有键的文件：{file_path}, key：{key}")
                        #     if key=="session":

                        # if not all(key in first_json for key in keys):
                        #     print(f"不包含所有键的文件：{file_path}")
                        
                        else:
                            print(f"检测成功：{file_path}")
                except json.JSONDecodeError:
                    print(f"无法解析JSON的文件：{file_path}")
                except Exception as e:
                    print(f"处理文件时出错：{file_path}，错误信息：{e}")
                

# 示例用法
if __name__ == "__main__":
    # 输入目录路径和键列表
    directory_path = input("请输入目录路径：")
    keys_to_check = input("请输入要检查的键（用逗号分隔）：").split(',')

    # 调用函数检查JSON文件
    check_json_files(directory_path, keys_to_check)