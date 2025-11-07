import base64
import pickle
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union
import re
import os
from os import PathLike

import safetensors.torch
import torch

# from olmo.aliases import PathOrStr
import json

__all__ = [
    "state_dict_to_safetensors_file",
    "safetensors_file_to_state_dict",
]

PathOrStr = Union[str, PathLike]

@dataclass(eq=True, frozen=True)
class STKey:
    keys: Tuple
    value_is_pickled: bool


def encode_key(key: STKey) -> str:
    b = pickle.dumps((key.keys, key.value_is_pickled))
    b = base64.urlsafe_b64encode(b)
    return str(b, "ASCII")


def decode_key(key: str) -> STKey:
    b = base64.urlsafe_b64decode(key)
    keys, value_is_pickled = pickle.loads(b)
    return STKey(keys, value_is_pickled)


def flatten_dict(d: Dict) -> Dict[STKey, torch.Tensor]:
    result = {}
    for key, value in d.items():
        if "_extra_state" in key:
                continue
        if isinstance(value, torch.Tensor):
            result[STKey((key,), False)] = value
            # result[STKey((key.replace('decoder', 'model'),), False)] = value

        elif isinstance(value, dict):
            value = flatten_dict(value)
            for inner_key, inner_value in value.items():
                if "_extra_state" in inner_key:
                    continue
                result[STKey((key,) + inner_key.keys, inner_key.value_is_pickled)] = inner_value
                # result[STKey((key.replace('decoder', 'model'),) + inner_key.keys, inner_key.value_is_pickled)] = inner_value

        else:
            pickled = bytearray(pickle.dumps(value))
            pickled_tensor = torch.frombuffer(pickled, dtype=torch.uint8)
            result[STKey((key,), True)] = pickled_tensor
            # result[STKey((key.replace('decoder', 'model'),), True)] = pickled_tensor

    return result


def unflatten_dict(d: Dict[STKey, torch.Tensor]) -> Dict:
    result: Dict = {}

    for key, value in d.items():
        if key.value_is_pickled:
            value = pickle.loads(value.numpy().data)

        target_dict = result
        for k in key.keys[:-1]:
            new_target_dict = target_dict.get(k)
            if new_target_dict is None:
                new_target_dict = {}
                target_dict[k] = new_target_dict
            target_dict = new_target_dict
        target_dict[key.keys[-1]] = value

    return result


def state_dict_to_safetensors_file(state_dict: Dict, filename: PathOrStr):
    state_dict = flatten_dict(state_dict)
    # print("state_dict: {}\n".format(state_dict))
    if not os.path.exists(filename):
        os.makedirs(filename, exist_ok=True)
    save_lst = [{} for _ in range(30)]
    # pattern = r'blocks\.(\d+)\.'
    pattern = r'layers\.(\d+)'
    n_bytes_sum = 0 
    for k, v in state_dict.items():
        # k.keys[0] = k.keys[0].replace('decoder', 'model')
        # print("k: {}, v: {}\n".format(k,v))
        # print(k.keys[0])
        # print(k)
        # match = re.search(pattern, k)
        match = re.search(pattern, k.keys[0])
        if match:
            idx = int(match.group(1)) // 1
            save_lst[idx][k] = v
        else:
            save_lst[-1][k] = v
        n_bytes_sum = n_bytes_sum + v.nbytes
    index_map = {}
    for _id, st_dict in enumerate(save_lst):
        state_dict_sp = {encode_key(k): v for k, v in st_dict.items()}
        file_k = "model-0000{}-of-00030.safetensors".format(_id + 1)
        f = os.path.join(filename, file_k)
        # index_map.update({"models.{}".format(k.keys[0]): file_k for k in st_dict.keys()})
        index_map.update({"{}".format(k.keys[0]): file_k for k in st_dict.keys()})
        # print(f)
        safetensors.torch.save_file(state_dict_sp, f)

    # if (layer_idx+1)%num_layers_per_file==0 or layer_idx == num_layers-1:
    # chunk_filename = os.path.join(args.save_path, f"model-{str(file_id).zfill(5)}-of-{str(num_files).zfill(5)}.safetensors")
    # print(chunk_filename)
    # file_id += 1
    # save_file(mixtral_state, chunk_filename, metadata={'format':'pt'})
    # index_map.update({key:chunk_filename.split('/')[-1] for key in mixtral_state})
    # n_bytes += sum([value.nbytes for key, value in mixtral_state.items()])
    # mixtral_state = {}

    # print("index_map : {}".format(index_map))
    with open(os.path.join(filename, 'model.safetensors.index.json'), 'w') as f:
        f.write(json.dumps({"metadata": {"total_size": n_bytes_sum},
                            "weight_map": index_map}, ensure_ascii=False, indent=4))
        # state_dict = {encode_key(k): v for k, v in state_dict.items()}
    # safetensors.torch.save_file(state_dict, filename)


def safetensors_file_to_state_dict(filename: PathOrStr, map_location: Optional[str] = None) -> Dict:
    if map_location is None:
        map_location = "cpu"
    state_dict = safetensors.torch.load_file(filename, device=map_location)
    state_dict = {decode_key(k): v for k, v in state_dict.items()}
    return unflatten_dict(state_dict)
