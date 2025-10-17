import logging

import torch

# from olmo.aliases import PathOrStr
from safetensors_util import state_dict_to_safetensors_file
from typing import Union
from os import PathLike
import sys
megatron_path = '/workspace/zimoliu/code/zimo_jamba_66b_test'
sys.path.append(megatron_path)

PathOrStr = Union[str, PathLike]

def main(input: PathOrStr, output: PathOrStr):
    state_dict = torch.load(input, map_location='cpu')
    state_dict_to_safetensors_file(state_dict, output)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        prog=__file__, description="Convert state dicts in pt format to state dicts in safetensors format."
    )

    # parser.add_argument("input", default="/sharedata/zimoliu/code/zimo_jamba_66b_test/examples/mamba_moe/checkpoints/jamba_60B_te_1node_pp8_ep1_official_ckpt0/merged_model_state_dict.pt", nargs='?',  help="Path to the input file. Default is 'input.pt'.")
    # parser.add_argument("input", default="/workspace/zimoliu/ckpts/jamba_60B_128k_v6_1node_pp8_ep1_official_ckpt38000/merged_model_state_dict.pt", nargs='?',  help="Path to the input file. Default is 'input.pt'.")
    parser.add_argument("input", default="/workspace/zimoliu/ckpts/jamba_60b_aws_oh_pp8_ep4_efa_512k_sft_v1_16node_ckpt75000/merged_model_state_dict.pt", nargs='?',  help="Path to the input file. Default is 'input.pt'.")

    # parser.add_argument("output", default="/sharedata/zimoliu/code/zimo_jamba_66b_test/examples/mamba_moe/checkpoints/jamba_60B_hf_v2", nargs='?',  help="Path to the output file. Default is 'output.pt'.")
    # parser.add_argument("output", default="/sharedata/zimoliu/ckpts/jamba_60B_128k_v6_1node_pp8_ep1_official_ckpt38000/hf", nargs='?',  help="Path to the output file. Default is 'output.pt'.")
    parser.add_argument("output", default="/sharedata/zimoliu/ckpts/jamba_60b_aws_oh_pp8_ep4_efa_512k_sft_v1_16node_ckpt75000/hf", nargs='?',  help="Path to the output file. Default is 'output.pt'.")

    
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    main(args.input, args.output)
