import os
import re
import sys
import argparse
import logging
from typing import Dict, Any

import torch

# Keep project path behavior consistent with existing tools
MEGATRON_PATH = '/workspace/liyuchen/workspace/zm60b_sft/megatron_jamba'
sys.path.append(MEGATRON_PATH)

from safetensors_util import state_dict_to_safetensors_file  # noqa: E402


def remap_and_merge_state_dicts(
    root_checkpoint_dir: str,
    pp_size: int,
    layers_per_stage: int,
    iter_dir_name: str = "iter_0000000",
) -> Dict[str, Any]:
    checkpoint_dir = os.path.join(root_checkpoint_dir, iter_dir_name)
    layer_num_pattern = re.compile(r"layers\.(\d+)")

    
    merged_stage_dict_list = []

    for pp_rank in range(pp_size):
        ckpt_path = os.path.join(
            checkpoint_dir,
            f"mp_rank_00_00{pp_rank}",
            "model_optim_rng.pt",
        )
        logging.info(f"Loading checkpoint: {ckpt_path}")
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state_dict: Dict[str, Any] = checkpoint["model"]

        keys = list(state_dict.keys())
        for key in keys:
            value = state_dict.get(key)
            if value is None:
                # Drop auxiliary or empty tensors consistently with existing script behavior
                state_dict.pop(key)
                continue

            match = layer_num_pattern.search(key)
            if match:
                layer_num = int(match.group(1))
                new_layer_num = layer_num + pp_rank * layers_per_stage
                new_key = layer_num_pattern.sub(f"layers.{new_layer_num}", key)
                # if new_key != key:
                    # state_dict[new_key] = state_dict.pop(key)
                
                state_dict[new_key] = state_dict.pop(key)

        # Merge into the global state dict (later ranks can overwrite if keys collide intentionally)
        merged_stage_dict_list.append(state_dict)
    
    merged_state_dict: Dict[str, Any] = {}
    for sd in merged_stage_dict_list:
        merged_state_dict.update(sd)

    return merged_state_dict


def main():
    parser = argparse.ArgumentParser(
        description="Merge Megatron PP checkpoints and convert to safetensors in one step."
    )
    parser.add_argument(
        "--checkpoint_dir",
        required=True,
        help="Root directory containing per-PP-rank checkpoints (with iter_0000000 inside)",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output .safetensors file path or directory (if directory, will write merged_model_state_dict.safetensors)",
    )
    parser.add_argument(
        "--pp-size",
        type=int,
        default=8,
        help="Pipeline parallel size. Default: 8 (to match existing script)",
    )
    parser.add_argument(
        "--layers-per-stage",
        type=int,
        default=4,
        help="Number of transformer layers per PP stage used for index remapping. Default: 4",
    )
    parser.add_argument(
        "--iter-dir-name",
        type=str,
        default="iter_0000000",
        help="Iteration subdirectory name under checkpoint_dir. Default: iter_0000000",
    )

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    merged_state_dict = remap_and_merge_state_dicts(
        root_checkpoint_dir=args.checkpoint_dir,
        pp_size=args.pp_size,
        layers_per_stage=args.layers_per_stage,
        iter_dir_name=args.iter_dir_name,
    )

    output_path = args.output
    # if os.path.isdir(output_path):
    #     # Write to a default filename inside the directory
    #     basename = os.path.basename(os.path.normpath(args.checkpoint_dir)) or "merged"
        # output_path = os.path.join(output_path, f"{basename}")

    logging.info(f"Writing safetensors to: {output_path}")
    state_dict_to_safetensors_file(merged_state_dict, output_path)
    logging.info("Done.")


if __name__ == "__main__":
    main()


