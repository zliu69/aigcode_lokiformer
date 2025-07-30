# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

"""Sample Generate Mamba"""
import os
import sys

import torch.distributed
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__),
                                             os.path.pardir)))
from megatron.training import get_args
from megatron.training import print_rank_0
from megatron.core import mpu
from megatron.training.checkpointing import load_checkpoint
from megatron.training.initialize import initialize_megatron
from megatron.core.models.mamba import MambaMoEModel
from megatron.core.transformer.spec_utils import import_module
from megatron.training import get_model
from megatron.training.arguments import core_transformer_config_from_args
from megatron.inference.text_generation_server import MegatronServer
from megatron.inference.text_generation import generate_and_post_process
from megatron.inference.text_generation import beam_search_and_post_process
from megatron.core.models.mamba.jamba_layer_specs import get_jamba_stack_spec
from megatron.core.pipeline_parallel import get_forward_backward_func
# from ..pretrain_mamba_moe_exp import forward_step
import torch
import glob
import json
import math

def count_parameters_in_layer(model, layer_name):
    num_params = 0
    for name, param in model.named_parameters():
        if layer_name in name:
            num_params += param.numel()
            print_rank_0(f" - {name}: {param.numel()}")
    return num_params

# Taken from pretrain_mamba.py
def model_provider(pre_process=True, post_process=True) -> MambaMoEModel:
    """Builds the model.

    Args:
        pre_process (bool, optional): Set to true if you need to compute embedings. Defaults to True.
        post_process (bool, optional): Set to true if you need to want to compute output logits/loss. Defaults to True.


    Returns:
        MambaModel: The returned model
    """
    args = get_args()

    print_rank_0('building Mamba model ...')
    config = core_transformer_config_from_args(get_args())

    assert args.use_legacy_models == False, "Mamba only supported in Mcore!"

    # if args.spec is not None:
    #     mamba_stack_spec = import_module(args.spec)
    # else:
    #     raise("You must provide a valid Mamba layer spec!")
    mamba_moe_stack_spec = get_jamba_stack_spec(
        config=config,
        use_transformer_engine=(args.transformer_impl == 'transformer_engine')
    )
    # model = MambaMoEModel(
    #     config=config,
    #     mamba_stack_spec=mamba_stack_spec,
    #     vocab_size=args.padded_vocab_size,
    #     max_sequence_length=args.max_position_embeddings,
    #     pre_process=pre_process,
    #     hybrid_attention_ratio=args.hybrid_attention_ratio,
    #     hybrid_mlp_ratio=args.hybrid_mlp_ratio,
    #     hybrid_override_pattern=args.hybrid_override_pattern,
    #     post_process=post_process,
    #     fp16_lm_cross_entropy=args.fp16_lm_cross_entropy,
    #     parallel_output=False,
    #     share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
    #     position_embedding_type=args.position_embedding_type,
    #     rotary_percent=args.rotary_percent,
    #     rotary_base=args.rotary_base
    # )

    model = MambaMoEModel(
            config=config,
            mamba_moe_stack_spec=mamba_moe_stack_spec,
            vocab_size=args.padded_vocab_size,
            max_sequence_length=args.max_position_embeddings,
            pre_process=pre_process,
            hybrid_attention_ratio=args.hybrid_attention_ratio,
            hybrid_mlp_ratio=args.hybrid_mlp_ratio,
            hybrid_override_pattern=args.hybrid_override_pattern,
            post_process=post_process,
            fp16_lm_cross_entropy=args.fp16_lm_cross_entropy,
            parallel_output=False,
            share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
            position_embedding_type=args.position_embedding_type,
            rotary_percent=args.rotary_percent,
            rotary_base=args.rotary_base
        )

    for l in range(model.decoder.num_layers_per_pipeline_rank):
        layer_params = count_parameters_in_layer(model, f'decoder.layers.{l}.')
        print_rank_0(f" == params layer {l}: {layer_params}")

    return model

def add_text_generate_args(parser):
    group = parser.add_argument_group(title='text generation')
    group.add_argument("--port", type=int, default=5000,
                       help='port for text generation server to run on')
    return parser


if __name__ == "__main__":
    initialize_megatron(extra_args_provider=add_text_generate_args,
                        args_defaults={'tokenizer_type': 'GPT2BPETokenizer',
                                       'no_load_rng': True,
                                       'no_load_optim': True},
                                    #    validate=True
                                       )

    args = get_args()
    print("### args: {}\n".format(args))
    if args.num_layers_per_virtual_pipeline_stage is not None:
        print("Interleaved pipeline schedule is not yet supported for text generation.")
        exit()
    print_rank_0("WARNING: Forcing exit_on_missing_checkpoint to True for text "
                 "generation.")
    args.exit_on_missing_checkpoint = True
    args.max_gen_len = 2048
    # # args.test_data_dir = "/sharedata/zimoliu/code/UltraEval/datasets/mmlu/data/"
    # args.test_data_dir = "/sharedata/zimoliu/code/UltraEval/datasets/cmmlu/data/"
    # # args.test_data_dir = "/sharedata/zimoliu/code/UltraEval/datasets/ceval/data/"
    # args.result_dir = "/sharedata/zimoliu/code/zimo_jamba_66b_test/examples/mamba_moe/"
    # # Set up model and load checkpoint
    model = get_model(model_provider, wrap_with_ddp=False)

    if args.load is not None:
        _ = load_checkpoint(model, None, None)

    assert len(model) == 1, "Above condition should have caught this"
    model = model[0]
    print("### text gen rank: {}, model: {}\n".format(torch.distributed.get_rank(), model))
    
    # # print("### text gen rank: {}, get_all_ranks: {}\n".format(torch.distributed.get_rank(), mpu.get_all_ranks()))
    # # print("### text gen rank: {}, get_data_parallel_group: {}\n".format(torch.distributed.get_rank(), torch.distributed.get_process_group_ranks(mpu.get_data_parallel_group())))
    # # print("### text gen rank: {}, get_context_parallel_group: {}\n".format(torch.distributed.get_rank(), torch.distributed.get_process_group_ranks(mpu.get_context_parallel_group())))
    # # print("### text gen rank: {}, get_expert_model_parallel_group: {}\n".format(torch.distributed.get_rank(), torch.distributed.get_process_group_ranks(mpu.get_expert_model_parallel_group())))
    # # print("### text gen rank: {}, get_expert_tensor_and_model_parallel_group: {}\n".format(torch.distributed.get_rank(), torch.distributed.get_process_group_ranks(mpu.get_expert_tensor_and_model_parallel_group())))
    # # print("### text gen rank: {}, get_expert_tensor_parallel_group: {}\n".format(torch.distributed.get_rank(), torch.distributed.get_process_group_ranks(mpu.get_expert_tensor_parallel_group())))
    # # print("### text gen rank: {}, get_model_parallel_group: {}\n".format(torch.distributed.get_rank(), torch.distributed.get_process_group_ranks(mpu.get_model_parallel_group())))
    # # print("### text gen rank: {}, get_expert_data_parallel_group: {}\n".format(torch.distributed.get_rank(), torch.distributed.get_process_group_ranks(mpu.get_expert_data_parallel_group())))
    # # print("### text gen rank: {}, get_pipeline_model_parallel_group: {}\n".format(torch.distributed.get_rank(), torch.distributed.get_process_group_ranks(mpu.get_pipeline_model_parallel_group())))
    # # print("### text gen rank: {}, get_tensor_model_parallel_group: {}\n".format(torch.distributed.get_rank(), torch.distributed.get_process_group_ranks(mpu.get_tensor_model_parallel_group())))

    print("### text gen rank: {}, model: {}\n".format(torch.distributed.get_rank(), model))

    
    # input_files = glob.glob(os.path.join(args.test_data_dir, "**/*.json"), recursive=True) + glob.glob(os.path.join(args.test_data_dir, "**/*.jsonl"), recursive=True)
    # print("### input files: {}\n".format(input_files))

    dp_size = len(torch.distributed.get_process_group_ranks(mpu.get_data_parallel_group()))
    print("### dp size: {}, ranks: {}".format(dp_size, torch.distributed.get_process_group_ranks(mpu.get_data_parallel_group())))
    
    ## 直接输出测试 
    while True:
        # choice = torch.tensor(0, dtype=torch.long, device='cuda')
        # torch.distributed.broadcast(choice, 0,)
        if mpu.is_pipeline_first_stage() and mpu.get_tensor_model_parallel_rank() == 0:
            #and torch.distributed.get_rank()==0
            user_input = input("[Input]: ")
            user_input_format = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n".format(user_input)
            try:
                prompts_plus_generations, prompts_plus_generations_segments, \
            output_log_probs, tokens, _ = generate_and_post_process(model, prompts=[user_input_format], temperature=0.7, top_p_sampling=0.8, tokens_to_generate=args.max_gen_len, add_BOS=False, data_parallel=True)
                print("### Output rank: {},\nprompts_plus_generations: {},\nprompts_plus_generations_segments: {},\noutput_log_probs: {},\ntokens: {}".format(torch.distributed.get_rank(), prompts_plus_generations, prompts_plus_generations_segments, output_log_probs, tokens))
                print("### token len: {}\n".format(len(tokens[-1])))
                print("[Output]: {}\n".format(prompts_plus_generations[-1].rsplit("<|im_start|>assistant", 1)[-1].strip("<|im_end|>")))
            except ValueError as ve:
                pass
        else:
            try:
                generate_and_post_process(model, prompts=None, temperature=0.7, top_p_sampling=0.8, tokens_to_generate=args.max_gen_len, data_parallel=True)
            except ValueError as ve:
                pass
    ### mmlu、cmmlu、ceval ppl 选择选项测试
    
    