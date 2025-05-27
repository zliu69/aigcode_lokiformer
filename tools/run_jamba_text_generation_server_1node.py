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
    if args.num_layers_per_virtual_pipeline_stage is not None:
        print("Interleaved pipeline schedule is not yet supported for text generation.")
        exit()
    print_rank_0("WARNING: Forcing exit_on_missing_checkpoint to True for text "
                 "generation.")
    args.exit_on_missing_checkpoint = True
    # args.test_data_dir = "/sharedata/zimoliu/code/UltraEval/datasets/mmlu/data/"
    args.test_data_dir = "/sharedata/zimoliu/code/UltraEval/datasets/cmmlu/data/"
    # args.test_data_dir = "/sharedata/zimoliu/code/UltraEval/datasets/ceval/data/"
    args.result_dir = "/sharedata/zimoliu/code/zimo_jamba_66b_test/examples/mamba_moe/"
    # Set up model and load checkpoint
    model = get_model(model_provider, wrap_with_ddp=False)

    if args.load is not None:
        _ = load_checkpoint(model, None, None)

    assert len(model) == 1, "Above condition should have caught this"
    model = model[0]
    print("### text gen rank: {}, model: {}\n".format(torch.distributed.get_rank(), model))
    
    # print("### text gen rank: {}, get_all_ranks: {}\n".format(torch.distributed.get_rank(), mpu.get_all_ranks()))
    # print("### text gen rank: {}, get_data_parallel_group: {}\n".format(torch.distributed.get_rank(), torch.distributed.get_process_group_ranks(mpu.get_data_parallel_group())))
    # print("### text gen rank: {}, get_context_parallel_group: {}\n".format(torch.distributed.get_rank(), torch.distributed.get_process_group_ranks(mpu.get_context_parallel_group())))
    # print("### text gen rank: {}, get_expert_model_parallel_group: {}\n".format(torch.distributed.get_rank(), torch.distributed.get_process_group_ranks(mpu.get_expert_model_parallel_group())))
    # print("### text gen rank: {}, get_expert_tensor_and_model_parallel_group: {}\n".format(torch.distributed.get_rank(), torch.distributed.get_process_group_ranks(mpu.get_expert_tensor_and_model_parallel_group())))
    # print("### text gen rank: {}, get_expert_tensor_parallel_group: {}\n".format(torch.distributed.get_rank(), torch.distributed.get_process_group_ranks(mpu.get_expert_tensor_parallel_group())))
    # print("### text gen rank: {}, get_model_parallel_group: {}\n".format(torch.distributed.get_rank(), torch.distributed.get_process_group_ranks(mpu.get_model_parallel_group())))
    # print("### text gen rank: {}, get_expert_data_parallel_group: {}\n".format(torch.distributed.get_rank(), torch.distributed.get_process_group_ranks(mpu.get_expert_data_parallel_group())))
    # print("### text gen rank: {}, get_pipeline_model_parallel_group: {}\n".format(torch.distributed.get_rank(), torch.distributed.get_process_group_ranks(mpu.get_pipeline_model_parallel_group())))
    # print("### text gen rank: {}, get_tensor_model_parallel_group: {}\n".format(torch.distributed.get_rank(), torch.distributed.get_process_group_ranks(mpu.get_tensor_model_parallel_group())))

    print("### text gen rank: {}, model: {}\n".format(torch.distributed.get_rank(), model))

    
    input_files = glob.glob(os.path.join(args.test_data_dir, "**/*.json"), recursive=True) + glob.glob(os.path.join(args.test_data_dir, "**/*.jsonl"), recursive=True)
    print("### input files: {}\n".format(input_files))

    dp_size = len(torch.distributed.get_process_group_ranks(mpu.get_data_parallel_group()))
    print("### dp size: {}, ranks: {}".format(dp_size, torch.distributed.get_process_group_ranks(mpu.get_data_parallel_group())))
    all_total_q_cnt, all_total_r_cnt = 0, 0
    all_total_ratio_lst = []
    for input_file_name in input_files:
        data = []
        print("### rank: {} processing file: {}\n".format(torch.distributed.get_rank(), input_file_name))
        with open(input_file_name, 'r', encoding='utf-8') as f:
            for l in f.readlines():
                js = json.loads(l)
                choices = []
                answer_id = None
                for i, (kw, val) in enumerate(js["target_scores"].items()):
                    if val > 0:
                        answer_id = i
                    choices.append(kw)
                if answer_id is None:
                    raise ValueError("Invalid data `{}`".format(js))
                question = js['question']
                
                choice_style = "({})"

                sep_style = " "

                idx_style = "ABCD"

                # prompt_base = "Question:\n{question}\n\nOptions:\n{options}\n\nAnswer:\n"
                prompt_base = "题目：\n{question}\n\n选项：\n{options}\n\n答案：\n"

                options = []
                for i, choice in enumerate(choices):
                    options.append(choice_style.format(idx_style[i]) + sep_style + choice)

                prompt_base = prompt_base.format(question=js["question"], options="\n".join(options))

                true_answer = choice_style.format(idx_style[answer_id])
                prompts = []
                for i, choice in enumerate(choices):
                    fake_answer = choice_style.format(idx_style[i])
                    prompt = prompt_base + fake_answer
                    prompts.append(prompt)
                data.append({"input_prompts": prompts, "true_answer": true_answer, "true_answer_idx": answer_id})

        print("### rank: {} process file: {} succeed, len: {}\n".format(torch.distributed.get_rank(), input_file_name, len(data)))
        
        if len(data) % dp_size != 0:
            data = data + data[-(dp_size - (len(data) % dp_size)):]
        assert len(data) % dp_size == 0, "data len not match dp size."
        q_cnt, r_cnt = 0, 0
        for id, js in enumerate(data):
            if id % dp_size != int(torch.distributed.get_rank()) % dp_size:
                continue
            all_ppls = []
            for pompt in js["input_prompts"]:
                
                if mpu.is_pipeline_first_stage() and mpu.get_tensor_model_parallel_rank() == 0:
                    user_input = pompt
                    # print("### rank: {}, input_prompt: {}\n".format(torch.distributed.get_rank(), user_input))
                    try:
                        prompts_plus_generations, prompts_plus_generations_segments, \
                    output_log_probs, tokens, logprobs_topk, ppl_mean = generate_and_post_process(model, prompts=[user_input], tokens_to_generate=0, add_BOS=True, data_parallel=True, return_topk_logprobs=1)
                        # print("### Output rank: {}, prompts_plus_generations: {}, prompts_plus_generations_segments: {}, output_log_probs: {}, tokens: {}, logprobs_topk: {}, output_log_probs size: {}, pplmean: {}\n".format(torch.distributed.get_rank(), prompts_plus_generations, prompts_plus_generations_segments, output_log_probs, tokens, logprobs_topk, output_log_probs.size(), ppl_mean))
                        # print("### Output rank: {},  pplmean: {}\n".format(torch.distributed.get_rank(), ppl_mean))

                    except ValueError as ve:
                        pass
                else:
                    try:
                        generate_and_post_process(model, prompts=None, tokens_to_generate=0, data_parallel=True)
                    except ValueError as ve:
                        pass

        
                if mpu.is_pipeline_first_stage() and mpu.get_tensor_model_parallel_rank() == 0:
                    all_ppls.append(ppl_mean)

            if mpu.is_pipeline_first_stage() and mpu.get_tensor_model_parallel_rank() == 0:
                print("### rank:{}, all ppls : {}\n".format(torch.distributed.get_rank(), all_ppls))
                    # Convert all tensors in the list to float
                all_ppls_float = [ppl.item() for ppl in all_ppls]

                # Find the index of the minimum PPL
                min_ppl_index = all_ppls_float.index(min(all_ppls_float))

                print("### rank:{}, min ppl index: {}, true ans idx: {}\n".format(torch.distributed.get_rank(), min_ppl_index, js["true_answer_idx"]))

                q_cnt = q_cnt + 1
                if min_ppl_index == js["true_answer_idx"]:
                    r_cnt = r_cnt + 1
                
                print("### rank:{}, file : {}, q num: {}, right num: {}, ratio: {}\n".format(torch.distributed.get_rank(), input_file_name, q_cnt, r_cnt, float(r_cnt)/float(q_cnt)))
                
        if mpu.is_pipeline_first_stage() and mpu.get_tensor_model_parallel_rank() == 0:
            q_cnt_tensor = torch.tensor([q_cnt], dtype=torch.int64, device=torch.device('cuda'))
            r_cnt_tensor = torch.tensor([r_cnt], dtype=torch.int64, device=torch.device('cuda'))
            
            q_cnt_list = [torch.zeros_like(q_cnt_tensor) for _ in range(dp_size)]
            r_cnt_list = [torch.zeros_like(r_cnt_tensor) for _ in range(dp_size)]

            torch.distributed.all_gather(q_cnt_list, q_cnt_tensor, group=mpu.get_data_parallel_group())
            torch.distributed.all_gather(r_cnt_list, r_cnt_tensor, group=mpu.get_data_parallel_group())

        torch.distributed.barrier()


        if torch.distributed.get_rank() == 0:
            total_q_cnt = sum([q.item() for q in q_cnt_list])
            all_total_q_cnt = all_total_q_cnt + total_q_cnt
            total_r_cnt = sum([r.item() for r in r_cnt_list])
            all_total_r_cnt = all_total_r_cnt + total_r_cnt
            total_ratio = float(total_r_cnt) / float(total_q_cnt) if total_q_cnt > 0 else 0
            all_total_ratio_lst.append(total_ratio)
            print("### file: {}, Total q_cnt: {}, Total r_cnt: {}, Total ratio: {}\n".format(input_file_name, total_q_cnt, total_r_cnt, total_ratio))

            # result_file = os.path.join(args.result_dir, "mmlu_results_0527.jsonl")
            result_file = os.path.join(args.result_dir, "cmmlu_results_0527.jsonl")
            # result_file = os.path.join(args.result_dir, "ceval_results_0527.jsonl")

            with open(result_file, 'a') as f:
                result = {
                    "file_name": input_file_name,
                    "q_cnt": total_q_cnt,
                    "r_cnt": total_r_cnt,
                    "ratio": total_ratio
                }
                f.write(json.dumps(result, ensure_ascii=False) + "\n")

    


    # 在 rank 0 上计算总的 all total_q_cnt 和 all total_r_cnt
    if torch.distributed.get_rank() == 0:
        # result_file = os.path.join(args.result_dir, "mmlu_results_0527.jsonl")
        result_file = os.path.join(args.result_dir, "cmmlu_results_0527.jsonl")
        # result_file = os.path.join(args.result_dir, "ceval_results_0527.jsonl")

        with open(result_file, 'a') as f:
            result = {
                "total_q_cnt": all_total_q_cnt,
                "total_r_cnt": all_total_r_cnt,
                "total_ratio": float(all_total_r_cnt) / float(all_total_q_cnt),
                "total_ratio_avg": sum(all_total_ratio_lst) / float(len(all_total_ratio_lst))
            }
            f.write(json.dumps(result, ensure_ascii=False) + "\n")


        print("### rank:{}, file : {}, total q num: {}, total right num: {}, total ratio: {}\n".format(torch.distributed.get_rank(), input_file_name, all_total_q_cnt, all_total_r_cnt, float(all_total_q_cnt)/float(all_total_r_cnt)))


    # if torch.distributed.get_rank() == 0:
    #     result_file = os.path.join(args.result_dir, "mmlu_results_0520_ckpt2000.jsonl")
    #     # result_file = os.path.join(args.result_dir, "cmmlu_results_0521.jsonl")
    #     # result_file = os.path.join(args.result_dir, "ceval_results_0521_ckpt2000.jsonl")
    #     with open(result_file, 'a') as f:
    #         total_result = {
    #             "total_q_cnt": total_q_cnt,
    #             "total_r_cnt": total_r_cnt,
    #             "total_ratio": float(total_r_cnt) / float(total_q_cnt)
    #         }
    #         f.write(json.dumps(total_result, ensure_ascii=False) + "\n")

    # else:
    #     input_files = []
    # if mpu.is_pipeline_first_stage() and mpu.get_tensor_model_parallel_rank() == 0:
    #     server = MegatronServer(model)
    #     # server.run("0.0.0.0",port=args.port)
    #     server.run("0.0.0.0",port=9980)
    # forward_backward_func = get_forward_backward_func()
    # loss_dicts = forward_backward_func(
    #             forward_step_func=forward_step_func,
    #             data_iterator=data_iterator,
    #             model=model,
    #             num_microbatches=eval_num_microbatches,
    #             seq_length=args.seq_length,
    #             micro_batch_size=args.micro_batch_size,
    #             decoder_seq_length=args.decoder_seq_length,
    #             forward_only=True)
    # if mpu.is_pipeline_first_stage():
    #     tokenizer =
    # 
    ### 直接输出测试 
    # while True:
    #     # choice = torch.tensor(0, dtype=torch.long, device='cuda')
    #     # torch.distributed.broadcast(choice, 0,)
    #     if mpu.is_pipeline_first_stage() and mpu.get_tensor_model_parallel_rank() == 0:
    #         #and torch.distributed.get_rank()==0
    #         user_input = input("[Input]: ")
        
    #         try:
    #             prompts_plus_generations, prompts_plus_generations_segments, \
    #         output_log_probs, tokens, _ = generate_and_post_process(model, prompts=[user_input], temperature=0.9, top_p_sampling=0.7, tokens_to_generate=5, add_BOS=False, data_parallel=True)
    #             print("### Output rank: {}, prompts_plus_generations: {}, prompts_plus_generations_segments: {}, output_log_probs: {}, tokens: {}".format(torch.distributed.get_rank(), prompts_plus_generations, prompts_plus_generations_segments, output_log_probs, tokens))
    #         except ValueError as ve:
    #             pass
    #     else:
    #         try:
    #             generate_and_post_process(model, prompts=None, temperature=0.9, top_p_sampling=0.7, tokens_to_generate=5, data_parallel=True)
    #         except ValueError as ve:
    #             pass
    ### mmlu、cmmlu、ceval ppl 选择选项测试
    
    # while True:
    #     # choice = torch.tensor(0, dtype=torch.long, device='cuda')
    #     # torch.distributed.broadcast(choice, 0,)
    #     if mpu.is_pipeline_first_stage() and mpu.get_tensor_model_parallel_rank() == 0:
    #         #and torch.distributed.get_rank()==0
    #         user_input = input("[Input]: ")
        
    #         try:
    #             prompts_plus_generations, prompts_plus_generations_segments, \
    #         output_log_probs, tokens, logprobs_topk, ppl_mean = generate_and_post_process(model, prompts=[user_input], tokens_to_generate=0, add_BOS=True, data_parallel=True, return_topk_logprobs=1)
    #             print("### Output rank: {}, prompts_plus_generations: {}, prompts_plus_generations_segments: {}, output_log_probs: {}, tokens: {}, logprobs_topk: {}, output_log_probs size: {}, pplmean: {}\n".format(torch.distributed.get_rank(), prompts_plus_generations, prompts_plus_generations_segments, output_log_probs, tokens, logprobs_topk, output_log_probs.size(), ppl_mean))
    #         except ValueError as ve:
    #             pass
    #     else:
    #         try:
    #             generate_and_post_process(model, prompts=None, tokens_to_generate=0, data_parallel=True)
    #         except ValueError as ve:
    #             pass



    # if choice.item() == 0:
    #             try:
    #                 generate_and_post_process(model, prompts=[user_input], top_k_sampling=20, top_p_sampling=0.7, tokens_to_generate=10, add_BOS=True)
    #             except ValueError as ve:
    #                 pass
    #         elif choice.item() == 1:
    #             try:
    #                 beam_search_and_post_process(model, prompts=user_input, stop_token=151645,)
    #             except ValueError as ve:
    #                 pass
    #     else:
    #         if choice.item() == 0:
    #             try:
    #                 generate_and_post_process(model, top_k_sampling=20, top_p_sampling=0.7,)
    #             except ValueError as ve:
    #                 pass
    #         elif choice.item() == 1:
    #             try:
    #                 beam_search_and_post_process(model, stop_token=151645,)
    #             except ValueError as ve:
    #                 pass