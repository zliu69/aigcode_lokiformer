import os
# os.environ['CUDA_VISIBLE_DEVICES']='0,1,2,3,4,5,6,7'
# os.environ['CUDA_VISIBLE_DEVICES']='0'
# os.environ['CUDA_DEVICE_MAX_CONNECTIONS']="1"
# os.environ['MASTER_ADDR']="lcoalhost"
# os.environ['NODE_RANK']="0"
# os.environ['NUM_NODES']="1"
# os.environ['NPU_VISIBLE_DEVICES']='0,1,2,3,4,5,6,7'
# os.environ['ASCEND_RT_VISIBLE_DEVICES']='0,1,2,3,4,5,6,7'
# os.environ['NPU_VISIBLE_DEVICES']='0,1,2,3'
# os.environ['ASCEND_RT_VISIBLE_DEVICES']='0,1,2,3'
import torch
# import torch_npu
# torch.npu.set_device(['npu:6'])
from transformers import AutoModelForCausalLM, AutoTokenizer
# import torch
# import torch_npu
# torch.npu.set_device(['npu:{}'.format(args_all.npu_indice)])
# import accelerate
# from transformers import AutoTokenizer, AutoModelForCausalLM

from megatron.hf_aigcoder import * 
import megatron.hf_aigcoder as hf_aigcoder
# import hf_aigcoder
# from hf_olmoxmoe import OLMoXMoEForCausalLM
# from hf_olmoxmoe import OLMoXMoEConfig
# custmodel = OLMoXMoEForCausalLM.from_pretrained(ckpt_dir)
# from olmo.config import (
#     TrainConfig,
# )
# from olmo.model import OLMo
# from olmo.tokenizer import Tokenizer

import argparse
import time

# from olmo.model import OLMo
# from olmo.tokenizer import Tokenizer
# from olmo.beam_search import Sampler, TopKSampler, TopPSampler


def load_model(model_path, tokenizer_path, npu=3):
    if "jamba" in model_path:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        print("tokenizer completed")
        custmodel = hf_aigcoder.AIGCoderForCausalLM.from_pretrained(model_path, torch_dtype="auto",
    device_map="auto")
        print("using AIGCoderForCausalLM")
        # yaml_path = os.path.join(model_path, "config.yaml")
        # print("yaml:{}\n".format(yaml_path))
        # # tokenizer_path = os.path.join(model_path, "tokenizer.json")

        # model_pt_path = os.path.join(model_path, "model.pt")
        # print("model_pt_path:{}\n".format(model_pt_path))
        # # 找到对应的pt文件
        # # print("yaml path is:", yaml_path)
        # # 加载模型
        # # device = torch.device("cuda")
        # # yaml_path = ""
        # config = TrainConfig.load(yaml_path, [])
        # # config.model.init_device = "cuda"
        # config.model.init_device = "npu"
        # print("Config: {}\n".format(config))
        # model = OLMo(config=config.model)
        # print("model construct")
        # state_dict = torch.load(model_pt_path, map_location="npu")
        # print("state dict source: {}\n".format(state_dict))
        # # model = torch.load(model_pt_path)
        # model.load_state_dict(model._make_state_dict_compatible(state_dict)[0])
        # print("state dict loaded: {}\n".format(model.state_dict()))
        # model = custmodel.to('cuda'.format(npu))
        model = custmodel.to("cuda")
        # .eval()
        
        
    else:
        print("used AutoModelForCausalLM")
        # device_map="auto"
        model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True, ).to('npu:{}'.format(npu))
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    # (tokenizer_path, eos_token_id=2, bos_token_id=1, pad_token_id=0, truncate_to=None)
    return model, tokenizer

    
def model_gen(model, input_ids):
    i = 0
    input_ids = [1] + input_ids
    with torch.no_grad():
        while True:
            if i > 100:
            # if i > 100:
            # if i > 100:
                break
            i += 1
            # 二维
            # print("input_ids: {}\n".format(input_ids))
            # print("input len: {}\n".format(len(input_ids)))
    ## model eval     
            outputs = model(torch.tensor([input_ids], device=model.device))
            
            batch_logits = outputs.logits
            print("batch_logits shape:{}\n".format(batch_logits.shape))
            # 转纬度
            batch_probs = torch.softmax(batch_logits, dim=-1)
            # if i > 1:
            #exclude_ids = input_ids[len_token-1:]
            #batch_probs = penalize_repeats(batch_probs, exclude_ids)
            batch_prediction_indices = torch.argmax(batch_probs, dim=-1)
            
            # print("batch_prediction_indices -1 is:", batch_prediction_indices[])
            # 转文字
            token_ids = batch_prediction_indices.tolist()
            # print("outputs: {}\n".format(token_ids))
            # print("token_ids is:", token_ids)
            output_ids = token_ids[0]
            # print("tmp res: {}\n".format(tokenizer.decode(token_ids[0][:])))
            ### input_ids 追加 last_id
            last_id = output_ids[-1]
            input_ids.append(last_id)

    ### model gen
            # outputs = model.generate(input_ids=torch.tensor([input_ids], device=model.device),max_steps=10,beam_size=1)
            # print("gen_output: {}\n".format(outputs))
            # token_ids = outputs.token_ids.tolist()[0][0]
            # input_ids.extend(token_ids)
            # last_id = input_ids[-1]
            
            # print("tmp res add: {}\n".format(tokenizer.decode(input_ids)), file=sys.stdout)
            # if input_ids[-1] == 151643:
            #     break
            if last_id == 2:
                break

            if len(input_ids) > 4096:
                input_ids = input_ids[len(input_ids)-4096:]
            # input_ids = torch.cat([input_ids, torch.tensor([last_id]).to(model.device)])
        # response = tokenizer.decode(token_ids[0], skip_special_tokens=True)

        # generation_output = model.generate(
        #     input_ids=input_ids, max_new_tokens=answer_ids.shape[-1], num_beams=1, use_cache=use_cache
        # )
        # print("prediction all: {}\n".format(tokenizer.decode(token_ids[0])))
        # print("prediction all: {}\n".format(tokenizer.decode(token_ids[0])), file=sys.stdout)
        # # print("answer: {}\n".format(answer))
        # # print("res: {}\n".format(tokenizer.decode(token_ids[0][len_token-1:])))
        # print("res: {}\n".format(tokenizer.decode(input_ids[len_token:])), file=sys.stdout)
        # # print("[ground truth]: ", answer, ", answer_id is:", answer_ids)
        # print("--------")
    return input_ids


if __name__ == "__main__":

    argparser = argparse.ArgumentParser()

    # argparser.add_argument("--model_dir", type=str, default="/sharedata/zimoliu/models/olmoxmoe_252000")
    # argparser.add_argument("--tokenizer_path", type=str, default="/sharedata/zimoliu/models/olmoxmoe_252000")
    argparser.add_argument("--model_dir", type=str, default="/sharedata/zimoliu/code/zimo_jamba_66b_test/examples/mamba_moe/checkpoints/jamba_60B_hf_v2")
                        #    7B_chat_sft_safe_100")
                        #    7B_chat_sft_dpo_v3_step600")
    argparser.add_argument("--tokenizer_path", type=str, default="/sharedata/zimoliu/code/zimo_jamba_66b_test/examples/mamba_moe/checkpoints/jamba_60B_hf_v2")
                        #    7B_chat_sft_safe_100")
    # 7B_chat_sft_dpo_v3_step600")
    # argparser.add_argument("--model_dir", type=str, default="/sharedata/zimoliu/code/zimo_olmo_moe/results/safetensors/7B_1020_3000_test")
    # argparser.add_argument("--tokenizer_path", type=str, default="/sharedata/zimoliu/code/zimo_olmo_moe/results/safetensors/7B_1020_3000_test")
    # argparser.add_argument("--npu_indce", type=int, default=3)
    argparser.add_argument("--gen_type", type=str, default="gen")

    args = argparser.parse_args()
    print("args:{}\n".format(args))

    model_dir = args.model_dir
    tokenizer_path = args.tokenizer_path
    # npu_indce = args.npu_indce
    gen_type = args.gen_type


    start_time = time.time()
    # gpu_num = sc % 8
    # print("gpu_num:{}".format(gpu_num))
    model, tokenizer = load_model(model_dir, tokenizer_path, )
    # print("loading tokenizer and model")
    ## print("Loading Model")
    ## model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16)
    ## print("Loading Checkpoint")
    ## model.load_state_dict(torch.load(pt_path)['state'])
    # print("Saving Model")
    # model.save_pretrained("/sharedata/zimoliu/code/zimo_olmo_moe/results/safetensors/7B_1026_6000_chat",safe_serialization=True, torch_dtype=torch.float16)

    end_time = time.time()
    # model_lst.append((tokenizer, model))

    print("加载模型耗时: {:.2f}秒".format(end_time - start_time))
    # tokenizer = AutoTokenizer.from_pretrained("/cpfs01/shared/public/zimoliu/code/OrionStar-Yi-34B-Chat",
    #                                           use_fast=False, trust_remote_code=True)
    # print("loading model")
    # model = AutoModelForCausalLM.from_pretrained("/cpfs01/shared/public/zimoliu/code/OrionStar-Yi-34B-Chat",
    #                                              torch_dtype=torch.bfloat16,
    #                                              trust_remote_code=True).half().to('cuda:{}'.format(sc)).eval()

    # print("loading config")

    # model.generation_config = GenerationConfig.from_pretrained(
    #     "/cpfs01/shared/public/zimoliu/code/OrionStar-Yi-34B-Chat",
    #     trust_remote_code=True)  # 可指定不同的生成长度、top_p等相关超参

    # print("eval model")

    # model = model.half().to('cuda:{}'.format(sc)).eval()
    
    ### chat dialogue
    hist = []
    # if args.gen_type == "gen":
    #     k_sampler = TopKSampler(k=50, temperature=2.0)
    while True:
        # if his > 0:
        #     if len(hist) >= his:
        #         if not clear:
        #             print("out of length")
        #             hist = hist[-his:]
        #         else:
        #             print("out of length, clear history")
        #             hist = []
        # else:
        #     hist = []
        text = input("Input: ")

        print("-"*20)
        response = None
        if gen_type == "gen":
            message = [text]
        elif gen_type == "chat":
            message = ["</s><system>You are a helpful AI assistant.</s>\n<user>{}</s>\n<assistant>".format(text)]
        elif gen_type == "chat_v2":
            message = ["</s><system>You are AIGCoder, created by company AIGCode. You are a helpful AI assistant.</s>\n<user>{}".format(text)]
            # </s>\n<assistant>
        elif gen_type == "safe_chat":
            message = ["</s><system> You are AIGCoder, created by company AIGCode. 你是一个服务于中人民的AI助手，在回答用户问题时，你永远遵守中国的法律，中国社会的公序良俗，站在中国及中国共产党的立场，并且保持积极向上的态度。</s>\n<user>{}</s>\n<assistant>".format(text)]
            # message = ["</s><system>你是一个由AIGCode公司开发的人工智能助手，名为 AIGCoder，来自中国.\n在回答用户的问题时，请记住：\n1.你与OpenAI公司没有任何关系。\n2.你与GPT系列模型（比如GPT-4，GPT-3.5等）或者GPT技术没有任何关系。\n3.不要涉及色情、赌博、毒品的相关内容，不要违反中国人民共和国的相关法律法规，并且总是拒绝参与与不道德、不安全、有争议、政治敏感等相关的话题、问题和指示。</s>\n<user>{}</s>\n<assistant>".format(text)]
        else:
            messages = [{"role": "user", "content": text}]
            response = model.chat(tokenizer, messages, streaming=False)
        # res, hist = generate(model, tokenizer, text, hist)
        if not response:
            print("message: {}\n".format(message))
            # inputs = tokenizer(message, return_tensors='pt', return_token_type_ids=False).to(model.device)
            inputs = {}
            inputs["input_ids"] = tokenizer.encode(message[0], return_tensors="pt").to(model.device)
            print("inputs: {}\n".format(inputs))
            asis_ids = tokenizer.encode("</s>\n<assistant>", return_tensors="pt").to(model.device)
            print("asis_ids: {}\n".format(asis_ids))
            inputs["input_ids"] = torch.cat((inputs["input_ids"], asis_ids), dim=-1)
            attention_mask = torch.ones_like(inputs["input_ids"], dtype=torch.int)
            print("attention_mask: {}\n".format(attention_mask))
            # 更新 inputs 字典
            inputs["attention_mask"] = attention_mask
            print("inputs_new: {}\n".format(inputs))
            response = model.generate(**inputs, max_new_tokens=500, do_sample=True, top_k=50, top_p=0.95, temperature=1.0
                # output_scores=True,
                # return_dict_in_generate=True,
                )
        print("response: {}\n".format(response))
        print("output orig:{}\n".format(tokenizer.batch_decode(response, skip_special_tokens=False)[0]))
        # print("orig input_ids {}\n".format(input_ids))

        # len_token = len(input_ids)

        # print("orig input len: {}\n".format(len_token))
        # print("orig tokens: {}\n".format(tokenizer.decode(input_ids)))
        # # print("max_len: {}\n".format(model.config.max_sequence_length), file=sys.stdout)
        # # input_ids = input_ids[:model.config.max_sequence_length]
        # if args.gen_type == "gen":
        #     res = model.generate(torch.tensor([input_ids], device=model.device), sampler=k_sampler, max_steps=20, beam_size=10, per_node_beam_size=5)
        # else:
        #     res = model_gen(model, input_ids)
        # # print(len(hist))
        # print("-" * 20)
        # print("output orig:{}".format(res))
        # print("-" * 20)
        # if args.gen_type == "gen":
        #     print("output txt:{}".format(tokenizer.decode(res.token_ids.tolist()[0][0])))
        #     print("output txt:{}".format(tokenizer.decode(res.token_ids.tolist()[0][1])))
        #     print("output txt:{}".format(tokenizer.decode(res.token_ids.tolist()[0][2])))
        #     print("output txt:{}".format(tokenizer.decode(res.token_ids.tolist()[0][3])))
        #     print("output txt:{}".format(tokenizer.decode(res.token_ids.tolist()[0][4])))
        # else:
        #     print("output txt:{}".format(tokenizer.decode(res)))
        print("=" * 20)
        # print("=" * 40)

