import torch
import transformer_engine

import transformer_engine.pytorch.cpp_extensions as texcpp
import transformer_engine_torch as tex
from transformer_engine.pytorch.constants import TE_DType

def cast_to_fp8(inp, scale=1.0, fp8_type=tex.DType.kFloat8E4M3):
    # fp8_type = tex.DType.kFloat8E4M3 if fp8_format == "e4m3" else tex.DType.kFloat8E5M2
    # input_type = TE_DType[inp.dtype]
    meta = tex.FP8TensorMeta()
    meta.scale = torch.ones(1, dtype=torch.float32, device="cuda") * scale
    meta.scale_inv = torch.ones(1, dtype=torch.float32, device="cuda") / scale
    meta.amax_history = torch.zeros(1, 1, dtype=torch.float32, device="cuda")
    ret = texcpp.cast_to_fp8(inp, meta, tex.FP8FwdTensors.GEMM1_INPUT, fp8_type)
    return ret

def cast_from_fp8(inp, scale=1.0, fp8_type=tex.DType.kFloat8E4M3, float_format=torch.bfloat16):
    # fp8_type = tex.DType.kFloat8E4M3 if fp8_format == "e4m3" else tex.DType.kFloat8E5M2
    input_type = TE_DType[float_format]
    meta = tex.FP8TensorMeta()
    meta.scale = torch.ones(1, dtype=torch.float32, device="cuda") * scale
    meta.scale_inv = torch.ones(1, dtype=torch.float32, device="cuda") / scale
    meta.amax_history = torch.zeros(1, 1, dtype=torch.float32, device="cuda")
    ret = texcpp.cast_from_fp8(inp, meta, tex.FP8FwdTensors.GEMM1_INPUT, fp8_type, input_type)
    return ret

inp = torch.randn([8,2], dtype=torch.bfloat16).cuda()
ret = cast_to_fp8(inp)
print(inp)
print(ret)
inp_revert = cast_from_fp8(ret)
print(inp_revert)