import torch
import transformer_engine
import transformer_engine_torch as tex
from transformer_engine_torch import FP8TensorMeta
from transformer_engine_torch import DType
try:
    from transformer_engine.pytorch.float8_tensor import Float8Tensor

    HAVE_TE_FLOAT8TENSOR = True
except (ImportError, ModuleNotFoundError):
    # Float8Tensor not found
    pass
import msamp_arithmetic

param = torch.zeros([2,2], dtype=torch.uint8).cuda()
scale_factor = 0.5

meta = FP8TensorMeta()
meta.scale = torch.ones(1, dtype=torch.float32, device="cuda")
meta.scale_inv = torch.ones(1, dtype=torch.float32, device="cuda")
meta.amax_history = torch.zeros(1, 1, dtype=torch.float32, device="cuda")
param_fp8 = Float8Tensor(
    dtype=torch.bfloat16,
    data=param,
    fp8_meta=meta,
    fp8_meta_index=1,
    fp8_meta_forward=False,
    fp8_dtype=tex.DType.kFloat8E4M3,
    fp8_scale_inv=torch.full([1], 1)
)
param_fp8._scale_inv = meta.scale_inv
print("test Float8Tensor")
print(param_fp8)
print(param_fp8._data)
print(param_fp8.dequantize())
print()

num1 = torch.randn([2,2], dtype=torch.bfloat16).cuda()
num1_fp8 = Float8Tensor.to_float8(num1)
print("test Float8Tensor.to_float8")
print(num1)
print(num1.data_ptr)
print(num1_fp8)
print(num1_fp8._data)
print(num1_fp8._data.data_ptr)
print()

msamp_arithmetic.add_to_fp8(
    param_fp8._data, 
    param_fp8._fp8_meta.scale, 
    param_fp8._fp8_meta.scale_inv, 
    param_fp8._fp8_meta.amax_history[0], 
    num1, 
    param_fp8._fp8_dtype == DType.kFloat8E4M3
)
param_fp8._scale_inv = param_fp8._fp8_meta.scale_inv
print("test msamp_arithmetic.add_to_fp8")
print(param_fp8)
print(param_fp8._data)
print(param_fp8._fp8_meta.scale)
print(param_fp8._fp8_meta.scale_inv)
print(param_fp8._fp8_meta.amax_history[0])
print()

print("test fp8tensor add")
num2_fp8 = num1_fp8 + num1_fp8
print(num1_fp8)
print(num1_fp8._data)
print(num2_fp8)
print()