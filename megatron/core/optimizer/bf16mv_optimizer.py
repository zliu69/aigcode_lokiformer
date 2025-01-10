import torch
from torch.optim import AdamW, Optimizer
from torch.optim.adamw import Tensor, _get_scalar_dtype, _device_dtype_check_for_fused, adamw
from typing import cast, List, Optional, Tuple, Union

import triton
import triton.language as tl
import time

@triton.jit
def _single_tensor_apply_adam(P, G, M, V,
                            lr, beta1, beta2, weight_decay, eps,
                            beta1t, beta2t,
                            N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    offset = pid * BLOCK_SIZE + cols
    mask = offset < N

    p = tl.load(P+offset, mask=mask).to(tl.float32)
    g = tl.load(G+offset, mask=mask).to(tl.float32)
    m = tl.load(M+offset, mask=mask).to(tl.float32)
    v = tl.load(V+offset, mask=mask).to(tl.float32)
    beta1t = tl.load(beta1t).to(tl.float32)
    beta2t = tl.load(beta2t).to(tl.float32)

    p *= (1-lr*weight_decay)
    m = m*beta1 + (1-beta1)*g
    v = v*beta2 + (1-beta2)*g*g
    tl.store(M+offset, m, mask=mask)
    tl.store(V+offset, v, mask=mask)

    m = m / (1 - beta1t)
    v = v / (1 - beta2t)

    p = p - lr * m / (tl.sqrt(v) + eps)
    tl.store(P+offset, p, mask=mask)

# don‘t use it in training, the tuning will change the params, please do it in test
# @triton.autotune(
#     configs = [
#         triton.Config(
#             {
#                 'BLOCK_SIZE': 2048,
#                 'NUM_SM': num_sm,
#             },
#             num_stages=1,
#             num_warps=4,
#         )
#         for num_sm in [96, 128, 160, 256, 512]
#     ],
#     key=['N'],
# )    
@triton.jit
def _group_tensor_apply_adam(P,
                            G,
                            M,
                            V,
                            NUMELS,
                            lr, beta1, beta2, weight_decay, eps,
                            beta1t, beta2t, bf16_p:tl.constexpr, bf16_mv:tl.constexpr, bf16_g: tl.constexpr,
                            N, BLOCK_SIZE:tl.constexpr,
                            NUM_SM:tl.constexpr=512):
    tile_idx = tl.program_id(0)


    p_dtype = tl.bfloat16 if bf16_p == 1 else tl.float32
    g_dtype = tl.bfloat16 if bf16_g == 1 else tl.float32   
    mv_dtype = tl.bfloat16 if bf16_mv == 1 else tl.float32

    last_problem_end = 0
    for n in range(N):
        numels = tl.load(NUMELS+n)
        num_tiles = tl.cdiv(numels, BLOCK_SIZE)
        if (tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles):
            p_ptr = tl.load(P+n).to(tl.pointer_type(p_dtype))
            g_ptr = tl.load(G+n).to(tl.pointer_type(g_dtype))
            m_ptr = tl.load(M+n).to(tl.pointer_type(mv_dtype))
            v_ptr = tl.load(V+n).to(tl.pointer_type(mv_dtype))
            cols = tl.arange(0,BLOCK_SIZE)
            while (tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles):

                offset = (tile_idx - last_problem_end)*BLOCK_SIZE + cols
                mask = offset < numels

                p = tl.load(p_ptr+offset, mask=mask).to(tl.float32)
                g = tl.load(g_ptr+offset, mask=mask).to(tl.float32)
                m = tl.load(m_ptr+offset, mask=mask).to(tl.float32)
                v = tl.load(v_ptr+offset, mask=mask).to(tl.float32)

                p *= (1-lr*weight_decay)
                m = m*beta1 + (1-beta1)*g
                v = v*beta2 + (1-beta2)*g*g
                tl.store(m_ptr+offset, m, mask=mask)
                tl.store(v_ptr+offset, v, mask=mask)

                m = m / (1 - beta1t)
                v = v / (1 - beta2t)

                p = p - lr * m / (tl.sqrt(v) + eps)
                tl.store(p_ptr+offset, p, mask=mask)

                tile_idx += NUM_SM

        last_problem_end = last_problem_end + num_tiles

    
@torch.no_grad
def triton_adam_no_group(params, 
                grads, 
                exp_avgs, 
                exp_avg_sqs, 
                state_steps, 
                lr, 
                beta1, 
                beta2, 
                weight_decay, 
                eps, 
                ):
    for idx in range(len(params)):
        t = state_steps[idx]
        t += 1
        N = params[idx].numel()
        if N <= 8192:
            BLOCK_SIZE = 128
        else:
            BLOCK_SIZE = 512
        # print(beta1**t)
        _single_tensor_apply_adam[(triton.cdiv(N, BLOCK_SIZE), )](params[idx], 
                                    grads[idx],
                                    exp_avgs[idx],
                                    exp_avg_sqs[idx],
                                    lr, beta1, beta2, weight_decay, eps,
                                    beta1**t, beta2**t, 
                                    N, BLOCK_SIZE)

@torch.no_grad
def triton_adam_group(params, 
                grads, 
                exp_avgs, 
                exp_avg_sqs, 
                numels, 
                lr, 
                beta1, 
                beta2, 
                weight_decay, 
                eps, 
                beta1t,
                beta2t,
                bf16_p,
                bf16_mv,
                bf16_g,
                ):

    N = len(params)
    BLOCK_SIZE = 2048
    grid = lambda meta: (meta['NUM_SM'], )
    with torch.cuda.device(params.device):
        _group_tensor_apply_adam[grid](params,
                                    grads,
                                    exp_avgs,
                                    exp_avg_sqs,
                                    numels,
                                    lr, beta1, beta2, weight_decay, eps,
                                    beta1t, beta2t, int(bf16_p), int(bf16_mv), int(bf16_g),
                                    N, BLOCK_SIZE, num_warps=4, num_stages=1)

class TritonAdamW(Optimizer):
    def __init__(
        self,
        params,
        lr: Union[float, Tensor] = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        bf16_mv=True,
        use_decouple_grad=False,
        **kwargs,
    ):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

        self.bf16_mv = bf16_mv
        self.use_decouple_grad = use_decouple_grad

        self.finish_custom_init = False
    
    def custom_init(self):
        torch.cuda.empty_cache()

        self.p_ptrs_groups = []
        self.m_ptrs_groups = []
        self.v_ptrs_groups = []
        self.numels_groups = []

        for group in self.param_groups:
            p_ptrs = []
            m_ptrs = []
            v_ptrs = []
            numels = []
            # steps = []
            for p in group['params']:
                assert p.is_contiguous()
                if not self.use_decouple_grad and not p.requires_grad:
                    continue
                state = self.state[p]
                # Exponential moving average of gradient  values
                if state.get("exp_avg", None) is None:
                    state["exp_avg"] = torch.zeros_like(p, dtype=torch.bfloat16 if self.bf16_mv else torch.float32)
                
                # Exponential moving average of squared gradient values
                if state.get("exp_avg_sq", None) is None:
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.bfloat16  if self.bf16_mv else torch.float32)

                if self.bf16_mv:
                    state["exp_avg"] = state["exp_avg"].to(torch.bfloat16)
                    state["exp_avg_sq"] = state["exp_avg_sq"].to(torch.bfloat16)
                    assert state["exp_avg"].dtype == torch.bfloat16
                    assert state["exp_avg_sq"].dtype == torch.bfloat16
                assert state["exp_avg"].is_contiguous()
                assert state["exp_avg_sq"].is_contiguous()

                # state['step'] = torch.tensor(0.0, dtype=torch.int32)
                p_ptrs.append(p.data_ptr())
                m_ptrs.append(state["exp_avg"].data_ptr())
                v_ptrs.append(state["exp_avg_sq"].data_ptr())
                numels.append(p.numel())
            if group.get('step', None) is None:
                group['step'] = 0
            
            if p_ptrs:
                self.p_ptrs_groups.append(torch.tensor(p_ptrs, dtype=torch.int64).to(p.device))
                self.m_ptrs_groups.append(torch.tensor(m_ptrs, dtype=torch.int64).to(p.device))
                self.v_ptrs_groups.append(torch.tensor(v_ptrs, dtype=torch.int64).to(p.device))
                self.numels_groups.append(torch.tensor(numels, dtype=torch.int32).to(p.device))
        self.bf16_param = p.dtype == torch.bfloat16
        self.finish_custom_init = True
        torch.cuda.empty_cache()
        print(f'finish_custom_init, p_bf16: {self.bf16_param}')
        
    def step(self, *args):
        
        if not self.finish_custom_init:
            self.custom_init()
        self._cuda_graph_capture_health_check()

        for idx, group in enumerate(self.param_groups):
            group['step'] += 1
            t = group['step']
            if idx>= len(self.p_ptrs_groups):
                continue
            beta1, beta2 = cast(Tuple[float, float], group["betas"])
            beta1t = beta1 ** t
            beta2t = beta2 ** t

            p_ptrs = self.p_ptrs_groups[idx]
            m_ptrs = self.m_ptrs_groups[idx]
            v_ptrs = self.v_ptrs_groups[idx]
            numels = self.numels_groups[idx]

            if hasattr(group['params'][0], 'decoupled_grad'):
                g_ptrs = torch.tensor([p.decoupled_grad.data_ptr() for p in group['params'] if (p.requires_grad or self.use_decouple_grad)], dtype=torch.int64).to(p_ptrs.device)
                bf16_grad = group['params'][0].decoupled_grad.dtype == torch.bfloat16
            else:
                g_ptrs = torch.tensor([p.grad.data_ptr() for p in group['params'] if p.requires_grad], dtype=torch.int64).to(p_ptrs.device)
                bf16_grad = group['params'][0].grad.dtype == torch.bfloat16
            # assert bf16_grad
            triton_adam_group(p_ptrs, 
                g_ptrs, 
                m_ptrs, 
                v_ptrs, 
                numels, 
                lr=group["lr"], 
                beta1=beta1, 
                beta2=beta2, 
                weight_decay=group['weight_decay'], 
                eps=group['eps'], 
                beta1t=beta1t,
                beta2t=beta2t,
                bf16_p=self.bf16_param,
                bf16_mv=self.bf16_mv,
                bf16_g=bf16_grad,
                )
            



# unuselful code
@triton.jit
def _single_tensor_apply_adam1(P, G, M, V,
                            lr, beta1, beta2, weight_decay, eps,
                            beta1t, beta2t,
                            N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    offset = pid * BLOCK_SIZE + cols
    mask = offset < N

    p = tl.load(P+offset, mask=mask).to(tl.float32)
    g = tl.load(G+offset, mask=mask).to(tl.float32)
    m = tl.load(M+offset, mask=mask).to(tl.float32)
    v = tl.load(V+offset, mask=mask).to(tl.float32)
    beta1t = tl.load(beta1t).to(tl.float32)
    beta2t = tl.load(beta2t).to(tl.float32)

    p *= (1-lr*weight_decay)
    m = m*beta1 + (1-beta1)*g
    v = v*beta2 + (1-beta2)*g*g
    tl.store(M+offset, m, mask=mask)
    tl.store(V+offset, v, mask=mask)

    m = m / (1 - beta1t)
    v = v / (1 - beta2t)

    p = p - lr * m / (tl.sqrt(v) + eps)
    tl.store(P+offset, p, mask=mask)

@triton.jit
def _group_tensor_apply_adam1(P,
                            G,
                            M,
                            V,
                            NUMELS,
                            lr, beta1, beta2, weight_decay, eps,
                            Beta1t, Beta2t, 
                            N, BLOCK_SIZE:tl.constexpr,
                            NUM_SM:tl.constexpr=108):
    tile_idx = tl.program_id(0)
    last_problem_end = 0
    for n in range(N):
        numels = tl.load(NUMELS+n)
        num_tiles = tl.cdiv(numels, BLOCK_SIZE)
        if (tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles):
            p_ptr = tl.load(P+n).to(tl.pointer_type(tl.float32))
            g_ptr = tl.load(G+n).to(tl.pointer_type(tl.float32))
            m_ptr = tl.load(M+n).to(tl.pointer_type(tl.float32))
            v_ptr = tl.load(V+n).to(tl.pointer_type(tl.float32))
            beta1t = tl.load(Beta1t)
            beta2t = tl.load(Beta2t)
            cols = tl.arange(0,BLOCK_SIZE)
            while (tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles):
                # p_ptr = tl.load(P+n).to(tl.pointer_type(tl.float32))
                # g_ptr = tl.load(G+n).to(tl.pointer_type(tl.float32))
                # m_ptr = tl.load(M+n).to(tl.pointer_type(tl.float32))
                # v_ptr = tl.load(V+n).to(tl.pointer_type(tl.float32))
                # cols = tl.arange(0,BLOCK_SIZE)
                offset = (tile_idx - last_problem_end)*BLOCK_SIZE + cols
                mask = offset < numels

                p = tl.load(p_ptr+offset, mask=mask).to(tl.float32)
                g = tl.load(g_ptr+offset, mask=mask).to(tl.float32)
                m = tl.load(m_ptr+offset, mask=mask).to(tl.float32)
                v = tl.load(v_ptr+offset, mask=mask).to(tl.float32)

                p *= (1-lr*weight_decay)
                m = m*beta1 + (1-beta1)*g
                v = v*beta2 + (1-beta2)*g*g
                tl.store(m_ptr+offset, m, mask=mask)
                tl.store(v_ptr+offset, v, mask=mask)

                m = m / (1 - beta1t)
                v = v / (1 - beta2t)

                p = p - lr * m / (tl.sqrt(v) + eps)
                tl.store(p_ptr+offset, p, mask=mask)

                tile_idx += NUM_SM

        last_problem_end = last_problem_end + num_tiles

    
@torch.no_grad
def triton_adam(params, 
                grads, 
                exp_avgs, 
                exp_avg_sqs, 
                state_steps, 
                lr, 
                beta1, 
                beta2, 
                weight_decay, 
                eps, 
                group=False,
                ):
    if not group:
        for idx in range(len(params)):
            t = state_steps[idx]
            t += 1
            N = params[idx].numel()
            if N <= 8192:
                BLOCK_SIZE = 128
            else:
                BLOCK_SIZE = 512
            # print(beta1**t)
            _single_tensor_apply_adam[(triton.cdiv(N, BLOCK_SIZE), )](params[idx], 
                                      grads[idx],
                                      exp_avgs[idx],
                                      exp_avg_sqs[idx],
                                      lr, beta1, beta2, weight_decay, eps,
                                      beta1**t, beta2**t, 
                                      N, BLOCK_SIZE)
    else:
        params_ptr = torch.tensor([i.data_ptr() for i in params]).to(params[0].device)
        grad_ptr = torch.tensor([i.data_ptr() for i in grads]).to(params[0].device)
        m_ptr = torch.tensor([i.data_ptr() for i in exp_avgs]).to(params[0].device)
        v_ptr = torch.tensor([i.data_ptr() for i in exp_avg_sqs]).to(params[0].device)
        numels = torch.tensor([i.numel() for i in params], dtype=torch.int32).to(params[0].device)
        N = len(params)
        # steps = torch.randint(0, 100, (N,)).to(params[0].device)
        steps = torch.stack(state_steps)
        steps += 1
        beta1t = beta1**steps
        beta2t = beta2**steps
        print(beta1t, beta2t)
        BLOCK_SIZE = 4096
        grid = lambda meta: (meta['NUM_SM'], )
        _group_tensor_apply_adam[grid](params_ptr,
                                    grad_ptr,
                                    m_ptr,
                                    v_ptr,
                                    numels,
                                    lr, beta1, beta2, weight_decay, eps,
                                    beta1t, beta2t, 
                                    N, BLOCK_SIZE)
