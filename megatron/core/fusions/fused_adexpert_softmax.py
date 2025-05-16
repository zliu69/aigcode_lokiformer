from typing import Optional
import torch
import torch.nn as nn
import math
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.utils import get_default_causal_mask

class ScaleMaskSoftmaxFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, mask, scale, s, delta, use_ssmax, difficulty, mask_func, attn_mask_type, input_in_float16, softmax_in_fp32):
        if input_in_float16 and softmax_in_fp32:
            input = input.float()

        if scale is not None:
            input = input * scale

        # Generate causal mask if not given
        sq, sk = input.size(2), input.size(3)
        if attn_mask_type == AttnMaskType.causal and mask is None and sq > 1:
            assert sq == sk, "causal mask is only for self attention"
            mask = get_default_causal_mask(sq)

        mask_output = mask_func(input, mask) if mask is not None else input
        
        log_seq_len = torch.log(torch.tensor(sq, device=input.device))
        s = s * log_seq_len

        # Apply SSMax with difficulty coefficient
        if use_ssmax:
            # Add difficulty term: delta * difficulty
            # difficulty: [batch_size] or scalar, broadcasted to [b, np, sq, sk]
            if difficulty is not None:
                difficulty = difficulty.view(-1, 1, 1, 1)  # Broadcastable shape
                mask_output = mask_output + delta * difficulty
            mask_output = mask_output * s.unsqueeze(-1).unsqueeze(-1)
            
        probs = torch.nn.Softmax(dim=-1)(mask_output)
        
        # Save for backward
        ctx.save_for_backward(mask_output, log_seq_len, probs, delta, difficulty)
        ctx.use_ssmax = use_ssmax
        ctx.input_in_float16 = input_in_float16
        ctx.softmax_in_fp32 = softmax_in_fp32

        if input_in_float16 and softmax_in_fp32:
            probs = probs.half() if input.dtype == torch.float16 else probs.bfloat16()

        return probs

    @staticmethod
    def backward(ctx, grad_output):
        mask_output, log_seq_len, softmax_output, delta, difficulty = ctx.saved_tensors
        use_ssmax = ctx.use_ssmax
        input_in_float16 = ctx.input_in_float16
        softmax_in_fp32 = ctx.softmax_in_fp32

        # Compute sum(softmax_output * mask_output)
        sum_softmax_input = torch.sum(softmax_output * mask_output, dim=-1, keepdim=True)
        
        # Compute gradient component
        grad_component = mask_output - sum_softmax_input
        
        # Compute gradient w.r.t. s
        grad_s = None
        if use_ssmax:
            grad_s = torch.sum(grad_output * softmax_output * grad_component) * log_seq_len

        # Compute gradient w.r.t. delta
        grad_delta = None
        if use_ssmax and difficulty is not None:
            grad_delta = torch.sum(grad_output * softmax_output * difficulty * grad_component)

        # Compute gradient w.r.t. input
        grad_input = grad_output * softmax_output * grad_component
        if input_in_float16 and softmax_in_fp32:
            grad_input = grad_input.half() if grad_input.dtype == torch.float16 else grad_input.bfloat16()

        return (
            grad_input,  # input gradient
            None,        # mask gradient
            None,        # scale gradient
            grad_s,      # s gradient
            grad_delta,  # delta gradient
            None,        # use_ssmax gradient
            None,        # difficulty gradient (computed externally)
            None,        # mask_func gradient
            None,        # attn_mask_type gradient
            None,        # input_in_float16 gradient
            None         # softmax_in_fp32 gradient
        )

class ScaledUpperTriangMaskedSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, scale):
        import scaled_upper_triang_masked_softmax_cuda
        softmax_results = scaled_upper_triang_masked_softmax_cuda.forward(inputs, scale.item())
        ctx.save_for_backward(inputs, softmax_results, scale)
        return softmax_results

    @staticmethod
    def backward(ctx, output_grads):
        import scaled_upper_triang_masked_softmax_cuda
        inputs, softmax_results, scale_t = ctx.saved_tensors
        input_grads = scaled_upper_triang_masked_softmax_cuda.backward(
            output_grads, softmax_results, scale_t.item()
        )
        scale_grads = torch.sum(output_grads * softmax_results * inputs)
        return input_grads, scale_grads.view_as(scale_t)

class ScaledMaskedSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, mask, scale):
        import scaled_masked_softmax_cuda
        softmax_results = scaled_masked_softmax_cuda.forward(inputs, mask, scale.item())
        ctx.save_for_backward(inputs, softmax_results, scale)
        return softmax_results

    @staticmethod
    def backward(ctx, output_grads):
        import scaled_masked_softmax_cuda
        inputs, softmax_results, scale_t = ctx.saved_tensors
        input_grads = scaled_masked_softmax_cuda.backward(output_grads, softmax_results, scale_t.item())
        scale_grads = torch.sum(output_grads * softmax_results * inputs)
        return input_grads, None, scale_grads.view_as(scale_t)

class ScaledSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, scale):
        import scaled_softmax_cuda
        softmax_results = scaled_softmax_cuda.forward(inputs, scale.item())
        ctx.save_for_backward(inputs, softmax_results, scale)
        return softmax_results

    @staticmethod
    def backward(ctx, output_grads):
        import scaled_softmax_cuda
        inputs, softmax_results, scale_t = ctx.saved_tensors
        input_grads = scaled_softmax_cuda.backward(output_grads, softmax_results, scale_t.item())
        scale_grads = torch.sum(output_grads * softmax_results * inputs)
        return input_grads, scale_grads.view_as(scale_t)

class FusedScaleMaskSoftmax(nn.Module):
    def __init__(
        self,
        input_in_fp16,
        input_in_bf16,
        attn_mask_type,
        scaled_masked_softmax_fusion,
        mask_func,
        softmax_in_fp32,
        scale,
        use_ssmax,
        gini_coeff=1.0  # Initial Gini coefficient for difficulty
    ):
        super(FusedScaleMaskSoftmax, self).__init__()
        self.input_in_fp16 = input_in_fp16
        self.input_in_bf16 = input_in_bf16
        assert not (self.input_in_fp16 and self.input_in_bf16)
        self.input_in_float16 = self.input_in_fp16 or self.input_in_bf16
        self.attn_mask_type = attn_mask_type
        self.scaled_masked_softmax_fusion = scaled_masked_softmax_fusion
        self.mask_func = mask_func
        self.softmax_in_fp32 = softmax_in_fp32
        self.scale = scale
        self.use_ssmax = use_ssmax

        # SSMax learnable parameter
        if self.use_ssmax:
            self.s = nn.Parameter(torch.tensor(0.43, requires_grad=True))
            # Difficulty coefficient delta, initialized based on Gini coefficient
            self.delta = nn.Parameter(torch.tensor(gini_coeff * 1.0, requires_grad=True))
        else:
            self.register_buffer("s", torch.tensor(0.43))
            self.register_buffer("delta", torch.tensor(1.0))

        assert self.scale is None or softmax_in_fp32, "softmax should be in fp32 when scaled"

    def update_delta(self, losses, eta=0.01, ref_variance=1.0):
        """Update delta based on loss variance."""
        if not self.use_ssmax or not self.training:
            return
        # Compute loss variance
        if losses is not None and len(losses) > 1:
            loss_tensor = torch.tensor(losses, device=self.delta.device)
            variance = torch.var(loss_tensor).item()
            # Update rule: delta = delta + eta * (variance - ref_variance) / ref_variance
            delta_update = eta * (variance - ref_variance) / ref_variance
            self.delta.data += delta_update

    def forward(self, input: torch.Tensor, mask: Optional[torch.Tensor], difficulty: Optional[torch.Tensor]=None):
        assert input.dim() == 4

        if self.is_kernel_available(mask, *input.size()):
            return self.forward_fused_softmax(input, mask, difficulty)
        else:
            return ScaleMaskSoftmaxFunction.apply(
                input, mask, self.scale, self.s, self.delta, self.use_ssmax,
                difficulty, self.mask_func, self.attn_mask_type, 
                self.input_in_float16, self.softmax_in_fp32
            )

    def is_kernel_available(self, mask, b, np, sq, sk):
        attn_batches = b * np
        if (
            self.scaled_masked_softmax_fusion
            and self.input_in_float16
            and 16 < sk <= 4096
            and sq % 4 == 0
            and sk % 4 == 0
            and attn_batches % 4 == 0
        ):
            if 0 <= sk <= 4096:
                batch_per_block = self.get_batch_per_block(sq, sk, b, np)
                if self.attn_mask_type == AttnMaskType.causal:
                    return attn_batches % batch_per_block == 0
                else:
                    return sq % batch_per_block == 0
        return False

    def forward_fused_softmax(self, input, mask, difficulty):
        b, np, sq, sk = input.size()
        if self.use_ssmax:
            s = self.s * math.log(torch.tensor(sq, device=input.device))
            # Apply difficulty term in fused kernel (simplified for CUDA compatibility)
            if difficulty is not None:
                difficulty = difficulty.view(-1, 1, 1, 1)
                input = input + self.delta * difficulty
        else:
            s = self.scale if self.scale is not None else 1.0
            s = torch.tensor([s], device=input.device)
        
        if self.attn_mask_type == AttnMaskType.causal:
            assert sq == sk
            input = input.view(-1, sq, sk)
            probs = ScaledUpperTriangMaskedSoftmax.apply(input, s)
            return probs.view(b, np, sq, sk)
        else:
            if mask is not None:
                return ScaledMaskedSoftmax.apply(input, mask, s)
            else:
                return ScaledSoftmax.apply(input, s)

    @staticmethod
    def get_batch_per_block(sq, sk, b, np):
        import scaled_masked_softmax_cuda
        return scaled_masked_softmax_cuda.get_batch_per_block(sq, sk, b, np)
