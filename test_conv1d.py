from transformers import Mamba2ForCausalLM, Mamba2Config
import torch

config = Mamba2Config()
config.hidden_size = 1024
config.num_heads = 16
config.num_hidden_layers = 2
config.n_groups = 8
config.head_dim = 128
config.vocab_size = 512
config.conv_kernel = 4
model = Mamba2ForCausalLM(config).to(torch.bfloat16).cuda() 

for idx,p in enumerate(model.parameters()):
    if idx == 9:
        break
def zero_grad():
    for p in model.parameters():
        if p.grad is not None:
            p.grad.zero_()

x = torch.arange(128).reshape(2,64).cuda()
dy = torch.randn(2, 64, config.vocab_size).to(model.dtype).to(model.device)

if config.conv_kernel <= 4:
    print('='*50+' 替换前输出和梯度')
    out1 = model(x).logits
    out1.backward(dy)
    print(out1)
    print(p.grad)


from megatron.core.ssm.replace_conv1d_cuda import trigger
print('='*50+' 替换后输出和梯度')
zero_grad()
out2 = model(x).logits
out2.backward(dy)
print(out2)
print(p.grad)