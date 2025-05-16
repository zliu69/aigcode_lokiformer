ps aux | grep pretrain_mamba_moe_exp | grep -v grep | awk '{print $2}' | xargs kill -9
ps aux | grep python | grep -v grep | awk '{print $2}' | xargs kill -9