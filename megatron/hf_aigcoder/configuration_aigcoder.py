"""
AIGCoder configuration
"""

from transformers import AutoConfig, PretrainedConfig
from transformers.utils import logging
from megatron.training.initialize import initialize_megatron
from megatron.core.transformer import TransformerConfig, MLATransformerConfig
from megatron.training import get_args
from megatron.training.arguments import core_transformer_config_from_args
logger = logging.get_logger(__name__)

# 240905: seems done, to be tested

class AIGCoderConfig(PretrainedConfig):
    model_type = "hf_aigcoder"
    keys_to_ignore_at_inference = ["past_key_values"]  # TODO: confirm

    def __init__(self, use_cache: bool = False, **kwargs):
        initialize_megatron(config_file="/sharedata/zimoliu/code/zimo_jamba_66b_test/examples/mamba_moe/checkpoints/jamba_60B_hf_v2/config.json")
        self.args = get_args()
        print("### self.args: {}\n".format(self.args))
        # print_rank_0('building Mamba model ...')
        model_config = core_transformer_config_from_args(self.args)
        self.model_config = model_config
        # model_config = MLATransformerConfig()
        all_kwargs = model_config.asdict()
        all_kwargs.update(kwargs)
        all_kwargs.update({"use_cache": use_cache})
        all_kwargs.update(
            {"architectures": all_kwargs.get("architectures", ["AIGCoderForCausalLM"]) or ["AIGCoderForCausalLM"]}
        )
        super().__init__(**all_kwargs)

    @property
    def num_attention_heads(self):
        # return self.n_heads
        return self.num_attention_heads

    @property
    def num_hidden_layers(self):
        # return self.n_layers
        return self.num_layers

    @property
    def hidden_size(self):
        # return self.d_model
        return self.hidden_size


# Register the config class so that it is available for transformer pipelines, auto-loading etc.
AutoConfig.register("hf_aigcoder", MLATransformerConfig)
