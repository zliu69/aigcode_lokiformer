# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
import warnings
from abc import ABC
from dataclasses import dataclass, field
from typing import Dict, Optional, Union

import torch
import torch.distributed

from megatron.core import parallel_state, tensor_parallel
from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.dist_checkpointing.utils import apply_prefix_mapping
from megatron.core.transformer.cuda_graphs import CudaGraphManager
from megatron.core.transformer.identity_op import IdentityFuncOp, IdentityOp
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import make_viewless_tensor

from megatron.core.transformer.multi_latent_attention_v2 import (
    MLASelfAttentionV2,
    # MLASelfAttentionSubmodules,
)
from megatron.core.transformer.multi_latent_attention_local import (
    MLASelfAttentionV3,
    # MLASelfAttentionSubmodules,
)


def get_transformer_layer_offset_v2(config: TransformerConfig):
    """Get the index offset of current pipeline stage, given the level of pipelining."""
    pipeline_rank = parallel_state.get_pipeline_model_parallel_rank()
    if not parallel_state.is_inside_encoder():
        pp_decoder_start = parallel_state.get_pipeline_model_parallel_decoder_start()
        if pp_decoder_start is not None:
            pipeline_rank = pipeline_rank - pp_decoder_start

    if config.pipeline_model_parallel_size > 1:

        if (
            config.num_layers_in_first_pipeline_stage is not None
            or config.num_layers_in_last_pipeline_stage is not None
        ):
            # Calculate number of pipeline stages to distribute the remaining Transformer
            # layers after deducting the Transformer layers in the first or the last stages
            middle_pipeline_stages = config.pipeline_model_parallel_size
            middle_pipeline_stages -= sum(
                [
                    1 if x is not None else 0
                    for x in (
                        config.num_layers_in_first_pipeline_stage,
                        config.num_layers_in_last_pipeline_stage,
                    )
                ]
            )

            # Calculate layers to distribute in each pipeline stage. If the
            # num_layers_in_first_pipeline_stage and num_layers_in_last_pipeline_stage
            # are not set, we will not enable uneven pipeline. All layers will be treated
            # as middle layers.
            num_layers_in_first_pipeline_stage = (
                0
                if config.num_layers_in_first_pipeline_stage is None
                else config.num_layers_in_first_pipeline_stage
            )
            num_layers_in_last_pipeline_stage = (
                0
                if config.num_layers_in_last_pipeline_stage is None
                else config.num_layers_in_last_pipeline_stage
            )

            middle_num_layers = (
                config.num_layers
                - num_layers_in_first_pipeline_stage
                - num_layers_in_last_pipeline_stage
            )

            if parallel_state.get_virtual_pipeline_model_parallel_world_size() is not None:
                vp_rank = parallel_state.get_virtual_pipeline_model_parallel_rank()
                vp_size = parallel_state.get_virtual_pipeline_model_parallel_world_size()

                # Calculate number of layers in each virtual model chunk
                # If the num_layers_in_first_pipeline_stage and
                # num_layers_in_last_pipeline_stage are not set, all pipeline stages
                # will be treated as middle pipeline stages in the calculation
                num_layers_per_virtual_model_chunk_in_first_pipeline_stage = (
                    0
                    if config.num_layers_in_first_pipeline_stage is None
                    else config.num_layers_in_first_pipeline_stage // vp_size
                )

                num_layers_per_virtual_model_chunk_in_last_pipeline_stage = (
                    0
                    if config.num_layers_in_last_pipeline_stage is None
                    else config.num_layers_in_last_pipeline_stage // vp_size
                )

                num_layers_per_vritual_model_chunk_in_middle_pipeline_stage = (
                    middle_num_layers // vp_size
                )

                # First stage + middle stage + last stage
                total_virtual_chunks = (
                    num_layers_per_virtual_model_chunk_in_first_pipeline_stage
                    + num_layers_per_vritual_model_chunk_in_middle_pipeline_stage
                    + num_layers_per_virtual_model_chunk_in_last_pipeline_stage
                )

                # Calculate the layer offset with interleaved uneven pipeline parallelism
                if pipeline_rank == 0:
                    offset = vp_rank * total_virtual_chunks
                else:
                    offset = (
                        vp_rank * total_virtual_chunks
                        + num_layers_per_virtual_model_chunk_in_first_pipeline_stage
                        + (pipeline_rank - 1)
                        * (
                            num_layers_per_vritual_model_chunk_in_middle_pipeline_stage
                            // middle_pipeline_stages
                        )
                    )
            else:
                if middle_pipeline_stages > 0:
                    num_layers_per_pipeline_rank = middle_num_layers // middle_pipeline_stages
                else:
                    num_layers_per_pipeline_rank = 0

                middle_pipeline_rank = (
                    pipeline_rank
                    if config.num_layers_in_first_pipeline_stage is None
                    else pipeline_rank - 1
                )

                if pipeline_rank == 0:
                    offset = 0
                else:
                    offset = (
                        middle_pipeline_rank * num_layers_per_pipeline_rank
                    ) + num_layers_in_first_pipeline_stage
        else:
            num_layers = config.num_layers

            # Increase the number of layers by one if we include the embedding (loss)
            # layer into pipeline parallelism partition and placement
            if config.account_for_embedding_in_pipeline_split:
                num_layers += 1

            if config.account_for_loss_in_pipeline_split:
                num_layers += 1

            num_layers_per_pipeline_rank = num_layers // config.pipeline_model_parallel_size

            if parallel_state.get_virtual_pipeline_model_parallel_world_size() is not None:
                vp_rank = parallel_state.get_virtual_pipeline_model_parallel_rank()
                # vp_size = parallel_state.get_virtual_pipeline_model_parallel_world_size()

                # num_layers_per_virtual_rank = num_layers_per_pipeline_rank // vp_size # 2
                # total_virtual_chunks = num_layers // vp_size
                # offset = vp_rank * total_virtual_chunks + ( # * 16
                #     pipeline_rank * num_layers_per_virtual_rank # * 2
                # )

                # # Reduce the offset of embedding layer from the total layer number
                # if (
                #     config.account_for_embedding_in_pipeline_split
                #     and not parallel_state.is_pipeline_first_stage()
                # ):
                #     offset -= 1

                if config.virtual_pipeline_model_parallel_size is not None and config.zero_bubble_v_schedule:
                    assert config.virtual_pipeline_model_parallel_size == 2
                    pipeline_rank = parallel_state.get_pipeline_model_parallel_rank()
                    pipeline_rank_total = parallel_state.get_pipeline_model_parallel_world_size() 
                    pipeline_stage_total = pipeline_rank_total * 2
                    num_layers = config.num_layers
                    num_layers_first_satge = 0
                    num_layers_last_stage = 0
                    if config.num_layers_in_first_pipeline_stage:
                        num_layers = num_layers - config.num_layers_in_first_pipeline_stage
                        pipeline_stage_total = pipeline_stage_total - 1
                        # pipeline_rank = pipeline_rank -1
                        num_layers_first_satge = config.num_layers_in_first_pipeline_stage
                    if config.num_layers_in_last_pipeline_stage:
                        num_layers = num_layers - config.num_layers_in_last_pipeline_stage
                        pipeline_stage_total = pipeline_stage_total - 1

                        num_layers_last_stage = config.num_layers_in_last_pipeline_stage

                    num_layers_local_stage = 0
                    if parallel_state.is_pipeline_last_stage() and num_layers_last_stage != 0:
                        num_layers_local_stage = num_layers_last_stage
                    elif parallel_state.is_pipeline_first_stage() and num_layers_first_satge != 0:
                        num_layers_local_stage = num_layers_first_satge
                    # else:
                    assert num_layers % pipeline_stage_total == 0, "Number of layers excluded first and last stage must be divisible by pipeline stages except first and last stage."
                    num_layers_per_pipeline_stage = (
                        num_layers // pipeline_stage_total
                    )

                
                    if parallel_state.is_pipeline_first_stage():
                        offset = 0
                        # selected_list = layer_type_list[offset : offset + num_layers_local_stage if num_layers_local_stage != 0 else offset + num_layers_per_pipeline_stage]
                    elif not parallel_state.is_pipeline_first_stage():
                        if parallel_state.get_virtual_pipeline_model_parallel_rank() == 0:
                            if num_layers_first_satge != 0:
                                offset = num_layers_per_pipeline_stage * (pipeline_rank - 1) + num_layers_first_satge
                            else:
                                offset = num_layers_per_pipeline_stage * pipeline_rank
                        else:
                            if num_layers_first_satge != 0:
                                offset = num_layers_per_pipeline_stage * (pipeline_stage_total // 2 - 2) + num_layers_first_satge + (pipeline_rank_total - pipeline_rank) * num_layers_per_pipeline_stage
                            else:
                                offset = num_layers_per_pipeline_stage * (pipeline_stage_total // 2 - 1) + (pipeline_rank_total - pipeline_rank) * num_layers_per_pipeline_stage

                        # selected_list = layer_type_list[offset : offset + num_layers_per_pipeline_stage]
                            # offset = self.config.num_layers - (pipeline_rank + 1) * self.num_layers
                    else:
                        if num_layers_first_satge != 0:
                            offset = num_layers_per_pipeline_stage * (pipeline_stage_total // 2 - 2) + num_layers_first_satge + (pipeline_rank_total - pipeline_rank) * num_layers_per_pipeline_stage
                        else:
                            offset = num_layers_per_pipeline_stage * (pipeline_stage_total // 2 - 1) + (pipeline_rank_total - pipeline_rank) * num_layers_per_pipeline_stage

                        # selected_list = layer_type_list[offset : offset + num_layers_local_stage if num_layers_local_stage != 0 else offset + num_layers_per_pipeline_stage]
                    
                else:
                    pipeline_rank = parallel_state.get_pipeline_model_parallel_rank()
                    pipeline_rank_total = parallel_state.get_pipeline_model_parallel_world_size()
                    num_layers = config.num_layers
                    num_layers_first_satge = 0
                    num_layers_last_stage = 0
                    if config.num_layers_in_first_pipeline_stage:
                        num_layers = num_layers - config.num_layers_in_first_pipeline_stage
                        pipeline_rank_total = pipeline_rank_total - 1
                        # pipeline_rank = pipeline_rank -1
                        num_layers_first_satge = config.num_layers_in_first_pipeline_stage
                    if config.num_layers_in_last_pipeline_stage:
                        num_layers = num_layers - config.num_layers_in_last_pipeline_stage
                        pipeline_rank_total = pipeline_rank_total - 1

                        num_layers_last_stage = config.num_layers_in_last_pipeline_stage

                    num_layers_loal_rank = 0
                    if parallel_state.is_pipeline_last_stage() and num_layers_last_stage != 0:
                        num_layers_loal_rank = num_layers_last_stage
                    elif parallel_state.is_pipeline_first_stage() and num_layers_first_satge != 0:
                        num_layers_loal_rank = num_layers_first_satge
                    # else:
                    num_layers_per_pipeline_rank = (
                        num_layers // pipeline_rank_total
                    )
                        

                    assert parallel_state.get_virtual_pipeline_model_parallel_world_size() is None, (
                        "The Mamba hybrid model does not currently support "
                        "virtual/interleaved pipeline parallelism"
                    )
                    if parallel_state.is_pipeline_first_stage():
                        offset = 0
                        # selected_list = layer_type_list[offset : offset + num_layers_loal_rank if num_layers_loal_rank != 0 else offset + num_layers_per_pipeline_rank]
                    elif not parallel_state.is_pipeline_last_stage():
                        if num_layers_first_satge != 0:
                            offset = num_layers_per_pipeline_rank * (pipeline_rank - 1) + num_layers_first_satge
                        else:
                            offset = num_layers_per_pipeline_rank * pipeline_rank
                        # selected_list = layer_type_list[offset : offset + num_layers_per_pipeline_rank]
                    else:
                        if num_layers_first_satge != 0:
                            offset = num_layers_per_pipeline_rank * (pipeline_rank - 1) + num_layers_first_satge
                        else:
                            offset = num_layers_per_pipeline_rank * pipeline_rank
                        # selected_list = layer_type_list[offset : offset + num_layers_loal_rank if num_layers_loal_rank != 0 else offset + num_layers_per_pipeline_rank]

                print("### rank: {}, pp_rank {}, vp_rank: {}, offset: {}\n".format(torch.distributed.get_rank(), pipeline_rank, vp_rank, offset))

            else:
                offset = pipeline_rank * num_layers_per_pipeline_rank

                # Reduce the offset of embedding layer from the total layer number
                if (
                    config.account_for_embedding_in_pipeline_split
                    and not parallel_state.is_pipeline_first_stage()
                ):
                    offset -= 1

            
            
    else:
        offset = 0
    return offset


@dataclass
class TransformerLayerSubmodulesV2:
    """
    Configuration class for specifying the submodules of a transformer layer.

    This class defines the structure and default implementations for various
    components of a transformer layer, allowing for flexible customization
    of the layer's architecture.

    Args:
        input_layernorm (Union[ModuleSpec, type]): Specification for the input layer normalization.
        self_attention (Union[ModuleSpec, type]): Specification for the self-attention mechanism.
        self_attn_bda (Union[ModuleSpec, type]): Specification for the bias-dropout-add operation
            after self-attention.
        pre_cross_attn_layernorm (Union[ModuleSpec, type]): Specification for the layer
            normalization before cross-attention.
        cross_attention (Union[ModuleSpec, type]): Specification for the cross-attention mechanism.
        cross_attn_bda (Union[ModuleSpec, type]): Specification for the bias-dropout-add operation
            after cross-attention.
        pre_mlp_layernorm (Union[ModuleSpec, type]): Specification for the layer normalization
            before the MLP.
        mlp (Union[ModuleSpec, type]): Specification for the MLP in Dense layer.
        mlp_bda (Union[ModuleSpec, type]): Specification for the bias-dropout-add operation
            after the MLP.
        sharded_state_dict_keys_map (Dict[str, str]): Mapping for sharded tensor keys to be applied
            in the `sharded_state_dict` method.
    """

    input_layernorm: Union[ModuleSpec, type] = IdentityOp
    self_attention: Union[ModuleSpec, type] = IdentityOp
    self_attn_bda: Union[ModuleSpec, type] = IdentityFuncOp

    pre_cross_attn_layernorm: Union[ModuleSpec, type] = IdentityOp
    cross_attention: Union[ModuleSpec, type] = IdentityOp
    cross_attn_bda: Union[ModuleSpec, type] = IdentityFuncOp

    pre_mlp_layernorm: Union[ModuleSpec, type] = IdentityOp
    mlp: Union[ModuleSpec, type] = IdentityOp
    mlp_bda: Union[ModuleSpec, type] = IdentityFuncOp

    # Mapping for sharded tensor keys to be applied in `sharded_state_dict` method
    sharded_state_dict_keys_map: Dict[str, str] = field(default_factory=dict)

    knowledge_attention: Union[ModuleSpec, type] = IdentityOp
    knowledge_attn_bda: Union[ModuleSpec, type] = IdentityFuncOp


class BaseTransformerLayerV2(ABC):
    """A common parent class for `TransformerLayer` like implementations.

    A dummy class that is subclassed by similar `TransformerLayer`s e.g. the
    `TransformerLayer` in this file and possibly other `TransformerLayer`
    implementations that aim to use `TransformerBlock` as the base module.
    The main purpose is to check if any layer (or module) provided in the spec
    is a subclass of this class to allow fanning-out of that spec for all the
    layers in the `TransformerBlock`. See `_get_block_submodules` method
    implementation in `transformer_block.py` file for more details.
    """

    def __init__(self):
        pass


class TransformerLayerV2(MegatronModule, BaseTransformerLayerV2):
    """A single transformer layer.

    Transformer layer takes input with size [s, b, h] and returns an
    output of the same size.
    """

    def __init__(
        self,
        config: TransformerConfig,
        submodules: TransformerLayerSubmodulesV2,
        layer_number: int = 1,
        hidden_dropout: float = None,
    ):
        super().__init__(config=config)

        if config.enable_cuda_graph:
            if not self.training:
                # Cudagraphs for inference are only enabled with the flash decoding kernel
                assert (
                    self.config.flash_decode
                ), "--flash-decode is required to use CUDA graphs during inference"
            self.cudagraph_manager = CudaGraphManager(config)

        self.submodules_config = submodules
        # self.layer_number = layer_number + get_transformer_layer_offset_v2(self.config)
        self.layer_number = layer_number
        self.hidden_dropout = config.hidden_dropout if hidden_dropout is None else hidden_dropout

        # [Module 0: Input Conv] Optional Conv on the input data
        if (self.config.input_conv_freq 
            and (
                    (self.layer_number > self.config.input_conv_start_layer_idx
                    and (self.layer_number - self.config.input_conv_start_layer_idx) % self.config.input_conv_freq == 0)
                or (self.layer_number == self.config.input_conv_start_layer_idx)
                )
            ):
            with tensor_parallel.get_cuda_rng_tracker().fork():
                self.conv1d = torch.nn.Conv1d(
                    # in_channels=conv_dim,
                    # out_channels=conv_dim,
                    # bias=conv_bias,
                    # kernel_size=d_conv,
                    # groups=conv_dim,
                    # padding=d_conv - 1,
                    in_channels=self.config.hidden_size,
                    out_channels=self.config.hidden_size,
                    #   * self.config.n_heads,

                    bias=self.config.use_conv_bias,
                    kernel_size=self.config.conv_attention_kernel_size,
                    # groups=self.config.d_model,
                    groups = self.config.num_attention_heads,
                    padding=self.config.conv_attention_kernel_size - 1,
                    device=torch.cuda.current_device(),
                    dtype=config.params_dtype,
                )
                # setattr(self.conv1d.weight, 'tensor_model_parallel', True)
                # if self.config.use_conv_bias:
                #     setattr(self.conv1d.bias, 'tensor_model_parallel', True)

                if self.config.input_conv_init is not None:
                    torch.nn.init.uniform_(self.conv1d.weight, -self.config.input_conv_init, self.config.input_conv_init)

        else:
            self.conv1d = None

        # [Module 1: Input Layernorm] Optional Layernorm on the input data
        # TODO: add pytorch only layernorm
        self.input_layernorm = build_module(
            submodules.input_layernorm,
            config=self.config,
            hidden_size=self.config.hidden_size,
            eps=self.config.layernorm_epsilon,
        )

        attention_optional_kwargs = {}
        if config.cp_comm_type is not None:
            if isinstance(config.cp_comm_type, list):
                attention_optional_kwargs["cp_comm_type"] = config.cp_comm_type[self.layer_number]
            else:
                attention_optional_kwargs["cp_comm_type"] = config.cp_comm_type

        # [Module 2: SelfAttention]
        self.self_attention = build_module(
            submodules.self_attention,
            config=self.config,
            layer_number=layer_number,
            **attention_optional_kwargs,
        )

        # [Module 2.5: KnowledgeAttention]
        if (self.config.use_knowledge_block and self.config.knowledge_block_freq 
            and 
            (
                (self.layer_number > self.config.knowledge_block_start_layer_idx 
                    and (self.layer_number - self.config.knowledge_block_start_layer_idx) % self.config.knowledge_block_freq == 0)
                or 
                (self.layer_number == self.config.input_conv_start_layer_idx)
            )
        ):
            self.knowledge_attention = build_module(
                submodules.knowledge_attention,
                config=config,
                layer_number=layer_number,
                # attn_mask_type="no_mask",
                # attention_type="cross_attn",
                cp_comm_type=attention_optional_kwargs["cp_comm_type"],
            )

            self.knowledge_attn_bda = build_module(
                submodules.knowledge_attn_bda,
                config=config,
                layer_number=layer_number,
                # attn_mask_type="no_mask",
                # attention_type="cross_attn",
                cp_comm_type=attention_optional_kwargs["cp_comm_type"],
            )
        else:
            self.knowledge_attention = None

            self.knowledge_attn_bda = None

        # [Module 3: BiasDropoutFusion]
        self.self_attn_bda = build_module(submodules.self_attn_bda)

        # [Module 4: Post SelfAttention] Optional Layernorm after self-attn
        self.pre_cross_attn_layernorm = build_module(
            submodules.pre_cross_attn_layernorm,
            config=self.config,
            hidden_size=self.config.hidden_size,
            eps=self.config.layernorm_epsilon,
        )

        # [Module 5: CrossAttention]
        self.cross_attention = build_module(
            submodules.cross_attention,
            config=self.config,
            layer_number=layer_number,
            **attention_optional_kwargs,
        )

        # [Module 6: BiasDropoutFusion]
        self.cross_attn_bda = build_module(submodules.cross_attn_bda, config=self.config)

        # [Module 7: Pre MLP] Optional Layernorm before MLP
        self.pre_mlp_layernorm = build_module(
            submodules.pre_mlp_layernorm,
            config=self.config,
            hidden_size=self.config.hidden_size,
            eps=self.config.layernorm_epsilon,
        )
        # [Module 8: MLP block]
        self.mlp = build_module(submodules.mlp, config=self.config)
        if hasattr(self.mlp, 'set_layer_number'):
            self.mlp.set_layer_number(self.layer_number)

        # [Module 9: BiasDropoutFusion]
        self.mlp_bda = build_module(submodules.mlp_bda)

        # @jcasper how should we handle nvfuser?
        # Set bias+dropout+add fusion grad_enable execution handler.
        # TORCH_MAJOR = int(torch.__version__.split('.')[0])
        # TORCH_MINOR = int(torch.__version__.split('.')[1])
        # use_nvfuser = TORCH_MAJOR > 1 or (TORCH_MAJOR == 1 and TORCH_MINOR >= 10)
        # self.bias_dropout_add_exec_handler = nullcontext if use_nvfuser else torch.enable_grad
        self.bias_dropout_add_exec_handler = torch.enable_grad

    @staticmethod
    def _get_layer_offset(config: TransformerConfig):
        """
        Get the layer offset for the current pipeline stage.

        Deprecated: please use `get_transformer_layer_offset` instead.
        """

        warnings.warn(
            "TransformerLayer._get_layer_offset is deprecated."
            "Please use get_transformer_layer_offset instead."
        )
        return get_transformer_layer_offset_v2(config)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        context=None,
        context_mask=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        attention_bias=None,
        inference_params=None,
        packed_seq_params=None,
        sequence_len_offset=None,
    ):
        """
        Perform a forward pass through the transformer layer.

        This method implements the core computation of a transformer layer, including
        self-attention, cross-attention (if applicable), and feed-forward operations.

        Args:
            hidden_states (Tensor): Input tensor of shape [s, b, h] where s is sequence length,
                b is batch size, and h is hidden size.
            attention_mask (Tensor): Mask tensor for self-attention.
            context (Tensor, optional): Context tensor for cross-attention.
            context_mask (Tensor, optional): Mask tensor for cross-attention.
            rotary_pos_emb (Tensor, optional): Rotary positional embeddings.
            attention_bias (Tensor, optional): Bias tensor for Q * K.T.
            inference_params (object, optional): Parameters for inference-time optimizations.
            packed_seq_params (object, optional): Parameters for packed sequence processing.

        Returns:
            Tuple[Tensor, Tensor]: A tuple containing:
                output (Tensor): Transformed hidden states of shape [s, b, h].
                context (Tensor): Updated context tensor if cross-attention is used,
                otherwise None.
        """

        # Residual connection.
        residual = hidden_states
        # print("### transformerlayerV2 forward enter normal forward hidden_states: {}, layer_num: {}".format(hidden_states, self.layer_number))

        # Convolution for attention input.
        # print("### transformerlayerV2 forward enter conv1d : {}, layer_num: {}".format(self.conv1d, self.layer_number))

        if self.conv1d:
            # print("### transformerlayerV2 forward enter conv1d normal forward hidden_states: {}, layer_num: {}".format(hidden_states, self.layer_number))
            # if causal_conv1d_fn is None:

            hidden_states = self.conv1d(hidden_states.permute(1, 2, 0))[:, :, :-(self.config.conv_attention_kernel_size - 1)].permute(2, 0, 1).contiguous()
            # print("### transformerlayerV2 forward finish conv1d normal forward hidden_states: {}, layer_num: {}".format(hidden_states, self.layer_number))

        # Optional Input Layer norm
        # print("### transformerlayerV2 forward enter input_layernorm_output normal forward self.input_layernorm: {}, layer_num: {}".format(self.input_layernorm, self.layer_number))

        input_layernorm_output = self.input_layernorm(hidden_states)
        # print("### transformerlayerV2 forward finish input_layernorm_output normal forward hidden_states: {}, layer_num: {}".format(input_layernorm_output, self.layer_number))

        # Self attention.
        # print("### transformerlayerV2 isinstance(self.self_attention, MLASelfAttentionV2) or isinstance(self.self_attention, MLASelfAttentionV3): {}, layer_num: {}".format((isinstance(self.self_attention, MLASelfAttentionV2) or isinstance(self.self_attention, MLASelfAttentionV3)), self.layer_number))

        if isinstance(self.self_attention, MLASelfAttentionV2) or isinstance(self.self_attention, MLASelfAttentionV3):
            # print("### transformerlayerV2 (self.config.knowledge_block_freq is not None and self.knowledge_attention is not None) : {}, layer_num: {}".format(((self.config.knowledge_block_freq is not None and self.knowledge_attention is not None)), self.layer_number))

            if (self.config.knowledge_block_freq is not None 
                and self.knowledge_attention is not None 
                # and (
                #         (
                #             (self.layer_number - self.config.knowledge_block_start_layer_idx) % self.config.knowledge_block_freq == 0
                #         )
                #         or 
                #             (self.layer_number == self.config.knowledge_block_start_layer_idx) 
                #         )
                ):
                # print("### transformerlayerV2 forward enter mlav3 forward, layer_num: {}".format(self.layer_number))

                attention_output_with_bias, kv_compressed = self.self_attention(
                    input_layernorm_output,
                    attention_mask=attention_mask,
                    inference_params=inference_params,
                    rotary_pos_emb=rotary_pos_emb,
                    rotary_pos_cos=rotary_pos_cos,
                    rotary_pos_sin=rotary_pos_sin,
                    attention_bias=attention_bias,
                    packed_seq_params=packed_seq_params,
                )
                # print("### transformerlayerV2 forward finish mlav3 forward, layer_num: {}".format(self.layer_number))

            else:
                # print("### transformerlayerV2 forward enter mlav3 wo kn block forward, layer_num: {}".format(self.layer_number))

                attention_output_with_bias, _ = self.self_attention(
                    input_layernorm_output,
                    attention_mask=attention_mask,
                    inference_params=inference_params,
                    rotary_pos_emb=rotary_pos_emb,
                    rotary_pos_cos=rotary_pos_cos,
                    rotary_pos_sin=rotary_pos_sin,
                    attention_bias=attention_bias,
                    packed_seq_params=packed_seq_params,
                )
                kv_compressed = None
                
                # print("### transformerlayerV2 forward finish mlav3 wo kn block forward, layer_num: {}".format(self.layer_number))

        else:
            
            # print("### transformerlayerV2 forward enter  normal self att wo kn block forward, layer_num: {}".format(self.layer_number))

            attention_output_with_bias = self.self_attention(
                input_layernorm_output,
                attention_mask=attention_mask,
                inference_params=inference_params,
                rotary_pos_emb=rotary_pos_emb,
                rotary_pos_cos=rotary_pos_cos,
                rotary_pos_sin=rotary_pos_sin,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,

            )
            kv_compressed = None

            # print("### transformerlayerV2 forward finish  normal self att wo kn block forward, layer_num: {}".format(self.layer_number))

        
        
        # print("### transformerlayerV2 forward finish self att normal or mlav2v3 forward hidden_states: {}, layer_num: {}".format(attention_output_with_bias, self.layer_number))

        # TODO: could we move `bias_dropout_add_exec_handler` itself
        # inside the module provided in the `bias_dropout_add_spec` module?
        with self.bias_dropout_add_exec_handler():
            hidden_states = self.self_attn_bda(self.training, self.config.bias_dropout_fusion)(
                attention_output_with_bias, residual, self.hidden_dropout
            )
                
                
        # print("### transformerlayerV2 forward finish self_attn_bda forward hidden_states: {}, layer_num: {}".format(attention_output_with_bias, self.layer_number))

        # Residual connection.
        residual = hidden_states

        # Optional Layer norm after self-attention
        pre_cross_attn_layernorm_output = self.pre_cross_attn_layernorm(hidden_states)
                
        # print("### transformerlayerV2 forward finish pre_cross_attn_layernorm forward hidden_states: {}, layer_num: {}".format(pre_cross_attn_layernorm_output, self.layer_number))

        # Cross attention.
        attention_output_with_bias = self.cross_attention(
            pre_cross_attn_layernorm_output,
            attention_mask=context_mask,
            key_value_states=context,
            inference_params=inference_params,
        )
        # print("### transformerlayerV2 forward finish cross_attention forward hidden_states: {}, layer_num: {}".format(attention_output_with_bias, self.layer_number))

        if isinstance(attention_output_with_bias, dict) and "context" in attention_output_with_bias:
            context = attention_output_with_bias["context"]

        # TODO: could we move `bias_dropout_add_exec_handler` itself
        # inside the module provided in the `bias_dropout_add_spec` module?
        with self.bias_dropout_add_exec_handler():
            hidden_states = self.cross_attn_bda(self.training, self.config.bias_dropout_fusion)(
                attention_output_with_bias, residual, self.hidden_dropout
            )
        # print("### transformerlayerV2 forward finish cross_attn_bda forward hidden_states: {}, layer_num: {}".format(hidden_states, self.layer_number))

        # Residual connection.
        residual = hidden_states

        # Optional Layer norm post the cross-attention.
        pre_mlp_layernorm_output = self.pre_mlp_layernorm(hidden_states)
        # print("### transformerlayerV2 forward finish pre_mlp_layernorm forward hidden_states: {}, layer_num: {}".format(pre_mlp_layernorm_output, self.layer_number))

        # Knowledge Layer before moe/mlp
        if self.knowledge_attention is not None and kv_compressed is not None:
            # print("### transformerlayerV2 forward enter knowledge_attention forward, layer_num: {}".format(self.layer_number))

            knowledge_output_with_bias = self.knowledge_attention(kv_compressed)
            with self.bias_dropout_add_exec_handler():
                pre_mlp_layernorm_output = self.knowledge_attn_bda(self.training, self.config.bias_dropout_fusion)(
                    knowledge_output_with_bias, pre_mlp_layernorm_output, self.hidden_dropout
                )
            # print("### transformerlayerV2 forward finish knowledge_attention forward, layer_num: {}".format(self.layer_number))

                
        # print("### transformerlayerV2 before mlp/moe forward hidden_states: {}, layer_num: {}, self.mlp: {}\n".format(pre_mlp_layernorm_output, self.layer_number, self.mlp))

        # MLP.
        mlp_output_with_bias = self.mlp(pre_mlp_layernorm_output)
        # print("### transformerlayerV2 finish mlp/moe forward hidden_states: {}, layer_num: {}\n".format(mlp_output_with_bias, self.layer_number))

        # TODO: could we move `bias_dropout_add_exec_handler` itself
        # inside the module provided in the `bias_dropout_add_spec` module?
        with self.bias_dropout_add_exec_handler():
            hidden_states = self.mlp_bda(self.training, self.config.bias_dropout_fusion)(
                mlp_output_with_bias, residual, self.hidden_dropout
            )
        # print("### transformerlayerV2 finish mlp/moe mlp_bda forward hidden_states: {}, layer_num: {}\n".format(mlp_output_with_bias, self.layer_number))

        # Jit compiled function creates 'view' tensor. This tensor
        # potentially gets saved in the MPU checkpoint function context,
        # which rejects view tensors. While making a viewless tensor here
        # won't result in memory savings (like the data loader, or
        # p2p_communication), it serves to document the origin of this
        # 'view' tensor.
        output = make_viewless_tensor(
            inp=hidden_states, requires_grad=hidden_states.requires_grad, keep_graph=True
        )
        # print("### transformerlayerV2 forward finish mlp forward, layer_num: {}, output: {}".format(self.layer_number, output))

        # CUDA graph requires returned values to be Tensors
        if self.config.external_cuda_graph and self.training:
            return output
        return output, context

    def sharded_state_dict(
        self, prefix: str = '', sharded_offsets: tuple = (), metadata: Optional[dict] = None
    ) -> ShardedStateDict:
        """
        Generate a sharded state dictionary for the transformer layer.

        Args:
            prefix (str, optional): Prefix to be added to all keys in the state dict.
            sharded_offsets (tuple, optional): Tuple of sharding offsets.
            metadata (Optional[dict], optional): Additional metadata for sharding.

        Returns:
            ShardedStateDict: A dictionary containing the sharded state of the transformer layer.
        """
        sharded_state_dict = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        print("### TransformerLayerV2 sharded_state_dict brfore: {}\n".format(sharded_state_dict))
        prefixed_map = {
            f'{prefix}{k}': f'{prefix}{v}'
            for k, v in self.submodules_config.sharded_state_dict_keys_map.items()
        }
        if prefixed_map:
            apply_prefix_mapping(sharded_state_dict, prefixed_map)
                
        print("### TransformerLayerV2 sharded_state_dict after: {}\n".format(sharded_state_dict))

        return sharded_state_dict

    def __call__(self, *args, **kwargs):
        # Training and validation mode CUDA graphs
        if hasattr(self, 'cudagraph_manager') and kwargs.get('inference_params') is None:
            return self.cudagraph_manager(self, args, kwargs)
        # Inference mode. CUDA graphs are used in the decode phase only, when attn mask is None
        elif (
            not self.training
            and hasattr(self, 'cudagraph_manager')
            and kwargs.get('inference_params') is not None
            and kwargs['inference_params'].decode_mode
        ):
            assert (
                kwargs.get('attention_mask') is None
            ), f"Attention mask must not be set when using CUDA graphs for decode"
            return self.cudagraph_manager(self, args, kwargs)
        return super(MegatronModule, self).__call__(*args, **kwargs)
