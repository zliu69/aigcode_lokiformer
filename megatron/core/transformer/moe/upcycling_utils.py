# Copyright (c) 2022-2024, NVIDIA CORPORATION.  All rights reserved.
""" Helpers for converting a dense model to a MoE model in runtime """
import torch.distributed
from megatron.core import mpu
import torch
import re


def _get_keys_endswith(model, suffix):
    """
    Retrieve keys from the model that end with a specified suffix.
    """
    return [k for k in model if k.endswith(suffix)]


def _covert_to_moe_state_dict(state_dict, moe_model):
    """
    Convert a dense model's state_dict to a MoE model's state_dict.

    This function takes the state dictionary of a dense model and modifies it to fit the
    structure required by a Mixture of Experts model. It handles the necessary
    transformations for weights and biases specific to the MoE architecture.

    Args:
        state_dict (dict): The dense model's state_dict.
        moe_model (nn.Module): The MoE model instance from which to get the submodule
                               and state_dict, must be a model without FP16 and/or
                               DDP wrapper.

    Returns:
        dict: The converted MoE model state_dict, ready for use in the MoE architecture.
    """

    mlp = moe_model.get_submodule('decoder.layers.0.mlp')

    moe_state_dict = moe_model.state_dict()
    new_state_dict = state_dict

    mlp_lm_weight_keys = _get_keys_endswith(new_state_dict, 'mlp.linear_fc1.layer_norm_weight')
    mlp_lm_bias_keys = _get_keys_endswith(new_state_dict, 'mlp.linear_fc1.layer_norm_bias')
    mlp_fc1_weight_keys = _get_keys_endswith(new_state_dict, 'mlp.linear_fc1.weight')
    mlp_fc2_weight_keys = _get_keys_endswith(new_state_dict, 'mlp.linear_fc2.weight')
    mlp_fc1_bias_keys = _get_keys_endswith(new_state_dict, 'mlp.linear_fc1.bias')
    mlp_fc2_bias_keys = _get_keys_endswith(new_state_dict, 'mlp.linear_fc2.bias')
    mlp_fc1_extra_state_keys = _get_keys_endswith(new_state_dict, 'mlp.linear_fc1._extra_state')
    mlp_fc2_extra_state_keys = _get_keys_endswith(new_state_dict, 'mlp.linear_fc2._extra_state')

    for key in mlp_lm_weight_keys:
        params = new_state_dict.pop(key)
        new_key = key.replace('mlp.linear_fc1.layer_norm_weight', 'pre_mlp_layernorm.weight')
        new_state_dict[new_key] = params

    for key in mlp_lm_bias_keys:
        params = new_state_dict.pop(key)
        new_key = key.replace('mlp.linear_fc1.layer_norm_bias', 'pre_mlp_layernorm.bias')
        new_state_dict[new_key] = params

    for mlp_weight_key in mlp_fc1_weight_keys:
        router_key = mlp_weight_key.replace('mlp.linear_fc1.weight', 'mlp.router.weight')
        new_state_dict[router_key] = moe_state_dict[router_key].data.data.clone()

    use_te_grouped_gemm = 'decoder.layers.0.mlp.experts.linear_fc1.weight0' in moe_state_dict

    if mlp.config.moe_grouped_gemm and use_te_grouped_gemm:
        for mlp_weight_key in mlp_fc1_weight_keys:
            weight_tensor = new_state_dict.pop(mlp_weight_key)
            for expert_i in range(mlp.num_local_experts):
                new_key = mlp_weight_key.replace(
                    'mlp.linear_fc1.weight', f'mlp.experts.linear_fc1.weight{expert_i}'
                )
                new_state_dict[new_key] = weight_tensor.clone()

        for mlp_weight_key in mlp_fc2_weight_keys:
            weight_tensor = new_state_dict.pop(mlp_weight_key)
            for expert_i in range(mlp.num_local_experts):
                new_key = mlp_weight_key.replace(
                    'mlp.linear_fc2.weight', f'mlp.experts.linear_fc2.weight{expert_i}'
                )
                new_state_dict[new_key] = weight_tensor.clone()

        for extra_state_key in mlp_fc1_extra_state_keys:
            new_state_dict.pop(extra_state_key)
            new_key = extra_state_key.replace(
                'mlp.linear_fc1._extra_state', 'mlp.experts.linear_fc1._extra_state'
            )
            new_state_dict[new_key] = None

        for extra_state_key in mlp_fc2_extra_state_keys:
            new_state_dict.pop(extra_state_key)
            new_key = extra_state_key.replace(
                'mlp.linear_fc2._extra_state', 'mlp.experts.linear_fc2._extra_state'
            )
            new_state_dict[new_key] = None

    elif mlp.config.moe_grouped_gemm:
        for mlp_weight_key in mlp_fc1_weight_keys:
            weight_tensor = new_state_dict.pop(mlp_weight_key)
            shape = weight_tensor.shape
            weight_tensor = weight_tensor.repeat(mlp.num_local_experts, 1, 1)
            weight_tensor = weight_tensor.permute(0, 2, 1).reshape(
                shape[1], mlp.num_local_experts * shape[0]
            )
            new_key = mlp_weight_key.replace('mlp.linear_fc1.weight', 'mlp.experts.weight1')
            new_state_dict[new_key] = weight_tensor

        for mlp_weight_key in mlp_fc2_weight_keys:
            weight_tensor = new_state_dict.pop(mlp_weight_key)
            shape = weight_tensor.shape
            weight_tensor = weight_tensor.repeat(mlp.num_local_experts, 1, 1)
            weight_tensor = weight_tensor.permute(0, 2, 1).reshape(
                mlp.num_local_experts * shape[1], shape[0]
            )
            new_key = mlp_weight_key.replace('mlp.linear_fc2.weight', 'mlp.experts.weight2')
            new_state_dict[new_key] = weight_tensor

    else:

        def covert_to_experts(keys):
            for key in keys:
                params = new_state_dict.pop(key)
                new_key_format_str = key.replace('mlp', 'mlp.experts.local_experts.{}')
                for expert_i in range(mlp.num_local_experts):
                    new_key = new_key_format_str.format(expert_i)
                    if hasattr(params, 'clone'):
                        new_state_dict[new_key] = params.clone()
                    else:
                        # set extra_state to None for now
                        new_state_dict[new_key] = None

        covert_to_experts(mlp_fc1_weight_keys)
        covert_to_experts(mlp_fc2_weight_keys)
        covert_to_experts(mlp_fc1_bias_keys)
        covert_to_experts(mlp_fc2_bias_keys)
        covert_to_experts(mlp_fc1_extra_state_keys)
        covert_to_experts(mlp_fc2_extra_state_keys)

    return new_state_dict


def _covert_to_new_state_dict(state_dict, new_model):
    """
    Convert a dense model's state_dict to a MoE model's state_dict.

    This function takes the state dictionary of a dense model and modifies it to fit the
    structure required by a Mixture of Experts model. It handles the necessary
    transformations for weights and biases specific to the MoE architecture.

    Args:
        state_dict (dict): The dense model's state_dict.
        moe_model (nn.Module): The MoE model instance from which to get the submodule
                               and state_dict, must be a model without FP16 and/or
                               DDP wrapper.

    Returns:
        dict: The converted MoE model state_dict, ready for use in the MoE architecture.
    """

    # mlp = new_model.get_submodule('decoder.layers.0.mlp')

    new_model_state_dict = new_model.state_dict()
    new_state_dict = state_dict.copy()
    layer_num_pattern = re.compile(r'layers\.(\d+)')
    
    for key in state_dict:
        # if key in new_model_state_dict:
        #     print("### rank: {}, key: {}, in new_model_state_dict\n".format(torch.distributed.get_rank(), key))
        if "decoder.layers" in key:
            match = layer_num_pattern.search(key)
            original_layer_num = int(match.group(1))
            new_layer_num = original_layer_num 
            # + 4
            new_key = layer_num_pattern.sub(f'layers.{new_layer_num}', key)
            
        else:
            # print("### no layers rank: {}, key: {}\n".format(torch.distributed.get_rank(), key))
            new_key = key
        # print("### rank: {}, origin key: {}, new key: {}, old_param: {}\n".format(torch.distributed.get_rank(), key, new_key, state_dict[key]))
        new_state_dict[key] = state_dict[key]
        new_state_dict[new_key] = state_dict[key]

    return new_state_dict


def _covert_to_new_state_dict_v2(state_dict, new_model):
    """
    Convert a dense model's state_dict to a MoE model's state_dict.

    This function takes the state dictionary of a dense model and modifies it to fit the
    structure required by a Mixture of Experts model. It handles the necessary
    transformations for weights and biases specific to the MoE architecture.

    Args:
        state_dict (dict): The dense model's state_dict.
        moe_model (nn.Module): The MoE model instance from which to get the submodule
                               and state_dict, must be a model without FP16 and/or
                               DDP wrapper.

    Returns:
        dict: The converted MoE model state_dict, ready for use in the MoE architecture.
    """

    # mlp = new_model.get_submodule('decoder.layers.0.mlp')

    new_model_state_dict = new_model.state_dict()
    new_state_dict = state_dict.copy()
    layer_num_pattern = re.compile(r'layers\.(\d+)')
    
    for key in state_dict:
        if key in new_model_state_dict:
            # print("### rank: {}, key: {}, in new_model_state_dict\n".format(torch.distributed.get_rank(), key))
        # if "decoder.layers" in key:
        #     match = layer_num_pattern.search(key)
        #     original_layer_num = int(match.group(1))
        #     new_layer_num = original_layer_num + 4
        #     new_key = layer_num_pattern.sub(f'layers.{new_layer_num}', key)
            
        # else:
        #     print("### no layers rank: {}, key: {}\n".format(torch.distributed.get_rank(), key))
            new_key = key
            # print("### rank: {}, origin key: {}, new key: {}, old_param: {}\n".format(torch.distributed.get_rank(), key, new_key, state_dict[key]))
            # new_state_dict[key] = state_dict[key]
            new_state_dict[new_key] = state_dict[key]
        else:
            print("### rank: {}, key: {}, not in new_model_state_dict\n".format(torch.distributed.get_rank(), key))
            param = new_state_dict.pop(key)
            param = None

    return new_state_dict


def upcycle_state_dict(moe_model, dense_model):
    """
    Convert a dense model's state_dict to a MoE model's state_dict.

    This function facilitates the conversion of the state_dict from a dense model to
    a MoE model, ensuring that the parameters are correctly mapped for each model.

    Args:
        moe_model (nn.Module): The MoE model, must be a model without FP16 and/or DDP wrapper.
        dense_model (nn.Module): The dense model instance.

    Returns:
        dict: A dictionary containing the converted state_dict for the MoE model.
    """

    state_dict = {}
    if len(moe_model) == 1:
        assert len(dense_model) == 1
        state_dict['model'] = _covert_to_moe_state_dict(dense_model[0].state_dict(), moe_model[0])
    else:
        assert len(moe_model) == len(dense_model)
        for i in range(len(moe_model)):
            mpu.set_virtual_pipeline_model_parallel_rank(i)
            state_dict['model%d' % i] = _covert_to_moe_state_dict(
                dense_model[i].state_dict(), moe_model[i]
            )
    return state_dict

def upcycle_state_dict_v2(new_model, old_model):
    """
    Convert a dense model's state_dict to a MoE model's state_dict.

    This function facilitates the conversion of the state_dict from a dense model to
    a MoE model, ensuring that the parameters are correctly mapped for each model.

    Args:
        moe_model (nn.Module): The MoE model, must be a model without FP16 and/or DDP wrapper.
        dense_model (nn.Module): The dense model instance.

    Returns:
        dict: A dictionary containing the converted state_dict for the MoE model.
    """

    state_dict = {}
    if len(new_model) == 1:
        # print("### upcycle_state_dict new model len: 1\n")
        assert len(old_model) == 1
        state_dict['model'] = _covert_to_new_state_dict(old_model[0].state_dict(), new_model[0])
    else:
        # print("### upcycle_state_dict new model len: {}\n".format(len(new_model)))
        assert len(new_model) == len(old_model)
        for i in range(len(new_model)):
            mpu.set_virtual_pipeline_model_parallel_rank(i)
            state_dict['model%d' % i] = _covert_to_new_state_dict(
                old_model[i].state_dict(), new_model[i]
            )
    return state_dict


def upcycle_state_dict_v3(new_model, old_model):
    """
    Convert a dense model's state_dict to a MoE model's state_dict.

    This function facilitates the conversion of the state_dict from a dense model to
    a MoE model, ensuring that the parameters are correctly mapped for each model.

    Args:
        moe_model (nn.Module): The MoE model, must be a model without FP16 and/or DDP wrapper.
        dense_model (nn.Module): The dense model instance.

    Returns:
        dict: A dictionary containing the converted state_dict for the MoE model.
    """

    state_dict = {}
    if len(new_model) == 1:
        # print("### upcycle_state_dict new model len: 1\n")
        assert len(old_model) == 1
        state_dict['model'] = _covert_to_new_state_dict_v2(old_model[0].state_dict(), new_model[0])
    else:
        # print("### upcycle_state_dict new model len: {}\n".format(len(new_model)))
        assert len(new_model) == len(old_model)
        for i in range(len(new_model)):
            mpu.set_virtual_pipeline_model_parallel_rank(i)
            state_dict['model%d' % i] = _covert_to_new_state_dict_v2(
                old_model[i].state_dict(), new_model[i]
            )
    return state_dict


def load_and_upcycle_model(
    load_dense_ckpt_func, moe_model, dense_model, strict=True, load_args=(), load_kwargs={}
):
    """
    Load a dense model checkpoint and convert it to a MoE model.

    This function loads a checkpoint for a dense model and converts it to the MoE model format,
    allowing for the integration of the dense model's parameters into the MoE architecture.

    Args:
        load_dense_ckpt_func (callable): The function to load the dense model checkpoint.
        moe_model (nn.Module): The MoE model instance.
        dense_model (nn.Module): The dense model instance.
        strict (bool): Whether to strictly load the state dictionary (default is True).
        load_args (tuple): Positional arguments to pass to the loading function.
        load_kwargs (dict): Keyword arguments to pass to the loading function.
    """

    iteration, num_floating_point_operations_so_far = load_dense_ckpt_func(
        *load_args, **load_kwargs
    )
    state_dict = upcycle_state_dict(moe_model, dense_model)

    if len(moe_model) == 1:
        moe_model[0].load_state_dict(state_dict['model'], strict=strict)
    else:
        for i in range(len(moe_model)):
            mpu.set_virtual_pipeline_model_parallel_rank(i)
            moe_model[i].load_state_dict(state_dict['model%d' % i], strict=strict)

    return iteration, num_floating_point_operations_so_far


def load_and_upcycle_model_jamba(
    load_dense_ckpt_func, new_model, old_model, strict=True, load_args=(), load_kwargs={}, version=1
):
    """
    Load a dense model checkpoint and convert it to a MoE model.

    This function loads a checkpoint for a dense model and converts it to the MoE model format,
    allowing for the integration of the dense model's parameters into the MoE architecture.

    Args:
        load_dense_ckpt_func (callable): The function to load the dense model checkpoint.
        moe_model (nn.Module): The MoE model instance.
        dense_model (nn.Module): The dense model instance.
        strict (bool): Whether to strictly load the state dictionary (default is True).
        load_args (tuple): Positional arguments to pass to the loading function.
        load_kwargs (dict): Keyword arguments to pass to the loading function.
    """

    iteration, num_floating_point_operations_so_far = load_dense_ckpt_func(
        *load_args, **load_kwargs
    )
    
    # print("### rank: {}, old model state_dict: {}\n".format(torch.distributed.get_rank(), old_model[0].state_dict()))
    # print("### rank: {}, new model state_dict: {}\n".format(torch.distributed.get_rank(), new_model[0].state_dict()))
    if version == 1:
        state_dict = upcycle_state_dict_v2(new_model, old_model)
    else:
        state_dict = upcycle_state_dict_v3(new_model, old_model)
    if len(new_model) == 1:
        # print("### load_and_upcycle_model_jamba new model len: 1\n")
        new_model[0].load_state_dict(state_dict['model'], strict=strict)
    else:
        # print("### load_and_upcycle_model_jamba new model len: {}\n".format(len(new_model)))
        for i in range(len(new_model)):
            mpu.set_virtual_pipeline_model_parallel_rank(i)
            new_model[i].load_state_dict(state_dict['model%d' % i], strict=strict)
    # print("### rank: {}, new model state_dict after loading: {}\n".format(torch.distributed.get_rank(), new_model[0].state_dict()))

    return iteration, num_floating_point_operations_so_far
