                          

from collections.abc import Sequence

from typing import Any, Optional, Union



import torch

import torch.nn as nn

from torch import Tensor

from torch._functorch.utils import exposed_in





@exposed_in("torch.func")

def functional_call(

    module: "torch.nn.Module",

    parameter_and_buffer_dicts: Union[dict[str, Tensor], Sequence[dict[str, Tensor]]],

    args: Optional[Union[Any, tuple]] = None,

    kwargs: Optional[dict[str, Any]] = None,

    *,

    tie_weights: bool = True,

    strict: bool = False,

):

    

    if isinstance(parameter_and_buffer_dicts, dict):

        parameters_and_buffers = parameter_and_buffer_dicts

    elif isinstance(parameter_and_buffer_dicts, Sequence):

        if not all(isinstance(d, dict) for d in parameter_and_buffer_dicts):

            raise ValueError(

                "Expected all elements of parameter_and_buffer_dicts to be dictionaries"

            )

        all_keys = [k for d in parameter_and_buffer_dicts for k in d.keys()]

        all_keys_counter: dict[str, int] = {}

        for k in all_keys:

            v = all_keys_counter.get(k, 0)

            all_keys_counter[k] = v + 1

        repeated_keys = [key for key, n in all_keys_counter.items() if n > 1]

        if len(repeated_keys) > 0:

            raise ValueError(

                f"{repeated_keys} appeared in multiple dictionaries; behavior of functional call is ambiguous"

            )

        parameters_and_buffers = {

            k: v for d in parameter_and_buffer_dicts for k, v in d.items()

        }

    else:

        raise ValueError(

            f"Expected parameter_and_buffer_dicts to be a dict, or a list/tuple of dicts, "

            f"but got {type(parameter_and_buffer_dicts)}"

        )



    return nn.utils.stateless._functional_call(

        module,

        parameters_and_buffers,

        args,

        kwargs,

        tie_weights=tie_weights,

        strict=strict,

    )





@exposed_in("torch.func")

def stack_module_state(

    models: Union[Sequence[nn.Module], nn.ModuleList],

) -> tuple[dict[str, Any], dict[str, Any]]:

    

    if len(models) == 0:

        raise RuntimeError("stack_module_state: Expected at least one model, got 0.")

    if not (all(m.training for m in models) or all(not m.training for m in models)):

        raise RuntimeError(

            "stack_module_state: Expected all models to have the same training/eval mode."

        )

    model0_typ = type(models[0])

    if not all(type(m) == model0_typ for m in models):

        raise RuntimeError(

            "stack_module_state: Expected all models to be of the same class."

        )

    all_params = [dict(model.named_parameters()) for model in models]

    params = {

        k: construct_stacked_leaf(tuple(params[k] for params in all_params), k)

        for k in all_params[0]

    }

    all_buffers = [dict(model.named_buffers()) for model in models]

    buffers = {

        k: construct_stacked_leaf(tuple(buffers[k] for buffers in all_buffers), k)

        for k in all_buffers[0]

    }



    return params, buffers





def construct_stacked_leaf(

    tensors: Union[tuple[Tensor, ...], list[Tensor]], name: str

) -> Tensor:

    all_requires_grad = all(t.requires_grad for t in tensors)

    none_requires_grad = all(not t.requires_grad for t in tensors)

    if not all_requires_grad and not none_requires_grad:

        raise RuntimeError(

            f"Expected {name} from each model to have the same .requires_grad"

        )

    result = torch.stack(tensors)

    if all_requires_grad:

        result = result.detach().requires_grad_()

    return result

