                          

from typing import Optional



import torch



from .expanded_weights_impl import ExpandedWeight





def is_batch_first(expanded_args_and_kwargs):

    batch_first = None

    for arg in expanded_args_and_kwargs:

        if not isinstance(arg, ExpandedWeight):

            continue



        if not batch_first:

            batch_first = arg.batch_first

        elif arg.batch_first != batch_first:

            raise RuntimeError(

                "Got conflicting batch_first arguments in the same layer"

            )

    return batch_first





def standard_kwargs(kwarg_names, expanded_args):

    

    kwarg_values = expanded_args[len(expanded_args) - len(kwarg_names) :]

    expanded_args_without_kwargs = expanded_args[

        : len(expanded_args) - len(kwarg_names)

    ]

    expanded_kwargs = dict(zip(kwarg_names, kwarg_values))

    return expanded_args_without_kwargs, expanded_kwargs





def forward_helper(func, expanded_args, expanded_kwargs):

    

    unexpanded_args, unexpanded_kwargs = _check_and_unexpand_args(

        func, expanded_args, expanded_kwargs

    )

    return func(*unexpanded_args, **unexpanded_kwargs)





def _check_and_unexpand_args(func, expanded_args, expanded_kwargs):

                                             

    input = expanded_args[0]

    if isinstance(input, ExpandedWeight):

        raise RuntimeError(

            "Expanded Weights do not support inputs that are also ExpandedWeights. "

            f"Input must be a Tensor, got {type(input).__name__} in function {func.__name__}"

        )

    if not isinstance(input, torch.Tensor):

        raise RuntimeError(

            "Expanded Weights requires a Tensor as the first input to get the batch dimension, "

            f"got {type(input).__name__} in function {func.__name__}"

        )

    if len(input.shape) == 0:

        raise RuntimeError(

            f"Expanded Weights requires a batch dimension but got an input of size 0 in function {func.__name__}"

        )

    if input.shape[0] == 0:

        raise RuntimeError(

            "0 is not a valid batch size for Expanded Weights but got input tensor of "

            f"{input} in function {func.__name__}"

        )

    for arg in expanded_args + tuple(expanded_kwargs.values()):

        if not isinstance(arg, ExpandedWeight):

            continue

        batch_size = input.shape[0] if arg.batch_first else input.shape[1]

        if (arg.allow_smaller_batches and batch_size > arg.batch_size) or (

            not arg.allow_smaller_batches and arg.batch_size != batch_size

        ):

            raise RuntimeError(

                "Expected ExpandedWeights to have batch size matching input but got "

                f"input batch size of {batch_size} with ExpandedWeight of batch size {arg.batch_size}"

            )



    loss_reduction: Optional[str] = None

    for arg in expanded_args + tuple(expanded_kwargs.values()):

        if isinstance(arg, ExpandedWeight):

            if loss_reduction is None:

                loss_reduction = arg.loss_reduction

            elif loss_reduction != arg.loss_reduction:

                raise RuntimeError(

                    "Expected ExpandedWeights to all have the same loss_reduction argument but got one"

                    f"with {loss_reduction} and one with {arg.loss_reduction}"

                )



    unexpanded_args = tuple(

        arg.orig_weight if isinstance(arg, ExpandedWeight) else arg

        for arg in expanded_args

    )

    unexpanded_kwargs = {

        name: arg.orig_weight if isinstance(arg, ExpandedWeight) else arg

        for (name, arg) in expanded_kwargs.items()

    }

    return unexpanded_args, unexpanded_kwargs





def maybe_scale_by_batch_size(grad_sample, expanded_weight):

    if expanded_weight.loss_reduction == "mean":

        return grad_sample * expanded_weight.batch_size

    else:

        return grad_sample





def set_grad_sample_if_exists(maybe_expanded_weight, per_sample_grad_fn):

    unpacked = unpack_expanded_weight_or_tensor(maybe_expanded_weight)

    if isinstance(maybe_expanded_weight, ExpandedWeight):

        grad_sample_contribution = maybe_scale_by_batch_size(

            per_sample_grad_fn(unpacked), maybe_expanded_weight

        )



        if maybe_expanded_weight.batch_size > grad_sample_contribution.shape[0]:

                                                                                     

            intermediate = torch.zeros(

                maybe_expanded_weight.batch_size,

                *grad_sample_contribution.shape[1:],

                dtype=grad_sample_contribution.dtype,

                device=grad_sample_contribution.device,

            )

            intermediate[: grad_sample_contribution.shape[0]] = grad_sample_contribution

            grad_sample_contribution = intermediate



        if hasattr(unpacked, "grad_sample") and unpacked.grad_sample is not None:

            unpacked.grad_sample = unpacked.grad_sample + grad_sample_contribution

        else:

            unpacked.grad_sample = grad_sample_contribution





def unpack_expanded_weight_or_tensor(maybe_expanded_weight, func=lambda x: x):

    if isinstance(maybe_expanded_weight, ExpandedWeight):

        orig_weight = maybe_expanded_weight.orig_weight

        return func(orig_weight)

    elif (

        isinstance(maybe_expanded_weight, torch.Tensor)

        and not maybe_expanded_weight.requires_grad

    ):

        return func(maybe_expanded_weight)

    elif isinstance(maybe_expanded_weight, torch.Tensor):

        raise RuntimeError(

            "ExpandedWeights currently does not support a mixture of ExpandedWeight parameters "

            "and normal Parameters. Please file and issue with pytorch/pytorch"

        )





def sum_over_all_but_batch_and_last_n(

    tensor: torch.Tensor,

    n_dims: int,

) -> torch.Tensor:

    

    if tensor.dim() == n_dims + 1:

        return tensor

    else:

        dims = list(range(1, tensor.dim() - n_dims))

        return tensor.sum(dim=dims)

