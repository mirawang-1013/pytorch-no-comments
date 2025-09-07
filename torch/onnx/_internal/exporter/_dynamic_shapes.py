



                          

from __future__ import annotations



import inspect

import warnings

from typing import Any, TYPE_CHECKING



import torch

from torch.export.dynamic_shapes import _DimHint, Dim

from torch.onnx._internal._lazy_import import onnxscript_ir as ir

from torch.utils import _pytree





if TYPE_CHECKING:

    from collections.abc import Sequence





def from_dynamic_axes_to_dynamic_shapes(

    model,

    args: tuple[Any, ...],

    kwargs: dict[str, Any] | None,

    *,

    dynamic_axes=None,

    output_names: set[str],

    input_names: Sequence[str] | None = None,

) -> tuple[dict[str, Any | None] | None, tuple[Any, ...], dict[str, Any] | None]:

    

                                                    

                                                                                    

    if dynamic_axes is None:

        return None, args, kwargs



    if input_names is None:

        input_names = []



    if kwargs is None:

        kwargs = {}



    dynamic_shapes: dict[str, Any | None] = {}

    for input_name, axes in dynamic_axes.items():

                                                                                      

                                                                

        if input_name in output_names:

                                                            

            continue

        if isinstance(axes, dict):

            if any(not isinstance(k, int) for k in axes.keys()):

                raise ValueError(

                    "The axis in dynamic_axes must be in the form of: dict[int, str] or list[int]."

                )

            dynamic_shapes[input_name] = {

                k: torch.export.Dim.DYNAMIC for k, _ in axes.items()

            }

        elif isinstance(axes, list):

            if any(not isinstance(k, int) for k in axes):

                raise ValueError(

                    "The axis in dynamic_axes must be in the form of: dict[int, str] or list[int]."

                )

            dynamic_shapes[input_name] = dict.fromkeys(axes, torch.export.Dim.DYNAMIC)

        elif axes is None:

            dynamic_shapes[input_name] = None

        else:

            raise ValueError(

                "Unsupported dynamic_axes format. Please provide a dict or a list."

            )



    for input_name in input_names:

        if input_name not in dynamic_shapes:

            dynamic_shapes[input_name] = None



                                                              

    sig = _signature(model)

    inputs = []

    for idx, param_name in enumerate(sig.parameters):

        if idx < len(args):

            inputs.append(args[idx])

        elif param_name in kwargs:

            inputs.append(kwargs[param_name])



                                                        

    dynamic_shapes = _unflatten_dynamic_shapes_with_inputs_tree(inputs, dynamic_shapes)



                                                                            

                                                                              

    return dynamic_shapes, tuple(inputs), {}





def from_dynamic_shapes_to_dynamic_axes(

    dynamic_shapes: dict[str, Any] | tuple[Any, ...] | list[Any],

    input_names: Sequence[str],

    exception: Exception,

) -> dict[str, Any] | None:

    



    flat_dynamic_shapes, _ = _flatten_dynamic_shapes_to_axes(dynamic_shapes)



    if len(input_names) < len(flat_dynamic_shapes):

        raise ValueError(

            "To construct dynamic_axes from dynamic_shapes, "

            f"number of input names ({len(input_names)}) should be greater than or equal to "

            f"the number of graph inputs(flat) ({len(flat_dynamic_shapes)})"

        ) from exception



    dynamic_axes: dict[str, list[int]] = {}

                                       

    for input_name, axes in zip(input_names, flat_dynamic_shapes):

        if axes is None:

            continue



        converted_axes: list[int] = []

        if isinstance(axes, dict):

            for axis, dim in axes.items():

                if dim is None:

                    continue

                converted_axes.append(axis)

            dynamic_axes[input_name] = converted_axes

        elif isinstance(axes, (list, tuple)):

            for idx, dim in enumerate(axes):

                if dim is None:

                    continue

                converted_axes.append(idx)

            dynamic_axes[input_name] = converted_axes

    return dynamic_axes





def _any_str_or_dim_in_dynamic_shapes(

    dynamic_shapes: dict[str, Any] | tuple[Any, ...] | list[Any],

) -> bool:

    

    flat_dynamic_shapes, _ = _flatten_dynamic_shapes_to_axes(dynamic_shapes)

                                                                                                       

                                                                                              

    if any(

        not isinstance(axes, (dict, list, tuple)) and axes is not None

        for axes in flat_dynamic_shapes

    ):

        return False

                                               

    for axes in flat_dynamic_shapes:

        if isinstance(axes, dict):

            for dim in axes.values():

                if isinstance(dim, (str, Dim)):

                    return True

        elif isinstance(axes, (list, tuple)):

            for dim in axes:

                if isinstance(dim, (str, Dim)):

                    return True

    return False





def convert_str_to_export_dim(

    dynamic_shapes: dict[str, Any] | tuple[Any, ...] | list[Any] | None,

) -> tuple[dict[str, Any] | tuple[Any, ...] | list[Any] | None, bool]:

                                                                                

    if dynamic_shapes is None or not _any_str_or_dim_in_dynamic_shapes(dynamic_shapes):

        return dynamic_shapes, False

                                                                                          

                                                                                               

                                                            

                                                          

    dynamic_shapes_with_export_dim: list[

        list[Dim | _DimHint | None] | dict[int, Dim | _DimHint | None] | None

    ] = []

    flat_dynamic_shapes, tree_structure = _flatten_dynamic_shapes_to_axes(

        dynamic_shapes

    )

    for axes in flat_dynamic_shapes:

        if axes is None:

            dynamic_shapes_with_export_dim.append(None)

        elif isinstance(axes, dict):

            converted_axes_dict: dict[int, Dim | _DimHint | None] = {}

            for axis, dim in axes.items():

                if isinstance(dim, str):

                    converted_axes_dict[axis] = torch.export.Dim.DYNAMIC

                else:

                    converted_axes_dict[axis] = dim

            dynamic_shapes_with_export_dim.append(converted_axes_dict)

        elif isinstance(axes, (list, tuple)):

            converted_axes_list: list[Dim | _DimHint | None] = []

            for dim in axes:

                if isinstance(dim, str):

                    converted_axes_list.append(torch.export.Dim.DYNAMIC)

                else:

                    converted_axes_list.append(dim)

            dynamic_shapes_with_export_dim.append(converted_axes_list)



    dynamic_shapes_with_export_dim = _pytree.tree_unflatten(

        dynamic_shapes_with_export_dim, tree_structure

    )

    return (

        dynamic_shapes_with_export_dim,

        True,

    )





def create_rename_mapping(

    inputs, dynamic_shapes: dict[str, Any] | tuple[Any, ...] | list[Any]

) -> dict[str, str]:

    



                                                                                                   

                                                                                                         

                                                                                                                              



    flat_dynamic_shapes, _ = _flatten_dynamic_shapes_to_axes(dynamic_shapes)

    if len(inputs) != len(flat_dynamic_shapes):

        warnings.warn(

            "# ONNX model has different number of inputs than the flatten dynamic_shapes. "

            "The dynamic axes will not be renamed.",

            UserWarning,

            stacklevel=3,

        )

        return {}

    rename_mapping: dict[str, str] = {}

                                                                                     

                                                                                             

    for idx, axes in enumerate(flat_dynamic_shapes):

        input = inputs[idx]

        if isinstance(axes, dict):

            for dim, axis in axes.items():

                if not isinstance(input.shape[dim], ir.SymbolicDim):

                    continue

                old_name = input.shape[dim].value

                if old_name is None:

                    continue

                                                                                   

                if isinstance(axis, (_DimHint, int)) or axis is None:

                    continue

                                                                                       

                                             

                custom_name = _get_custom_axis_name(axis)

                if input.shape[dim].value in rename_mapping:

                    warnings.warn(

                        f"# The axis name: {custom_name} will not be used, since it shares "

                        f"the same shape constraints with another axis: {rename_mapping[input.shape[dim].value]}."

                    )

                    continue

                rename_mapping[input.shape[dim].value] = custom_name

        elif isinstance(axes, (list, tuple)):

            for dim, axis in enumerate(axes):

                if not isinstance(input.shape[dim], ir.SymbolicDim):

                    continue

                old_name = input.shape[dim].value

                if old_name is None:

                    continue

                                                                                   

                if isinstance(axis, (_DimHint, int)) or axis is None:

                    continue

                                                                                       

                                             

                custom_name = _get_custom_axis_name(axis)

                if input.shape[dim].value in rename_mapping:

                    warnings.warn(

                        f"# The axis name: {custom_name} will not be used, since it shares "

                        f"the same shape constraints with another axis: {rename_mapping[input.shape[dim].value]}.",

                        UserWarning,

                        stacklevel=3,

                    )

                    continue

                rename_mapping[input.shape[dim].value] = _get_custom_axis_name(axis)

    return rename_mapping





def _get_custom_axis_name(axis: Dim | str) -> str:

    

    if isinstance(axis, Dim):

        return axis.__name__

    return axis





def _unflatten_dynamic_shapes_with_inputs_tree(

    inputs: list[Any],

    dynamic_shapes: dict[str, Any],

) -> dict[str, Any | None]:

    _, tree_structure = _pytree.tree_flatten(inputs)

    return _pytree.tree_unflatten(dynamic_shapes.values(), tree_structure)





def _flatten_dynamic_shapes_to_axes(

    dynamic_shapes: dict[str, Any | None] | tuple[Any, ...] | list[Any],

) -> tuple[list[Any], _pytree.TreeSpec]:

                                                                                              

    def is_axes(x) -> bool:

        return (

            isinstance(x, dict)

            and all(

                isinstance(k, int)

                and (v is None or isinstance(v, (Dim, _DimHint, str, int)))

                for k, v in x.items()

            )

        ) or (

            isinstance(x, (list, tuple))

            and all(v is None or isinstance(v, (Dim, _DimHint, str, int)) for v in x)

        )



    return _pytree.tree_flatten(dynamic_shapes, is_leaf=is_axes)





def _signature(model) -> inspect.Signature:

    should_be_callable = getattr(model, "forward", model)

    if callable(should_be_callable):

        return inspect.signature(should_be_callable)

    raise ValueError("model has no forward method and is not callable")

