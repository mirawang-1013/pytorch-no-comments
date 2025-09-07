                          

                                                   

import functools

from collections.abc import Sequence

from typing import Callable, Optional, Union



import torch

from torch.distributed._functional_collectives import AsyncCollectiveTensor

from torch.distributed.tensor import DeviceMesh, DTensor

from torch.distributed.tensor.placement_types import Placement





try:

    from torch.utils import _cxx_pytree as pytree

except ImportError:

    from torch.utils import _pytree as pytree                          





__all__ = ["local_map"]



PlacementType = Optional[Sequence[Placement]]

InputPlacements = Optional[tuple[PlacementType, ...]]

OutputPlacements = Union[PlacementType, tuple[PlacementType, ...]]





def local_map(

    func: Optional[Callable] = None,

    out_placements: OutputPlacements = None,

    in_placements: InputPlacements = None,

    in_grad_placements: InputPlacements = None,

    device_mesh: Optional[DeviceMesh] = None,

    *,

    redistribute_inputs: bool = False,

):

    



    if func is None:

                        

        def decorated(func):

            return local_map(

                func=func,

                out_placements=out_placements,

                in_placements=in_placements,

                in_grad_placements=in_grad_placements,

                device_mesh=device_mesh,

                redistribute_inputs=redistribute_inputs,

            )



        return decorated



    return functools.partial(

        _local_map_wrapped,

        func,

        out_placements,

        in_placements,

        in_grad_placements,

        device_mesh,

        redistribute_inputs,

    )





def _local_map_wrapped(

    func: Callable,

    out_placements: OutputPlacements,

    in_placements: InputPlacements,

    in_grad_placements: InputPlacements,

    device_mesh: Optional[DeviceMesh],

    redistribute_inputs: bool,

    *args,

    **kwargs,

):

                        

    flat_args, args_spec = pytree.tree_flatten(args)

    if in_placements is not None:

        assert len(in_placements) == len(flat_args), (

            f"in_placements length {len(in_placements)} does not match the number "

            f"of input args {len(flat_args)}!"

        )



                                                                      

    flat_local_args = []

    seen_dtensor_arg = False

    for idx, arg in enumerate(flat_args):

        if isinstance(arg, DTensor):

                                                                              

                                                                                

                                

            if device_mesh is None:                                          

                device_mesh = arg.device_mesh



                                                                       

            seen_dtensor_arg = True



            if in_placements is not None:

                spec = in_placements[idx]

                assert spec is not None, (

                    f"DTensor input {arg} expects placements but received {spec}!"

                )



                if not isinstance(spec, tuple):

                    spec = tuple(spec)



                if arg.placements != spec:

                    if redistribute_inputs:

                                                          

                        arg = arg.redistribute(placements=spec)

                    else:

                        raise ValueError(

                            f"arg {arg} in local_map has a mismatched placements: "

                            f"arg placements is {arg.placements} but the input "

                            f"placements is {spec}! "

                            "If redistribute_inputs is wanted, set "

                            "redistribute_inputs=True to local_map."

                        )



            if in_grad_placements is not None:

                spec = in_grad_placements[idx]

                assert spec is not None, (

                    f"DTensor input {arg} expects in grad placements but received {spec}!"

                )

                if not isinstance(spec, tuple):

                    spec = tuple(spec)

                local_arg = arg.to_local(grad_placements=spec)

            else:

                local_arg = arg.to_local()



            if isinstance(local_arg, AsyncCollectiveTensor):

                local_arg = local_arg.wait()



            flat_local_args.append(local_arg)

        else:

                                                                

            if in_placements is not None and not isinstance(arg, torch.Tensor):

                spec = in_placements[idx]

                assert spec is None, (

                    f"Non-Tensor input {arg} expects None placements "

                    f"but received {spec}!"

                )



            flat_local_args.append(arg)



    local_args = pytree.tree_unflatten(flat_local_args, args_spec)



    out = func(*local_args, **kwargs)



    if seen_dtensor_arg:

                                                                   

        flat_out, out_spec = pytree.tree_flatten(out)



        flat_dist_out = []

        out_placements_tuple = (

            out_placements if isinstance(out_placements, tuple) else (out_placements,)

        )

        assert len(flat_out) == len(out_placements_tuple), (

            "local_map requires one PlacementType be provided for each output value,"

            f" received {len(out_placements_tuple)} out_placements but"

            f" {len(flat_out)} is expected!"

        )

        for out, spec in zip(flat_out, out_placements_tuple):

            if isinstance(out, torch.Tensor):

                assert not isinstance(out, DTensor), (

                    f"torch.Tensor output expected but received {type(out)}: {out}"

                )



                flat_dist_out.append(

                    DTensor.from_local(out, device_mesh, spec, run_check=False)

                )

            else:

                assert spec is None, (

                    f"Non-tensor output {out} expects None placements but received {spec}!"

                )



                flat_dist_out.append(out)



        return pytree.tree_unflatten(flat_dist_out, out_spec)

    else:

        return out

