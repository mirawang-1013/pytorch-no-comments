                          

import warnings



import torch

from torch._utils import (

    _flatten_dense_tensors,

    _get_device_index,

    _handle_complex,

    _reorder_tensors_as,

    _take_tensors,

    _unflatten_dense_tensors,

)

from torch.cuda import nccl





def broadcast(tensor, devices=None, *, out=None):

    

    tensor = _handle_complex(tensor)

    if not ((devices is None) ^ (out is None)):

        raise RuntimeError(

            f"Exactly one of 'devices' and 'out' must be specified, but got devices={devices} and out={out}"

        )

    if devices is not None:

        devices = [_get_device_index(d) for d in devices]

        return torch._C._broadcast(tensor, devices)

    else:

        return torch._C._broadcast_out(tensor, out)





def broadcast_coalesced(tensors, devices, buffer_size=10485760):

    

    devices = [_get_device_index(d) for d in devices]

    tensors = [_handle_complex(t) for t in tensors]

    return torch._C._broadcast_coalesced(tensors, devices, buffer_size)





def reduce_add(inputs, destination=None):

    

    destination = _get_device_index(destination, optional=True)

    input_size = inputs[0].size()

    root_index = None                                                               

    for i, inp in enumerate(inputs):

        assert inp.device.type != "cpu", "reduce_add expects all inputs to be on GPUs"

        if inp.get_device() == destination:

            root_index = i

        if inp.size() != input_size:

            got = "x".join(str(x) for x in inp.size())

            expected = "x".join(str(x) for x in input_size)

            raise ValueError(

                f"input {i} has invalid size: got {got}, but expected {expected}"

            )

    if root_index is None:

        raise RuntimeError(

            "reduce_add expects destination to be on the same GPU with one of the tensors"

        )



    if len(inputs) == 1:

        return inputs[0]



    if nccl.is_available(inputs):

        result = torch.empty_like(inputs[root_index])

        nccl.reduce(inputs, output=result, root=root_index)

    else:

        destination_device = torch.device(inputs[root_index].device.type, destination)

        nonroot = [t for i, t in enumerate(inputs) if i != root_index]

                                     

        result = inputs[root_index] + nonroot[0].to(

            device=destination_device, non_blocking=True

        )

        for other in nonroot[1:]:

            result.add_(other.to(device=destination_device, non_blocking=True))

    return result





def reduce_add_coalesced(inputs, destination=None, buffer_size=10485760):

    

                                                                             

                            

    dense_tensors: list[list] = [[] for _ in inputs]                                 

    output = []

    ref_order = []

                                                                                     

    for tensor_at_gpus in zip(*inputs):

        if all(t.is_sparse for t in tensor_at_gpus):

            result = reduce_add(tensor_at_gpus, destination)                           

            output.append(result)

            ref_order.append(tensor_at_gpus[0])

        else:

            for coll, t in zip(dense_tensors, tensor_at_gpus):

                coll.append(t.to_dense() if t.is_sparse else t)

            ref_order.append(dense_tensors[0][-1])

    itrs = [_take_tensors(tensors, buffer_size) for tensors in dense_tensors]

                                                     

    for chunks in zip(*itrs):

        flat_tensors = [

            _flatten_dense_tensors(chunk) for chunk in chunks

        ]               

        flat_result = reduce_add(flat_tensors, destination)

        for t in _unflatten_dense_tensors(flat_result, chunks[0]):

                                                                               

                                                                                

                                                              

            output.append(t.data)

    return tuple(_reorder_tensors_as(output, ref_order))





def scatter(tensor, devices=None, chunk_sizes=None, dim=0, streams=None, *, out=None):

    

    tensor = _handle_complex(tensor)

    if out is None:

        devices = [_get_device_index(d) for d in devices]

        return tuple(torch._C._scatter(tensor, devices, chunk_sizes, dim, streams))

    else:

        if devices is not None:

            raise RuntimeError(

                f"'devices' must not be specified when 'out' is specified, but got devices={devices}"

            )

        if chunk_sizes is not None:

            raise RuntimeError(

                f"'chunk_sizes' must not be specified when 'out' is specified, but got chunk_sizes={chunk_sizes}"

            )

        return tuple(torch._C._scatter_out(tensor, out, dim, streams))





def gather(tensors, dim=0, destination=None, *, out=None):

    

    tensors = [_handle_complex(t) for t in tensors]

    if out is None:

        if destination == -1:

            warnings.warn(

                "Using -1 to represent CPU tensor is deprecated. Please use a "

                'device object or string instead, e.g., "cpu".',

                FutureWarning,

                stacklevel=2,

            )

        destination = _get_device_index(destination, allow_cpu=True, optional=True)

        return torch._C._gather(tensors, dim, destination)

    else:

        if destination is not None:

            raise RuntimeError(

                f"'destination' must not be specified when 'out' is specified, but got destination={destination}"

            )

        return torch._C._gather_out(tensors, out, dim)

