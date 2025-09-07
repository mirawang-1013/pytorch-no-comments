                          

from typing import Optional, Union



import torch

import torch.nn.functional as F

from torch import SymInt, Tensor

from torch._C import _add_docstr, _nested                              

from torch.types import _device as Device, _dtype as DType





__all__ = [

    "to_padded_tensor",

    "as_nested_tensor",

    "nested_tensor",

    "nested_tensor_from_jagged",

    "narrow",

    "masked_select",

]



                                              

from ._internal.nested_tensor import _rebuild_njt, NestedTensor as _NestedTensor





torch.serialization.add_safe_globals([_NestedTensor, _rebuild_njt])





def as_nested_tensor(

    ts: Union[Tensor, list[Tensor], tuple[Tensor, ...]],

    dtype: Optional[DType] = None,

    device: Optional[Device] = None,

    layout=None,

) -> Tensor:

    

    is_tensor_list = isinstance(ts, (list, tuple)) and all(

        isinstance(t, Tensor) for t in ts

    )

    if not isinstance(ts, Tensor) and not is_tensor_list:

        raise TypeError(

            "as_nested_tensor(): Expected first argument to be a tensor or a list / tuple of tensors "

        )

                                     

    if is_tensor_list and not isinstance(ts, list):

        ts = list(ts)



    if isinstance(ts, Tensor) and ts.dim() < 2:

        raise RuntimeError(

            "as_nested_tensor(): Expected tensor argument to have dim() > 1"

        )



    if isinstance(ts, Tensor) and ts.is_nested:

        if layout == ts.layout:

                                                                     

            return ts.to(device=device, dtype=dtype)

        else:

                                                                 

            raise RuntimeError(

                "as_nested_tensor(): Converting between nested tensor layouts is not supported"

            )



    if layout is None:

        layout = torch.strided

    if layout == torch.strided:

        if isinstance(ts, Tensor):

                                                                    

                                                                                        

            buffer = ts.contiguous().view(-1).to(device=device, dtype=dtype)

            nested_sizes = torch.tensor([t.shape for t in ts])

            return torch._nested_view_from_buffer(

                buffer,

                nested_sizes,

                *torch._nested_compute_contiguous_strides_offsets(nested_sizes),

            )

        else:

            assert isinstance(ts, list)

            return torch._nested_tensor_from_tensor_list(ts, dtype, None, device, None)

    elif layout == torch.jagged:

        if isinstance(ts, Tensor):

            if device is None:

                device = ts.device



                                                                    

                                                                                        

            values = ts.contiguous().flatten(0, 1).to(device=device, dtype=dtype)

            batch_size = ts.shape[0]

            seq_len = ts.shape[1]

            offsets = torch.arange(

                0, batch_size * seq_len + 1, seq_len, device=device, dtype=torch.int64

            )



            from torch.nested._internal.nested_tensor import (

                nested_view_from_values_offsets,

            )



            return nested_view_from_values_offsets(

                values, offsets, min_seqlen=seq_len, max_seqlen=seq_len

            )

        else:

            from torch.nested._internal.nested_tensor import jagged_from_list



            assert isinstance(ts, list)

            nt, _ = jagged_from_list(ts, offsets=None, device=device, dtype=dtype)

            return nt

    else:

        raise RuntimeError(

            f"Specified layout is unsupported for nested tensors: {layout}"

        )





                                                              

                                                                                   



to_padded_tensor = _add_docstr(

    _nested.nested_to_padded_tensor,

    r"""
to_padded_tensor(input, padding, output_size=None, out=None) -> Tensor

Returns a new (non-nested) Tensor by padding the :attr:`input` nested tensor.
The leading entries will be filled with the nested data,
while the trailing entries will be padded.

.. warning::

    :func:`to_padded_tensor` always copies the underlying data,
    since the nested and the non-nested tensors differ in memory layout.

Args:
    padding (float): The padding value for the trailing entries.

Keyword args:
    output_size (Tuple[int]): The size of the output tensor.
                              If given, it must be large enough to contain all nested data;
                              else, will infer by taking the max size of each nested sub-tensor along each dimension.
    out (Tensor, optional): the output tensor.

Example::

    >>> nt = torch.nested.nested_tensor([torch.randn((2, 5)), torch.randn((3, 4))])
    nested_tensor([
      tensor([[ 1.6862, -1.1282,  1.1031,  0.0464, -1.3276],
              [-1.9967, -1.0054,  1.8972,  0.9174, -1.4995]]),
      tensor([[-1.8546, -0.7194, -0.2918, -0.1846],
              [ 0.2773,  0.8793, -0.5183, -0.6447],
              [ 1.8009,  1.8468, -0.9832, -1.5272]])
    ])
    >>> pt_infer = torch.nested.to_padded_tensor(nt, 0.0)
    tensor([[[ 1.6862, -1.1282,  1.1031,  0.0464, -1.3276],
             [-1.9967, -1.0054,  1.8972,  0.9174, -1.4995],
             [ 0.0000,  0.0000,  0.0000,  0.0000,  0.0000]],
            [[-1.8546, -0.7194, -0.2918, -0.1846,  0.0000],
             [ 0.2773,  0.8793, -0.5183, -0.6447,  0.0000],
             [ 1.8009,  1.8468, -0.9832, -1.5272,  0.0000]]])
    >>> pt_large = torch.nested.to_padded_tensor(nt, 1.0, (2, 4, 6))
    tensor([[[ 1.6862, -1.1282,  1.1031,  0.0464, -1.3276,  1.0000],
             [-1.9967, -1.0054,  1.8972,  0.9174, -1.4995,  1.0000],
             [ 1.0000,  1.0000,  1.0000,  1.0000,  1.0000,  1.0000],
             [ 1.0000,  1.0000,  1.0000,  1.0000,  1.0000,  1.0000]],
            [[-1.8546, -0.7194, -0.2918, -0.1846,  1.0000,  1.0000],
             [ 0.2773,  0.8793, -0.5183, -0.6447,  1.0000,  1.0000],
             [ 1.8009,  1.8468, -0.9832, -1.5272,  1.0000,  1.0000],
             [ 1.0000,  1.0000,  1.0000,  1.0000,  1.0000,  1.0000]]])
    >>> pt_small = torch.nested.to_padded_tensor(nt, 2.0, (2, 2, 2))
    RuntimeError: Value in output_size is less than NestedTensor padded size. Truncation is not supported.

""",

)





def nested_tensor(

    tensor_list,

    *,

    dtype=None,

    layout=None,

    device=None,

    requires_grad=False,

    pin_memory=False,

) -> Tensor:

    

    if layout is None:

        layout = torch.strided

    if layout == torch.strided:

        return _nested.nested_tensor(

            tensor_list,

            dtype=dtype,

            device=device,

            requires_grad=requires_grad,

            pin_memory=pin_memory,

        )

    elif layout == torch.jagged:

                                                  

        list_of_tensors = [

            t if isinstance(t, Tensor) else torch.as_tensor(t) for t in tensor_list

        ]



        from torch.nested._internal.nested_tensor import jagged_from_list



        with torch.no_grad():

            nt, _ = jagged_from_list(

                list_of_tensors, offsets=None, device=device, dtype=dtype

            )



        nt.requires_grad_(requires_grad)

        if pin_memory:

            nt = nt.pin_memory()                            



        return nt

    else:

        raise RuntimeError(

            f"Specified layout is unsupported for nested tensors: {layout}"

        )





def narrow(

    tensor: Tensor,

    dim: int,

    start: Union[int, Tensor],

    length: Union[int, Tensor],

    layout=torch.strided,

) -> Tensor:

    

    if not isinstance(start, (int, SymInt, Tensor)):

        raise RuntimeError("start must be an integer or a tensor")



    if not isinstance(length, (int, SymInt, Tensor)):

        raise RuntimeError("length must be an integer or a tensor")



    if layout == torch.strided:

        if isinstance(start, Tensor) or isinstance(length, Tensor):

            raise RuntimeError(

                "start and length must be integers for the strided layout NT impl"

            )

                                                                       

        nt = as_nested_tensor(torch.unbind(tensor), layout=torch.strided).narrow(

            dim, start, length

        )

    elif layout == torch.jagged:

        if dim != 1:

            raise RuntimeError("jagged layout only supports dim=1")



        from torch.nested._internal.nested_tensor import jagged_from_tensor_and_lengths



        if isinstance(start, (int, SymInt)):

            start = torch.tensor([start], device=tensor.device, dtype=torch.int64)



        if isinstance(length, (int, SymInt)):

            length = torch.tensor([length], device=tensor.device, dtype=torch.int64)



        nt, _, _ = jagged_from_tensor_and_lengths(tensor, start, length)

    else:

        raise RuntimeError(

            f"Specified layout is unsupported for nested narrow: {layout}"

        )



    return nt





def nested_tensor_from_jagged(

    values: Tensor,

    offsets: Optional[Tensor] = None,

    lengths: Optional[Tensor] = None,

    jagged_dim: Optional[int] = None,

    min_seqlen: Optional[int] = None,

    max_seqlen: Optional[int] = None,

) -> Tensor:

    

    from torch.fx._symbolic_trace import is_fx_tracing



    if is_fx_tracing():

        raise RuntimeError(

            "torch.nested.nested_tensor_from_jagged does not support tracing with fx.symbolic_trace. "

            "Use fx.wrap to wrap the function that calls nested_tensor_from_jagged."

        )



    if offsets is None:

        if lengths is None:

            raise RuntimeError(

                "nested_tensor_from_jagged(): At least one of offsets or lengths is required."

            )

        else:

                                                             

                                                                             

            offsets = F.pad(lengths.cumsum(0), (1, 0))

            lengths = None



    if jagged_dim is None:

        jagged_dim = 1

    elif jagged_dim < 1:

        raise ValueError(f"Expected jagged_dim >=1, but got {jagged_dim}.")



    from torch.nested._internal.nested_tensor import (

        nested_view_from_values_offsets_lengths,

    )



    return nested_view_from_values_offsets_lengths(

        values,

        offsets,

        lengths,

        ragged_idx=jagged_dim,

        min_seqlen=min_seqlen,

        max_seqlen=max_seqlen,

    )





def masked_select(tensor: Tensor, mask: Tensor) -> Tensor:

    

    if tensor.layout != torch.strided:

        raise RuntimeError(

            f"torch.nested.masked_select requires a strided tensor, given {tensor.layout}"

        )



    if mask.layout != torch.strided:

        raise RuntimeError(

            f"torch.nested.masked_select requires a strided mask, given: {mask.layout}"

        )

    res_values = tensor.masked_select(mask)

    expanded_mask = mask.expand(tensor.shape)

    res_lengths = expanded_mask.sum(dim=tensor.ndim - 1).view(-1)



    from torch.nested._internal.nested_tensor import nested_view_from_values_offsets



    return nested_view_from_values_offsets(

        values=res_values,

        offsets=F.pad(res_lengths.cumsum(dim=0), (1, 0)),

    )

