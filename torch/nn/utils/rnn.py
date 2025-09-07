import warnings

from collections.abc import Iterable

from typing import Any, Callable, NamedTuple, Optional, overload, TypeVar, Union

from typing_extensions import Self



import torch

from torch import _VF, Tensor





__all__ = [

    "PackedSequence",

    "invert_permutation",

    "pack_padded_sequence",

    "pad_packed_sequence",

    "pad_sequence",

    "unpad_sequence",

    "pack_sequence",

    "unpack_sequence",

]



_T = TypeVar("_T")

_R = TypeVar("_R")





class PackedSequence_(NamedTuple):

    data: torch.Tensor

    batch_sizes: torch.Tensor

    sorted_indices: Optional[torch.Tensor]

    unsorted_indices: Optional[torch.Tensor]





def bind(optional: Optional[_T], fn: Callable[[_T], _R]) -> Optional[_R]:

    if optional is None:

        return None

    return fn(optional)





class PackedSequence(PackedSequence_):

    



    def __new__(

        cls,

        data: Tensor,

        batch_sizes: Optional[Tensor] = None,

        sorted_indices: Optional[Tensor] = None,

        unsorted_indices: Optional[Tensor] = None,

    ) -> Self:

        return super().__new__(

            cls,

            *_packed_sequence_init_args(

                data, batch_sizes, sorted_indices, unsorted_indices

            ),

        )



                                                   

     

                                                                             

                            

    def pin_memory(self) -> Self:

                                        

                                                           

        return type(self)(

            self.data.pin_memory(),

            self.batch_sizes,

            bind(self.sorted_indices, lambda t: t.pin_memory()),

            bind(self.unsorted_indices, lambda t: t.pin_memory()),

        )



    @overload

    def to(

        self,

        dtype: torch.dtype,

        non_blocking: bool = ...,

        copy: bool = ...,

    ) -> Self: ...



    @overload

    def to(

        self,

        device: Optional[Union[str, torch.device, int]] = ...,

        dtype: Optional[torch.dtype] = ...,

        non_blocking: bool = ...,

        copy: bool = ...,

    ) -> Self: ...



    @overload

    def to(

        self,

        other: Tensor,

        non_blocking: bool = ...,

        copy: bool = ...,

    ) -> Self: ...



    def to(self, *args: Any, **kwargs: Any) -> Self:

        

                                        

                                                           

        data = self.data.to(*args, **kwargs)

        if data is self.data:

            return self

        else:

                                                                                         

            kwargs = dict(

                filter(lambda t: t[0] != "device" and t[0] != "dtype", kwargs.items())

            )

            sorted_indices = bind(

                self.sorted_indices, lambda t: t.to(data.device, **kwargs)

            )

            unsorted_indices = bind(

                self.unsorted_indices, lambda t: t.to(data.device, **kwargs)

            )

            return type(self)(data, self.batch_sizes, sorted_indices, unsorted_indices)



    def cuda(self, *args: Any, **kwargs: Any) -> Self:

                                                          

        ex = torch.tensor((), dtype=self.data.dtype, device=self.data.device).to(

            *args, **kwargs

        )

        if ex.is_cuda:

            return self.to(*args, **kwargs)

        kwargs["device"] = "cuda"

        return self.to(*args, **kwargs)



    def cpu(self, *args: Any, **kwargs: Any) -> Self:

        ex = torch.tensor((), dtype=self.data.dtype, device=self.data.device).to(

            *args, **kwargs

        )

        if ex.device.type == "cpu":

            return self.to(*args, **kwargs)

        kwargs["device"] = "cpu"

        return self.to(*args, **kwargs)



    def double(self) -> Self:

        return self.to(dtype=torch.double)



    def float(self) -> Self:

        return self.to(dtype=torch.float)



    def half(self) -> Self:

        return self.to(dtype=torch.half)



    def long(self) -> Self:

        return self.to(dtype=torch.long)



    def int(self) -> Self:

        return self.to(dtype=torch.int)



    def short(self) -> Self:

        return self.to(dtype=torch.short)



    def char(self) -> Self:

        return self.to(dtype=torch.int8)



    def byte(self) -> Self:

        return self.to(dtype=torch.uint8)



    @property

    def is_cuda(self) -> bool:

        

        return self.data.is_cuda



    def is_pinned(self) -> bool:

        

        return self.data.is_pinned()





                                                                                 

                                    

def _packed_sequence_init_args(

    data: Tensor,

    batch_sizes: Optional[Tensor] = None,

    sorted_indices: Optional[Tensor] = None,

    unsorted_indices: Optional[Tensor] = None,

) -> tuple[Tensor, Tensor, Optional[Tensor], Optional[Tensor]]:

                                                                               

                                                                             

                                     



    if unsorted_indices is None:

        unsorted_indices = invert_permutation(sorted_indices)



                                                                                 

    if batch_sizes is not None:

                                                                           

        if batch_sizes.device.type != "cpu":

            raise ValueError(

                "batch_sizes should always be on CPU. "

                "Instances of PackedSequence should never be created manually. "

                "They should be instantiated by functions like pack_sequence "

                "and pack_padded_sequences in nn.utils.rnn. "

                "https://pytorch.org/docs/stable/nn.html#torch.nn.utils.rnn.pack_sequence"

            )

        return data, batch_sizes, sorted_indices, unsorted_indices



                                                                                      

    else:

        assert isinstance(data, (list, tuple)) and len(data) == 2

        return data[0], data[1], sorted_indices, unsorted_indices





def _packed_sequence_init(

    data: Tensor,

    batch_sizes: Optional[Tensor] = None,

    sorted_indices: Optional[Tensor] = None,

    unsorted_indices: Optional[Tensor] = None,

) -> PackedSequence:

    data, batch_sizes, sorted_indices, unsorted_indices = _packed_sequence_init_args(

        data, batch_sizes, sorted_indices, unsorted_indices

    )

    return PackedSequence(data, batch_sizes, sorted_indices, unsorted_indices)





def invert_permutation(permutation: Optional[Tensor]) -> Optional[Tensor]:

    

    if permutation is None:

        return None

    output = torch.empty_like(permutation, memory_format=torch.legacy_contiguous_format)

    output.scatter_(

        0, permutation, torch.arange(0, permutation.numel(), device=permutation.device)

    )

    return output





def pack_padded_sequence(

    input: Tensor,

    lengths: Union[Tensor, list[int]],

    batch_first: bool = False,

    enforce_sorted: bool = True,

) -> PackedSequence:

    

    if not isinstance(lengths, torch.Tensor):

        if torch._C._get_tracing_state():

            warnings.warn(

                "pack_padded_sequence has been called with a Python list of "

                "sequence lengths. The tracer cannot track the data flow of Python "

                "values, and it will treat them as constants, likely rendering "

                "the trace incorrect for any other combination of lengths.",

                stacklevel=2,

            )

        lengths = torch.as_tensor(lengths, dtype=torch.int64, device="cpu")

    else:

        lengths = lengths.to(dtype=torch.int64)



    if enforce_sorted:

        sorted_indices = None

    else:

        lengths, sorted_indices = torch.sort(lengths, descending=True)

        sorted_indices = sorted_indices.to(input.device)

        batch_dim = 0 if batch_first else 1

        input = input.index_select(batch_dim, sorted_indices)



    data, batch_sizes = _VF._pack_padded_sequence(input, lengths, batch_first)

    return _packed_sequence_init(data, batch_sizes, sorted_indices, None)





def pad_packed_sequence(

    sequence: PackedSequence,

    batch_first: bool = False,

    padding_value: float = 0.0,

    total_length: Optional[int] = None,

) -> tuple[Tensor, Tensor]:

    

    max_seq_length = sequence.batch_sizes.size(0)

    if total_length is not None:

        if total_length < max_seq_length:

            raise ValueError(

                "Expected total_length to be at least the length "

                "of the longest sequence in input, but got "

                f"total_length={total_length} and max sequence length being {max_seq_length}"

            )

        max_seq_length = total_length

    padded_output, lengths = _VF._pad_packed_sequence(

        sequence.data, sequence.batch_sizes, batch_first, padding_value, max_seq_length

    )

    unsorted_indices = sequence.unsorted_indices

    if unsorted_indices is not None:

        batch_dim = 0 if batch_first else 1

        return (

            padded_output.index_select(batch_dim, unsorted_indices),

            lengths[unsorted_indices.cpu()],

        )

    return padded_output, lengths





                                                                                                              

def pad_sequence(

    sequences: Union[Tensor, list[Tensor]],

    batch_first: bool = False,

    padding_value: float = 0.0,

    padding_side: str = "right",

) -> Tensor:

    

    if not (torch.jit.is_tracing() or torch.jit.is_scripting()):

                                        

        if not isinstance(sequences, Iterable):

            msg = (

                "pad_sequence: Expected iterable for input sequences, but got arg of type: "

                f"{type(sequences)}"

            )

            raise RuntimeError(msg)



                                       

                                                                                           

        sequences = tuple(sequences)                            

    else:

                                                               

        if isinstance(sequences, torch.Tensor):

            sequences = sequences.unbind(0)                            



                                                              

                                                                

    return torch._C._nn.pad_sequence(

        sequences,                          

        batch_first,

        padding_value,

        padding_side,                          

    )





def unpad_sequence(

    padded_sequences: Tensor,

    lengths: Tensor,

    batch_first: bool = False,

) -> list[Tensor]:

    

    unpadded_sequences = []



    if not batch_first:

        padded_sequences.transpose_(0, 1)



    max_length = padded_sequences.shape[1]

    idx = torch.arange(max_length, device=lengths.device)



    for seq, length in zip(padded_sequences, lengths):

        mask = idx < length

        unpacked_seq = seq[mask]

        unpadded_sequences.append(unpacked_seq)



    return unpadded_sequences





def pack_sequence(

    sequences: list[Tensor],

    enforce_sorted: bool = True,

) -> PackedSequence:

    

    lengths = torch.as_tensor([v.size(0) for v in sequences])

    return pack_padded_sequence(

        pad_sequence(sequences), lengths, enforce_sorted=enforce_sorted

    )





def unpack_sequence(packed_sequences: PackedSequence) -> list[Tensor]:

    

    padded_sequences, lengths = pad_packed_sequence(packed_sequences, batch_first=True)

    unpacked_sequences = unpad_sequence(padded_sequences, lengths, batch_first=True)

    return unpacked_sequences

