                          

                    

"""This module implements the user facing API for flex_attention in PyTorch."""



import functools

import inspect

import itertools

import math

import operator

import warnings

from enum import Enum

from typing import Any, Callable, Optional, Union



import torch

from torch import Tensor





try:

    from typing import TypedDict

except ImportError:

    from typing_extensions import TypedDict



try:

    from typing import NotRequired

except ImportError:

    from typing_extensions import NotRequired



from torch._higher_order_ops.flex_attention import flex_attention as flex_attention_hop

from torch._higher_order_ops.utils import _set_compilation_env

from torch._prims_common import DeviceLikeType

from torch.fx.experimental.proxy_tensor import (

    _temp_remove_metadata_torch_function_mode,

    _temp_remove_pre_dispatch_torch_function_mode,

)

from torch.nn.attention._utils import _validate_sdpa_input

from torch.utils._pytree import tree_map_only





                                                                                     

                                                                                

                                                                                        

                                                                             

                                                          

 

                                                                                         

                                                                                        

                                              

 

        

                                                  

                                                   

                                                            

                                                               

 

_FLEX_ATTENTION_DISABLE_COMPILE_DEBUG = False



_WARNINGS_SHOWN: set[str] = set()





def _warn_once(

    warning_id: str, message: str, category: type[Warning] = UserWarning

) -> None:

    

    if warning_id not in _WARNINGS_SHOWN:

        warnings.warn(message, category, stacklevel=2)

        _WARNINGS_SHOWN.add(warning_id)





__all__ = [

    "BlockMask",

    "flex_attention",

    "FlexKernelOptions",

    "create_block_mask",

    "create_mask",

    "create_nested_block_mask",

    "or_masks",

    "and_masks",

    "noop_mask",

]



_score_mod_signature = Callable[[Tensor, Tensor, Tensor, Tensor, Tensor], Tensor]

_mask_mod_signature = Callable[[Tensor, Tensor, Tensor, Tensor], Tensor]





class FlexKernelOptions(TypedDict, total=False):

    



                                

    num_warps: NotRequired[int]

    """Number of warps to use in the CUDA kernel. Higher values may improve performance
    but increase register pressure. Default is determined by autotuning."""



    num_stages: NotRequired[int]

    """Number of pipeline stages in the CUDA kernel. Higher values may improve performance
    but increase shared memory usage. Default is determined by autotuning."""



    BLOCK_M: NotRequired[int]

    """Thread block size for the sequence length dimension of Q in forward pass.
    Must be a power of 2. Common values: 16, 32, 64, 128. Default is determined by autotuning."""



    BLOCK_N: NotRequired[int]

    """Thread block size for the sequence length dimension of K/V in forward pass.
    Must be a power of 2. Common values: 16, 32, 64, 128. Default is determined by autotuning."""



                                                               

    BLOCK_M1: NotRequired[int]

    """Thread block size for Q dimension in backward pass. Use as 'bwd_BLOCK_M1'.
    Default is determined by autotuning."""



    BLOCK_N1: NotRequired[int]

    """Thread block size for K/V dimension in backward pass. Use as 'bwd_BLOCK_N1'.
    Default is determined by autotuning."""



    BLOCK_M2: NotRequired[int]

    """Thread block size for second Q dimension in backward pass. Use as 'bwd_BLOCK_M2'.
    Default is determined by autotuning."""



    BLOCK_N2: NotRequired[int]

    """Thread block size for second K/V dimension in backward pass. Use as 'bwd_BLOCK_N2'.
    Default is determined by autotuning."""



    PRESCALE_QK: NotRequired[bool]

    """Whether to pre-scale QK by 1/sqrt(d) and change of base. This is slightly faster but
    may have more numerical error. Default: False."""



    ROWS_GUARANTEED_SAFE: NotRequired[bool]

    """If True, guarantees that at least one value in each row is not masked out.
    Allows skipping safety checks for better performance. Only set this if you are certain
    your mask guarantees this property. For example, causal attention is guaranteed safe
    because each query has at least 1 key-value to attend to. Default: False."""



    BLOCKS_ARE_CONTIGUOUS: NotRequired[bool]

    """If True, guarantees that all blocks in the mask are contiguous.
    Allows optimizing block traversal. For example, causal masks would satisfy this,
    but prefix_lm + sliding window would not. Default: False."""



    WRITE_DQ: NotRequired[bool]

    """Controls whether gradient scatters are done in the DQ iteration loop of the backward pass.
    Setting this to False will force this to happen in the DK loop which depending on your
    specific score_mod and mask_mod might be faster. Default: True."""



    FORCE_USE_FLEX_ATTENTION: NotRequired[bool]

    """If True, forces the use of the flex attention kernel instead of potentially using
    the more optimized flex-decoding kernel for short sequences. This can be a helpful
    option for debugging. Default: False."""



    USE_TMA: NotRequired[bool]

    """Whether to use Tensor Memory Accelerator (TMA) on supported hardware.
    This is experimental and may not work on all hardware, currently specific
    to NVIDIA GPUs Hopper+. Default: False."""



                           

    kpack: NotRequired[int]

    """ROCm-specific kernel packing parameter."""



    matrix_instr_nonkdim: NotRequired[int]

    """ROCm-specific matrix instruction non-K dimension."""



    waves_per_eu: NotRequired[int]

    """ROCm-specific waves per execution unit."""





class _ModificationType(Enum):

    



    SCORE_MOD = 1

    MASK_MOD = 2

    UNKNOWN = 3





def _get_mod_type(fn: Callable) -> _ModificationType:

    

    num_positional_args = sum(

        1

        for param in inspect.signature(fn).parameters.values()

        if param.default == inspect.Parameter.empty

    )

    assert num_positional_args == 5 or num_positional_args == 4

    if num_positional_args == 5:

        return _ModificationType.SCORE_MOD

    elif num_positional_args == 4:

        return _ModificationType.MASK_MOD

    else:

        return _ModificationType.UNKNOWN





                                                       

def _vmap_for_bhqkv(

    fn: Callable,

    prefix: tuple[Optional[int], ...],

    suffix: tuple[Optional[int], ...] = (),

    out_dims: Union[int, list[Optional[int]]] = 0,

    group_dim: bool = False,

):

    

                                                                                   

    dimensions: list[tuple[None | int, None | int, None | int, None | int]] = []

    dimensions = [

        (None, None, None, 0),

        (None, None, 0, None),

        (None, 0, None, None),

    ]



    if group_dim:

        dimensions += [

            (None, 0, None, None),

        ]



    dimensions += [

        (0, None, None, None),

    ]



    for dims in dimensions:

        fn = torch.vmap(fn, in_dims=prefix + dims + suffix, out_dims=out_dims)                          

    return fn





def _identity(

    score: Tensor,

    batch: Tensor,

    head: Tensor,

    token_q: Tensor,

    token_kv: Tensor,

) -> Tensor:

    return score





def noop_mask(

    batch: Tensor,

    head: Tensor,

    token_q: Tensor,

    token_kv: Tensor,

) -> Tensor:

    

    return batch.new_ones(size=(), dtype=torch.bool, device=batch.device)





_DEFAULT_SPARSE_BLOCK_SIZE = 128

_LARGE_SPARSE_BLOCK_SIZE = 1 << 30





def _ordered_to_dense(num_blocks_in_row: Tensor, col_indices: Tensor):

    num_rows = col_indices.shape[-2]

    num_cols = col_indices.shape[-1]

    batch_dims = num_blocks_in_row.shape[:-1]

    device = num_blocks_in_row.device



    def create_dense_one(kv_num_blocks, kv_indices):

        dense_mask = kv_indices.new_zeros(num_rows, num_cols + 1, dtype=torch.int32)



        row_indices = torch.arange(num_rows, dtype=torch.int, device=device).unsqueeze(

            -1

        )

        col_range = torch.arange(num_cols, dtype=torch.int, device=device)

        index_mask = col_range < kv_num_blocks.unsqueeze(-1)



                                              

        valid_indices = torch.where(index_mask, kv_indices, num_cols)



                                                                

        dense_mask[row_indices, valid_indices] = dense_mask.new_ones(())

        return dense_mask[:, :num_cols].contiguous()



    create_dense_batched = create_dense_one

    for _ in range(len(batch_dims)):

        create_dense_batched = torch.vmap(create_dense_batched, in_dims=(0, 0))



    out = create_dense_batched(num_blocks_in_row, col_indices)

    return out





def _dense_to_ordered(dense_mask) -> tuple[Tensor, Tensor]:

    dense_mask = dense_mask.to(dtype=torch.int32)

    num_blocks_in_row = dense_mask.sum(dim=-1)

    col_indices = torch.argsort(dense_mask, dim=-1, descending=True, stable=True)

    return (

        num_blocks_in_row.to(torch.int32, memory_format=torch.contiguous_format),

        col_indices.to(torch.int32, memory_format=torch.contiguous_format),

    )





def _transpose_ordered(num_blocks_in_row: Tensor, col_indices: Tensor):

    dense = _ordered_to_dense(num_blocks_in_row, col_indices)

    return _dense_to_ordered(dense.transpose(-2, -1))





def _adjust_num_blocks_and_indices(

    num_blocks: Tensor,

    indices: Tensor,

    new_num_rows: int,

    new_num_cols: int,

):

    indices = indices[:, :, :new_num_rows, :new_num_cols]

    num_blocks = num_blocks[:, :, :new_num_rows]

    num_blocks = torch.where(num_blocks < new_num_cols, num_blocks, new_num_cols)

    num_blocks = torch.sum(indices < num_blocks[:, :, :, None], dim=-1).to(torch.int32)

    return num_blocks, indices





class BlockMask:

    



    seq_lengths: tuple[int, int]

    kv_num_blocks: Tensor

    kv_indices: Tensor

    full_kv_num_blocks: Optional[Tensor]

    full_kv_indices: Optional[Tensor]

    q_num_blocks: Optional[Tensor]

    q_indices: Optional[Tensor]

    full_q_num_blocks: Optional[Tensor]

    full_q_indices: Optional[Tensor]

    BLOCK_SIZE: tuple[int, int]

    mask_mod: _mask_mod_signature



    def __init__(

        self,

        seq_lengths: tuple[int, int],

        kv_num_blocks: Tensor,

        kv_indices: Tensor,

        full_kv_num_blocks: Optional[Tensor],

        full_kv_indices: Optional[Tensor],

        q_num_blocks: Optional[Tensor],

        q_indices: Optional[Tensor],

        full_q_num_blocks: Optional[Tensor],

        full_q_indices: Optional[Tensor],

        BLOCK_SIZE: tuple[int, int],

        mask_mod: _mask_mod_signature,

    ):

        if kv_indices.dim() < 2:

            raise RuntimeError("BlockMask must have at least 2 dimensions")

        assert kv_num_blocks is not None, "kv_num_blocks must be provided"

        assert kv_indices is not None, "kv_indices must be provided"

        assert (full_kv_num_blocks is None) == (full_kv_indices is None), (

            "full_kv_num_blocks and full_kv_indices must be both provided or omitted"

        )

        assert (full_q_num_blocks is None) == (full_q_indices is None), (

            "full_q_num_blocks and full_q_indices must be both provided or omitted"

        )



        self.seq_lengths = seq_lengths

        self.kv_num_blocks = kv_num_blocks

        self.kv_indices = kv_indices

        self.full_kv_num_blocks = full_kv_num_blocks

        self.full_kv_indices = full_kv_indices

        self.q_num_blocks = q_num_blocks

        self.q_indices = q_indices

        self.full_q_num_blocks = full_q_num_blocks

        self.full_q_indices = full_q_indices

        self.BLOCK_SIZE = BLOCK_SIZE

        self.mask_mod = mask_mod



    @classmethod

    def from_kv_blocks(

        cls,

        kv_num_blocks: Tensor,

        kv_indices: Tensor,

        full_kv_num_blocks: Optional[Tensor] = None,

        full_kv_indices: Optional[Tensor] = None,

        BLOCK_SIZE: Union[int, tuple[int, int]] = _DEFAULT_SPARSE_BLOCK_SIZE,

        mask_mod: Optional[_mask_mod_signature] = None,

        seq_lengths: Optional[tuple[int, int]] = None,

        compute_q_blocks: bool = True,

    ):

        

        if kv_indices.dim() < 2:

            raise RuntimeError("BlockMask must have at least 2 dimensions")



        assert (full_kv_num_blocks is None) == (full_kv_indices is None), (

            "full_kv_num_blocks and full_kv_indices must be both provided or omitted"

        )



                                             

        if compute_q_blocks:

            q_num_blocks, q_indices = _transpose_ordered(kv_num_blocks, kv_indices)

            if full_kv_num_blocks is not None:

                assert full_kv_indices is not None

                full_q_num_blocks, full_q_indices = _transpose_ordered(

                    full_kv_num_blocks, full_kv_indices

                )

            else:

                full_q_num_blocks, full_q_indices = None, None

        else:

            q_num_blocks, q_indices = None, None

            full_q_num_blocks, full_q_indices = None, None



        if isinstance(BLOCK_SIZE, int):

            BLOCK_SIZE = (BLOCK_SIZE, BLOCK_SIZE)



        mask_mod = mask_mod if mask_mod is not None else noop_mask

        if seq_lengths is None:

            q_length = kv_indices.shape[-2] * BLOCK_SIZE[0]

            kv_length = kv_indices.shape[-1] * BLOCK_SIZE[1]

            seq_lengths = (q_length, kv_length)



        return cls(

            seq_lengths=seq_lengths,

            kv_num_blocks=kv_num_blocks,

            kv_indices=kv_indices,

            full_kv_num_blocks=full_kv_num_blocks,

            full_kv_indices=full_kv_indices,

            q_num_blocks=q_num_blocks,

            q_indices=q_indices,

            full_q_num_blocks=full_q_num_blocks,

            full_q_indices=full_q_indices,

            BLOCK_SIZE=BLOCK_SIZE,

            mask_mod=mask_mod,

        )



    def as_tuple(self, flatten: bool = True):

        

        if flatten:

            block_size = (self.BLOCK_SIZE[0], self.BLOCK_SIZE[1])                            

            seq_lengths = (self.seq_lengths[0], self.seq_lengths[1])                            

        else:

            block_size = (self.BLOCK_SIZE,)                            

            seq_lengths = (self.seq_lengths,)                            



        return (

            *seq_lengths,

            self.kv_num_blocks,

            self.kv_indices,

            self.full_kv_num_blocks,

            self.full_kv_indices,

            self.q_num_blocks,

            self.q_indices,

            self.full_q_num_blocks,

            self.full_q_indices,

            *block_size,

            self.mask_mod,

        )



    @property

    def shape(self):

        *batch_dims, _, _ = self.kv_indices.shape

        return tuple(batch_dims) + self.seq_lengths



    def __str__(self):

        s = f"BlockMask(shape={self.shape}, sparsity={self.sparsity():.2f}%, \n"

        mask_str = self.to_string().strip()

        s += mask_str

        s += "\n)"

        return s



    def __getitem__(self, index) -> "BlockMask":

        

        new_kv_num_blocks = self.kv_num_blocks[index]

        new_kv_indices = self.kv_indices[index]

        if self.full_kv_num_blocks is not None:

            assert self.full_kv_indices is not None

            new_full_kv_num_blocks = self.full_kv_num_blocks[index]

            new_full_kv_indices = self.full_kv_indices[index]

        else:

            new_full_kv_num_blocks = None

            new_full_kv_indices = None

        return BlockMask.from_kv_blocks(

            new_kv_num_blocks,

            new_kv_indices,

            new_full_kv_num_blocks,

            new_full_kv_indices,

            BLOCK_SIZE=self.BLOCK_SIZE,

            mask_mod=None,

            seq_lengths=self.seq_lengths,

            compute_q_blocks=self.q_indices is not None,

        )



    def __repr__(self):

        def shape_or_none(x: Optional[torch.Tensor]):

            return x.shape if x is not None else None



        return (

            f"BlockMask(\n"

            f"    kv_num_blocks={self.kv_num_blocks.shape},\n"

            f"    kv_indices={self.kv_indices.shape},\n"

            f"    full_kv_num_blocks={shape_or_none(self.full_kv_num_blocks)},\n"

            f"    full_kv_indices={shape_or_none(self.full_kv_indices)},\n"

            f"    q_num_blocks={shape_or_none(self.q_num_blocks)},\n"

            f"    q_indices={shape_or_none(self.q_indices)},\n"

            f"    full_q_num_blocks={shape_or_none(self.full_q_num_blocks)},\n"

            f"    full_q_indices={shape_or_none(self.full_q_indices)},\n"

            f"    BLOCK_SIZE={self.BLOCK_SIZE},\n"

            f"    shape={self.shape},\n"

            f"    sparsity={self.sparsity():.2f}%,\n"

            f"    mask_mod={self.mask_mod.__name__ if hasattr(self.mask_mod, '__name__') else self.mask_mod}\n"

            f")"

        )



    def _adjust(self, new_q_len: int, new_kv_len: int):

        new_num_rows = (new_q_len + self.BLOCK_SIZE[0] - 1) // self.BLOCK_SIZE[0]

        new_num_cols = (new_kv_len + self.BLOCK_SIZE[1] - 1) // self.BLOCK_SIZE[1]

        new_kv_num_blocks, new_kv_indices = _adjust_num_blocks_and_indices(

            self.kv_num_blocks, self.kv_indices, new_num_rows, new_num_cols

        )

        if self.full_kv_num_blocks is not None:

            assert self.full_kv_indices is not None

            (

                new_full_kv_num_blocks,

                new_full_kv_indices,

            ) = _adjust_num_blocks_and_indices(

                self.full_kv_num_blocks,

                self.full_kv_indices,

                new_num_rows,

                new_num_cols,

            )

        else:

            new_full_kv_num_blocks = None

            new_full_kv_indices = None

        return self.from_kv_blocks(

            new_kv_num_blocks,

            new_kv_indices,

            new_full_kv_num_blocks,

            new_full_kv_indices,

            self.BLOCK_SIZE,

            self.mask_mod,

        )



    def numel(self):

        

        shape = self.shape



        def _prod(xs):

            return functools.reduce(operator.mul, xs, 1)



        return _prod(shape)



    def sparsity(self) -> float:

        

        total_size = self.numel()

        computed_blocks = self.kv_num_blocks.sum()

        if self.full_kv_num_blocks is not None:

            computed_blocks += self.full_kv_num_blocks.sum()



        computed_size = computed_blocks.item() * self.BLOCK_SIZE[0] * self.BLOCK_SIZE[1]

        dense_ratio = computed_size / total_size

        return 100 * (1 - dense_ratio)



    def to_dense(self) -> Tensor:

        

        partial_dense = _ordered_to_dense(self.kv_num_blocks, self.kv_indices)

        if self.full_kv_num_blocks is not None:

            assert self.full_kv_indices is not None

            return partial_dense | _ordered_to_dense(

                self.full_kv_num_blocks, self.full_kv_indices

            )

        return partial_dense



    def to_string(self, grid_size=(20, 20), limit=4):

        

        dense_mask = self.to_dense()

        *batch_dims, num_rows, num_cols = dense_mask.shape

        if isinstance(grid_size, int):

            max_rows = grid_size

            max_cols = grid_size

        elif grid_size == -1:

            max_rows = num_rows

            max_cols = num_cols

        else:

            max_rows, max_cols = grid_size



        def create_block_vis(*batch_idx):

            descriptors = []



            descriptors.append(f"{batch_idx}")



            vis = ", ".join(reversed(descriptors)) + "\n"



            def summarize_section(section):

                percentage = section.float().mean().item()

                if percentage == 1:

                    return "█"

                elif percentage == 0:

                    return " "

                else:

                    return "░"



            def cdiv(a, b):

                return (a + (b - 1)) // b



            row_step = max(1, cdiv(num_rows, max_rows))

            col_step = max(1, cdiv(num_cols, max_cols))



            for r in range(0, num_rows, row_step):

                for c in range(0, num_cols, col_step):

                    cur_mask = dense_mask

                    for idx in batch_idx:

                        cur_mask = cur_mask[idx]

                    char = summarize_section(

                        cur_mask[r : r + row_step, c : c + col_step]

                    )

                    vis += char * 2

                vis += "\n"

            return vis



        total_vis = []

        for idx, batch_idx in enumerate(

            itertools.product(*[range(i) for i in batch_dims])

        ):

            if idx == limit:

                total_vis.append("...")

                total_vis.append("To print out more, set BlockMask.to_string(limit=N)")

                total_vis.append(

                    "You can also index (BlockMask[batch, head]) to choose a specific batch or head"

                )

                break

            block_vis = create_block_vis(*batch_idx)

            total_vis.append(block_vis)



        return "\n".join(total_vis)



    def to(self, device: Union[torch.device, str]) -> "BlockMask":

        

        mapped_attributes = tree_map_only(

            torch.Tensor,

            lambda x: x.to(device),

            self.as_tuple(flatten=False),

        )

        return BlockMask(*mapped_attributes)





def _broadcast_to_dim(x, dim):

    while x.dim() < dim:

        x = x.unsqueeze(0)

    return x





def _round_up_to_multiple(x, multiple):

    return (x + multiple - 1) // multiple * multiple





def _convert_mask_to_block_mask(

    mask: Tensor,

    Q_BLOCK_SIZE=_DEFAULT_SPARSE_BLOCK_SIZE,

    KV_BLOCK_SIZE=_DEFAULT_SPARSE_BLOCK_SIZE,

    separate_full_blocks: bool = False,

) -> tuple[Tensor, Optional[Tensor]]:

    assert mask.dtype == torch.bool

    mask = _broadcast_to_dim(mask, 4)



    def padding_needed_for_multiple(x, multiple):

        return _round_up_to_multiple(x, multiple) - x



    mask = torch.nn.functional.pad(

        mask,

        (

            0,

            padding_needed_for_multiple(mask.shape[-1], KV_BLOCK_SIZE),

            0,

            padding_needed_for_multiple(mask.shape[-2], Q_BLOCK_SIZE),

        ),

    )

    B, H, Q, KV = mask.shape

    assert Q % Q_BLOCK_SIZE == 0

    assert KV % KV_BLOCK_SIZE == 0

    mask = mask.view(

        B, H, Q // Q_BLOCK_SIZE, Q_BLOCK_SIZE, KV // KV_BLOCK_SIZE, KV_BLOCK_SIZE

    )                                                                           

    mask = mask.permute(

        0, 1, 2, 4, 3, 5

    )                                                                           

    mask_block_sum = mask.sum(

        dim=[-2, -1]

    )                                              

    if separate_full_blocks:

        full_block_sum = Q_BLOCK_SIZE * KV_BLOCK_SIZE

        full_blocks = mask_block_sum == full_block_sum

        partial_blocks = (mask_block_sum > 0) & (mask_block_sum < full_block_sum)

        partial_blocks = partial_blocks.to(dtype=torch.int8)

        full_blocks = full_blocks.to(dtype=torch.int8)

        return partial_blocks, full_blocks

    else:

        partial_blocks = mask_block_sum > 0

        partial_blocks = partial_blocks.to(dtype=torch.int8)

        return partial_blocks, None





def or_masks(*mask_mods: _mask_mod_signature) -> _mask_mod_signature:

    

    if not all(callable(arg) for arg in mask_mods):

        raise RuntimeError(f"All inputs should be callable mask_mods: {mask_mods}")



    def or_mask(b, h, q_idx, kv_idx):

        result = b.new_zeros((), dtype=torch.bool)

        for mask in mask_mods:

            result = result | mask(b, h, q_idx, kv_idx)

        return result



    return or_mask





def and_masks(*mask_mods: _mask_mod_signature) -> _mask_mod_signature:

    

    if not all(callable(arg) for arg in mask_mods):

        raise RuntimeError(f"All inputs should be callable mask_mods: {mask_mods}")



    def and_mask(b, h, q_idx, kv_idx):

        result = b.new_ones((), dtype=torch.bool)

        for mask in mask_mods:

            result = result & mask(b, h, q_idx, kv_idx)

        return result



    return and_mask





def _convert_block_mask_to_mask(

    block_mask,

    KV_BLOCK_SIZE=_DEFAULT_SPARSE_BLOCK_SIZE,

    Q_BLOCK_SIZE=_DEFAULT_SPARSE_BLOCK_SIZE,

) -> Tensor:

    assert block_mask.dim() == 4

    B, H, Q, KV = block_mask.shape

    block_mask = block_mask.expand(Q_BLOCK_SIZE, KV_BLOCK_SIZE, *block_mask.shape)

    block_mask = block_mask.permute(2, 3, 4, 0, 5, 1).reshape(

        B, H, Q * Q_BLOCK_SIZE, KV * KV_BLOCK_SIZE

    )

    return block_mask





def _create_sparse_block_from_block_mask(

    block_mask: tuple[Tensor, Optional[Tensor]],

    mask_mod: Optional[Callable],

    seq_lengths: tuple[int, int],

    Q_BLOCK_SIZE: int = _DEFAULT_SPARSE_BLOCK_SIZE,

    KV_BLOCK_SIZE: int = _DEFAULT_SPARSE_BLOCK_SIZE,

) -> BlockMask:

    partial_blocks, full_blocks = block_mask



    partial_bm = _dense_to_ordered(partial_blocks)

    if full_blocks is not None:

        full_bm: tuple[Optional[Tensor], Optional[Tensor]] = _dense_to_ordered(

            full_blocks

        )

    else:

        full_bm = (None, None)



    return BlockMask.from_kv_blocks(

        partial_bm[0],

        partial_bm[1],

        full_bm[0],

        full_bm[1],

        BLOCK_SIZE=(Q_BLOCK_SIZE, KV_BLOCK_SIZE),

        mask_mod=mask_mod,

        seq_lengths=seq_lengths,

    )





def create_mask(

    mod_fn: Union[_score_mod_signature, _mask_mod_signature],

    B: Optional[int],

    H: Optional[int],

    Q_LEN: int,

    KV_LEN: int,

    device: DeviceLikeType = "cuda",

) -> Tensor:

    

    if B is None:

        B = 1

    if H is None:

        H = 1

    b = torch.arange(0, B, device=device)

    h = torch.arange(0, H, device=device)

    m = torch.arange(0, Q_LEN, device=device)

    n = torch.arange(0, KV_LEN, device=device)

    mod_type = _get_mod_type(mod_fn)



    from torch._dynamo._trace_wrapped_higher_order_op import TransformGetItemToIndex



    with TransformGetItemToIndex():

        if mod_type == _ModificationType.SCORE_MOD:

            score_mod = mod_fn

            score_mod = _vmap_for_bhqkv(score_mod, prefix=(0,))                        

            out = score_mod(torch.zeros(B, H, Q_LEN, KV_LEN, device=device), b, h, m, n)

            mask = torch.where(torch.isneginf(out), False, True)

            return mask

        elif mod_type == _ModificationType.MASK_MOD:

            mask_mod = mod_fn

            mask_mod = _vmap_for_bhqkv(mask_mod, prefix=())

            mask = mask_mod(b, h, m, n)

            return mask

        else:

            raise AssertionError





def create_block_mask(

    mask_mod: _mask_mod_signature,

    B: Optional[int],

    H: Optional[int],

    Q_LEN: int,

    KV_LEN: int,

    device: DeviceLikeType = "cuda",

    BLOCK_SIZE: Union[int, tuple[int, int]] = _DEFAULT_SPARSE_BLOCK_SIZE,

    _compile=False,

) -> BlockMask:

    

    mod_type = _get_mod_type(mask_mod)

    assert mod_type == _ModificationType.MASK_MOD, (

        f"create-block_mask requires a mask_mod function! Got {mask_mod}"

    )

    if B is None:

        B = 1

    if H is None:

        H = 1

    if isinstance(BLOCK_SIZE, int):

        Q_BLOCK_SIZE = BLOCK_SIZE

        KV_BLOCK_SIZE = BLOCK_SIZE

    else:

        Q_BLOCK_SIZE, KV_BLOCK_SIZE = BLOCK_SIZE



    if _compile:

        warnings.warn(

            "_compile flag on create_block_mask was originally added to work around a torch.compile limitation. That limitation has since been addressed. So, to compile create_block_mask, we suggest doing torch.compile(create_block_mask). This still works for now, but will be removed in the future.",

            DeprecationWarning,

        )

        return torch.compile(create_block_mask)(

            mask_mod, B, H, Q_LEN, KV_LEN, device, BLOCK_SIZE

        )



    mask_tensor = create_mask(mask_mod, B, H, Q_LEN, KV_LEN, device)

    partial_block_mask, full_block_mask = _convert_mask_to_block_mask(

        mask_tensor,

        Q_BLOCK_SIZE=Q_BLOCK_SIZE,

        KV_BLOCK_SIZE=KV_BLOCK_SIZE,

        separate_full_blocks=True,

    )

    block_mask = _create_sparse_block_from_block_mask(

        (partial_block_mask, full_block_mask),

        mask_mod,

        (Q_LEN, KV_LEN),

        Q_BLOCK_SIZE,

        KV_BLOCK_SIZE,

    )

    return block_mask





def _create_empty_block_mask(query: Tensor, key: Tensor) -> BlockMask:

    

    device = query.device

    return BlockMask.from_kv_blocks(

        kv_num_blocks=torch.ones([1, 1, 1], dtype=torch.int32, device=device),

        kv_indices=torch.zeros([1, 1, 1, 1], dtype=torch.int32, device=device),

        BLOCK_SIZE=_LARGE_SPARSE_BLOCK_SIZE,

        seq_lengths=(1, 1),

    )





def _nested_mod_func_adapter(

    orig_mod_func: Union[_score_mod_signature, _mask_mod_signature],

    q_nt: torch.Tensor,

    kv_nt: torch.Tensor,

    is_score_mod: bool,

) -> Union[_score_mod_signature, _mask_mod_signature]:

    



                                                                               

                                                            

    def _build_seq_idx(offsets, total_length):

        range_tensor = torch.arange(

            total_length, device=offsets.device, dtype=torch.int32

        )



                                                              

                                                                                    

                                                                                 

        seq_idx = torch.searchsorted(offsets, range_tensor, right=True) - 1

        return seq_idx



    q_offsets = q_nt._offsets                              

    kv_offsets = kv_nt._offsets                              

    q_seq_idx = _build_seq_idx(q_offsets, q_nt._values.shape[q_nt._ragged_idx - 1])                              

    if q_nt is kv_nt:

        kv_seq_idx = q_seq_idx

    else:

                              

        kv_seq_idx = _build_seq_idx(

            kv_offsets,

            kv_nt._values.shape[kv_nt._ragged_idx - 1],                              

        )



                                                                              

                                                                           

                                                                        

                                                                        

                                                       

    if is_score_mod:



        def nt_score_mod(score, b, h, q_idx, kv_idx):

            b_nested = q_seq_idx[q_idx]

            q_nested = q_idx - q_offsets[q_seq_idx[q_idx]]

            kv_nested = kv_idx - kv_offsets[kv_seq_idx[kv_idx]]

            is_same_sequence = q_seq_idx[q_idx] == kv_seq_idx[kv_idx]

            return torch.where(

                is_same_sequence,

                orig_mod_func(score, b_nested, h, q_nested, kv_nested),                          

                                                      

                float("-inf"),

            )



        return nt_score_mod

    else:



        def nt_mask_mod(b, h, q_idx, kv_idx):

            b_nested = q_seq_idx[q_idx]

            q_nested = q_idx - q_offsets[q_seq_idx[q_idx]]

            kv_nested = kv_idx - kv_offsets[kv_seq_idx[kv_idx]]

                                                  

            is_same_sequence = q_seq_idx[q_idx] == kv_seq_idx[kv_idx]

            return orig_mod_func(b_nested, h, q_nested, kv_nested) & is_same_sequence                          



        return nt_mask_mod





def create_nested_block_mask(

    mask_mod: _mask_mod_signature,

    B: Optional[int],

    H: Optional[int],

    q_nt: torch.Tensor,

    kv_nt: Optional[torch.Tensor] = None,

    BLOCK_SIZE: Union[int, tuple[int, int]] = _DEFAULT_SPARSE_BLOCK_SIZE,

    _compile=False,

) -> BlockMask:

    

                                                   

    if kv_nt is None:

        kv_nt = q_nt

    if q_nt.device != kv_nt.device:

        raise ValueError(

            "create_nested_block_mask(): Expected q_nt and kv_nt to be on the same device"

        )

    return create_block_mask(

        _nested_mod_func_adapter(mask_mod, q_nt, kv_nt, is_score_mod=False),                          

        B,

        H,

        q_nt._values.shape[q_nt._ragged_idx - 1],                              

        kv_nt._values.shape[kv_nt._ragged_idx - 1],                              

        device=q_nt.device,                          

                                                                       

                                                  

        BLOCK_SIZE=BLOCK_SIZE,

        _compile=_compile,

    )





def _apply_kernel_options(

    query: Tensor, key: Tensor, value: Tensor, return_lse: bool, kernel_options

):

    kernel_options = {} if kernel_options is None else dict(kernel_options)



    kernel_options.setdefault("PRESCALE_QK", False)

    kernel_options.setdefault("ROWS_GUARANTEED_SAFE", False)

    kernel_options.setdefault("BLOCKS_ARE_CONTIGUOUS", False)

                                                                                               

    kernel_options.setdefault("WRITE_DQ", True)



                                                                                     

    assert "OUTPUT_LOGSUMEXP" not in kernel_options

    kernel_options["OUTPUT_LOGSUMEXP"] = True

    if not return_lse:

                                                                                              

                                           

        output_logsumexp = torch.is_grad_enabled()

        kernel_options["OUTPUT_LOGSUMEXP"] = output_logsumexp

        any_inputs_on_cpu_device = (

            query.device.type == "cpu"

            or key.device.type == "cpu"

            or value.device.type == "cpu"

        )

        if any_inputs_on_cpu_device:

                                                                                    

                                                           

            kernel_options["OUTPUT_LOGSUMEXP"] = False



    return kernel_options





def _validate_embed_dim(query: Tensor, key: Tensor, value: Tensor):

    if query.size(-1) != key.size(-1):

        raise ValueError(

            f"Expect query and key/value to have the same embedding dimension "

            f"but got E={query.size(-1)} and E={key.size(-1)}."

        )





def _validate_device(query: Tensor, key: Tensor, value: Tensor):

    

    supported_devices = {"cuda", "cpu", "xpu", "hpu"}

    if query.device.type not in supported_devices:

        raise ValueError(

            "FlexAttention is only supported on CUDA, CPU or HPU devices. "

            f"Found input tensors on {query.device.type} device."

        )





def _validate_nestedness(query: Tensor, key: Tensor, value: Tensor):

                                                            

    if query.is_nested != key.is_nested or key.is_nested != value.is_nested:

        raise ValueError(

            "FlexAttention does not support mixed nested tensor / non-nested tensor inputs. "

            "Please file an issue requesting this if it is important to you."

        )



    if (

        (query.is_nested and query._lengths is not None)                              

        or (key.is_nested and key._lengths is not None)                              

        or (value.is_nested and value._lengths is not None)                              

    ):

        raise ValueError(

            "FlexAttention does not support nested tensors that are non-contiguous with holes. "

            "Please file an issue requesting this if it is important to you."

        )





def _enforce_mem_layouts(

    query: Tensor, key: Tensor, value: Tensor

) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    



    def is_row_major(tensor: Tensor) -> bool:

        return tensor.stride()[-1] == 1



    def is_col_major(tensor: Tensor) -> bool:

        return tensor.stride()[-2] == 1



                                                                                                            

                                                                         

                                                                

                                                                           

                                                           

                                                                                                

    fp8_dtypes = (

        torch.float8_e4m3fn,

        torch.float8_e5m2,

    )

    gemm_precision = query.dtype



    should_enforce_mem_layout = (

        gemm_precision in fp8_dtypes

        and torch.version.cuda is not None

        and torch.cuda.get_device_capability("cuda") >= (8, 9)

        and torch.cuda.get_device_capability("cuda") < (10, 0)

    )

    if not should_enforce_mem_layout:

        return query, key, value



                                                                                            

    if not is_row_major(query):

        query = query.contiguous()



                                                                                                    

                                                                                                         

    if not is_row_major(key):

        key = key.contiguous()



                                                                                                           

    if not is_col_major(value):

        value = value.transpose(-2, -1).contiguous().transpose(-2, -1)

    return query, key, value





def flex_attention(

    query: Tensor,

    key: Tensor,

    value: Tensor,

    score_mod: Optional[_score_mod_signature] = None,

    block_mask: Optional[BlockMask] = None,

    scale: Optional[float] = None,

    enable_gqa: bool = False,

    return_lse: bool = False,

    kernel_options: Optional[FlexKernelOptions] = None,

) -> Union[Tensor, tuple[Tensor, Tensor]]:

    

                                 

    _validate_sdpa_input(query, key, value)

    _validate_embed_dim(query, key, value)

    _validate_device(query, key, value)

    _validate_nestedness(query, key, value)

    query, key, value = _enforce_mem_layouts(query, key, value)

    if query.dim() != 4 or key.dim() != 4 or value.dim() != 4:

        raise NotImplementedError("NYI: query, key, and value must be 4D tensors")

    if (not enable_gqa) and query.size(-3) != key.size(-3):

        raise ValueError(

            f"Expect query and key/value to have the same number of heads "

            f"but got Hq={query.size(-3)} and Hkv={key.size(-3)}. "

            f"Try setting enable_gqa=True for GQA."

        )

    if enable_gqa:

        Hq = query.size(1)

        Hkv = key.size(1)

        if Hq % Hkv != 0:

            raise ValueError(

                f"Expect number of query heads to be a multiple of kv heads for GQA "

                f"but got Hq={Hq} and Hkv={Hkv}."

            )

    if query.size(0) != key.size(0):

        if block_mask is None:

            raise ValueError(

                f"Expect query and key/value to have the same batch size, "

                f"or non-none block_mask, "

                f"but got block_mask=None, Bq={query.size(0)}, and Bkv={key.size(0)}."

            )



        if block_mask.kv_num_blocks.size(0) != query.size(0):

            raise ValueError(

                f"Expect query and key/value to have the same batch size, "

                f"or block_mask and query to have the same batch size, "

                f"but got Bq={query.size(0)}, Bkv={key.size(0)}, B_block_mask={block_mask.kv_num_blocks.size(0)}."

            )



    if score_mod is None:

        score_mod = _identity

    elif query.is_nested:

                                                                                           

        kv = (

            query

            if query.size(query._ragged_idx) == key.size(query._ragged_idx)                              

            else key

        )

        score_mod = _nested_mod_func_adapter(score_mod, query, kv, is_score_mod=True)                            



    if block_mask is None:

        block_mask = _create_empty_block_mask(query, key)



    if (

        block_mask.BLOCK_SIZE[0] == _LARGE_SPARSE_BLOCK_SIZE

        and block_mask.BLOCK_SIZE[1] == _LARGE_SPARSE_BLOCK_SIZE

    ):

                                                                                      

        pass

    elif query.is_nested:

        if block_mask.shape[-2] != query._values.size(query._ragged_idx - 1):                              

            raise RuntimeError(

                f"block_mask of shape {block_mask.shape} is not compatible with nested tensor input "

                f"with total sequence length of {query._values.size(query._ragged_idx - 1)}"                              

            )

    else:

        block_mask_q_len = block_mask.shape[-2]

        block_mask_kv_len = block_mask.shape[-1]

        if query.size(-2) > block_mask_q_len or key.size(-2) > block_mask_kv_len:

            raise ValueError(

                f"block_mask was created for block_mask.shape={block_mask.shape} but got q_len={query.size(-2)} and kv_len={key.size(-2)}. "

                "As the block mask was created for a smaller length than you're using it for, you likely need to create a new block mask."

            )

        elif (

            query.size(-2) < block_mask_q_len and key.size(-2) <= block_mask_kv_len

        ) or (query.size(-2) <= block_mask_q_len and key.size(-2) < block_mask_kv_len):

            raise ValueError(

                f"block_mask was created for block_mask.shape={block_mask.shape} but got q_len={query.size(-2)} and kv_len={key.size(-2)}. "

                "As the block mask was created for a larger length than you're using it for, you can either 1. create a new block mask with the correct length, or 2. 'adjust' the existing block mask to the correct length by calling block_mask._adjust(q_len, kv_len). This essentially 'crops' the block mask to the upper left corner, which does not work for all mask_mods!"

            )

        assert query.size(-2) == block_mask_q_len

        assert key.size(-2) == block_mask_kv_len



    if scale is None:

        scale = 1.0 / math.sqrt(query.size(-1))



    if query.device != block_mask.kv_num_blocks.device:                            

        raise RuntimeError(

            f"Expect q/k/v and block_mask to be on the same device "

            f"but got {query.device} and {block_mask.kv_num_blocks.device}."                            

        )



    kernel_options = _apply_kernel_options(

        query,

        key,

        value,

        return_lse,

        kernel_options,

    )



    if torch.compiler.is_dynamo_compiling():

                                                        

        for x in [query, key, value]:

            torch._dynamo.mark_static(x, -3)

            torch._dynamo.mark_static(x, -1)



        out, lse = flex_attention_hop(

            query,

            key,

            value,

            score_mod,

            block_mask.as_tuple(),

            scale,

            kernel_options,                            

        )

        if return_lse:

            return out, lse * math.log(2)

        else:

            return out



    if not _FLEX_ATTENTION_DISABLE_COMPILE_DEBUG:

        _warn_once(

            warning_id="flex_attention_performance",

            message=(

                "flex_attention called without torch.compile() - this will use an unfused implementation that materializes the full scores matrix instead of generating a fused kernel.\n\n"

                "SOLUTION: Use torch.compile(flex_attention)(...)\n\n"

                "If you want to debug your score_mod/mask_mod, you can set:\n"

                "torch.nn.attention.flex_attention._FLEX_ATTENTION_DISABLE_COMPILE_DEBUG = True\n\n"

                "This will allow you to use print statements or breakpoints. Note: This doesn't work with the backwards pass and may produce incorrect results."

            ),

        )



    if not torch._dynamo.is_dynamo_supported():

        raise RuntimeError("flex_attention requires dynamo support")



    from torch._dynamo.backends.debugging import (

        make_eager_backend_with_torch_function_mode,

    )



                                                               

                                                                           

    def _flex_attention_hop_wrapper(*args, **kwargs):

        return flex_attention_hop(*args, **kwargs)



    with _set_compilation_env():

        with torch._dynamo.utils.disable_cache_limit():

            with _temp_remove_pre_dispatch_torch_function_mode():

                with _temp_remove_metadata_torch_function_mode() as metadata_mode:

                    if metadata_mode:

                        backend: Union[str, Callable[..., Any]] = (

                            make_eager_backend_with_torch_function_mode(metadata_mode)

                        )

                    else:

                        backend = "eager"



                    if _FLEX_ATTENTION_DISABLE_COMPILE_DEBUG:

                        flex_fn = _flex_attention_hop_wrapper

                    else:

                        flex_fn = torch.compile(

                            _flex_attention_hop_wrapper, backend=backend, fullgraph=True

                        )



                    out, lse = flex_fn(

                        query,

                        key,

                        value,

                        score_mod,

                        block_mask.as_tuple(),                            

                        scale,

                        kernel_options,

                    )

    if return_lse:

        return out, lse * math.log(2)

    else:

        return out

