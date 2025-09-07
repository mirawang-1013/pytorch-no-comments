                          

import warnings

from collections import namedtuple

from typing import Any, Callable, Optional



import torch

from torch.sparse._semi_structured_conversions import (

    sparse_semi_structured_from_dense_cutlass,

    sparse_semi_structured_to_dense_cutlass,

)

from torch.sparse._semi_structured_ops import (

    fallback_dispatcher,

    semi_sparse_addmm,

    semi_sparse_detach,

    semi_sparse_indices,

    semi_sparse_linear,

    semi_sparse_mm,

    semi_sparse_scaled_mm,

    semi_sparse_t,

    semi_sparse_values,

    semi_sparse_view,

)





__all__ = [

    "SparseSemiStructuredTensor",

    "SparseSemiStructuredTensorCUTLASS",

    "SparseSemiStructuredTensorCUSPARSELT",

    "to_sparse_semi_structured",

]



_SEMI_STRUCTURED_SPARSE_CONFIG = namedtuple(

    "_SEMI_STRUCTURED_SPARSE_CONFIG",

    "sparse_min_rows sparse_min_cols dense_min_rows dense_min_cols",

)





class SparseSemiStructuredTensor(torch.Tensor):

    



    _DEFAULT_ALG_ID: int = 0

    _DTYPE_SHAPE_CONSTRAINTS: dict[torch.dtype, _SEMI_STRUCTURED_SPARSE_CONFIG]

    _FORCE_CUTLASS: bool = False

    _FUSE_TRANSPOSE: bool = False

    _PROTOTYPE_WARNING_SHOWN: bool = False



    BACKEND: str

    SPARSE_DISPATCH: dict[Callable, Callable]



    packed: Optional[torch.Tensor]

    meta: Optional[torch.Tensor]

    packed_t: Optional[torch.Tensor]

    meta_t: Optional[torch.Tensor]

    compressed_swizzled_bitmask: Optional[torch.Tensor]

    fuse_transpose_cusparselt: bool

    alg_id_cusparselt: int



    __slots__ = ["packed", "meta", "packed_t", "meta_t", "compressed_swizzled_bitmask"]



    @staticmethod

    def __new__(                

        cls,

        shape: torch.Size,

        packed: Optional[torch.Tensor],

        meta: Optional[torch.Tensor],

        packed_t: Optional[torch.Tensor],

        meta_t: Optional[torch.Tensor],

        compressed_swizzled_bitmask: Optional[torch.Tensor],

        fuse_transpose_cusparselt: bool = False,

        alg_id_cusparselt: int = 0,

        requires_grad: bool = False,

    ):

        

        if not cls._PROTOTYPE_WARNING_SHOWN:

            warnings.warn(

                (

                    "The PyTorch API of SparseSemiStructuredTensor is in prototype stage "

                    "and will change in the near future. Please open a Github issue "

                    "for features requests and see our documentation on the torch.sparse "

                    "module for further information about the project."

                ),

                UserWarning,

            )

            cls._PROTOTYPE_WARNING_SHOWN = True



                                                                                        

                                                                                                                     

                                                                                                              

            cls._load_dispatch_table()



                                                                                     

            torch._dynamo.allow_in_graph(cls)



        if packed is not None:

            previous_tensor = packed

        elif packed_t is not None:

            previous_tensor = packed_t

        else:

            raise ValueError("At least one of packed or packed_t must be provided")



        tensor = torch.Tensor._make_wrapper_subclass(

            cls,

            shape,

            device=previous_tensor.device,

            dtype=previous_tensor.dtype,

            layout=previous_tensor.layout,

            requires_grad=requires_grad,

        )



        tensor.packed = packed

        tensor.meta = meta

        tensor.packed_t = packed_t

        tensor.meta_t = meta_t

        tensor.compressed_swizzled_bitmask = compressed_swizzled_bitmask

        tensor.fuse_transpose_cusparselt = fuse_transpose_cusparselt

        tensor.alg_id_cusparselt = alg_id_cusparselt

        return tensor



    def __repr__(self) -> str:                          

        assert hasattr(self, "shape")

        return f"{self.__class__.__name__}(shape={self.shape})"



    def __tensor_flatten__(

        self,

    ) -> tuple[list[str], tuple[torch.Size, bool, int, bool]]:

        inner_tensors = list(

            filter(lambda x: getattr(self, x) is not None, self.__slots__)

        )

        tensor_meta = (

            self.shape,

            self.fuse_transpose_cusparselt,

            self.alg_id_cusparselt,

            self.requires_grad,

        )

        return inner_tensors, tensor_meta



    @classmethod

    def __tensor_unflatten__(

        cls,

        inner_tensors,

        tensor_meta: tuple[torch.Size, bool, int, bool],

        outer_size,

        outer_stride,

    ) -> torch.Tensor:

        shape, fuse_transpose_cusparselt, alg_id_cusparselt, requires_grad = tensor_meta

        return cls(

            shape=shape,

            packed=inner_tensors.get("packed", None),

            meta=inner_tensors.get("meta", None),

            packed_t=inner_tensors.get("packed_t", None),

            meta_t=inner_tensors.get("meta_t", None),

            compressed_swizzled_bitmask=inner_tensors.get(

                "compressed_swizzled_bitmask", None

            ),

            fuse_transpose_cusparselt=fuse_transpose_cusparselt,

            alg_id_cusparselt=alg_id_cusparselt,

            requires_grad=requires_grad,

        )



    __torch_function__ = torch._C._disabled_torch_function_impl                            



    @classmethod

    def __torch_dispatch__(cls, func, types, args, kwargs) -> Any:                          

        if func._overloadpacket not in cls.SPARSE_DISPATCH:

            raise NotImplementedError(

                f"{cls.__name__} only supports a specific set of operations, "

                f"can't perform requested op ({func.__name__})"

            )

        return cls.SPARSE_DISPATCH[func._overloadpacket](func, types, args, kwargs)



    @classmethod

    def _load_dispatch_table(cls, custom_dispatch_table=None) -> None:

        

        if getattr(cls, "SPARSE_DISPATCH", None) is None:

            cls.SPARSE_DISPATCH = {

                torch.ops.aten.values: semi_sparse_values,

                torch.ops.aten.indices: semi_sparse_indices,

                torch.ops.aten.is_same_size: fallback_dispatcher,

                torch.ops.aten.detach_: fallback_dispatcher,

                torch.ops.aten.detach: semi_sparse_detach,

                torch.ops.aten.t: semi_sparse_t,

                torch.ops.aten.view: semi_sparse_view,

                torch.ops.aten.mm: semi_sparse_mm,

                torch.ops.aten.matmul: semi_sparse_mm,

                torch.ops.aten.addmm: semi_sparse_addmm,

                torch.ops.aten.linear: semi_sparse_linear,

                torch.ops.aten._to_copy: fallback_dispatcher,

                torch.ops.aten._scaled_mm: semi_sparse_scaled_mm,

            }

            if custom_dispatch_table is not None:

                cls.SPARSE_DISPATCH.update(custom_dispatch_table)



    @classmethod

    def _validate_device_dim_dtype_shape(cls, original_tensor: torch.Tensor) -> None:

        

                      

        if not original_tensor.is_cuda:

            raise RuntimeError(

                f"Error original_tensor.device= {original_tensor.device} is not supported! "

                "Only CUDA tensors are currently supported."

            )



                   

        if original_tensor.dim() != 2:

            raise RuntimeError(

                f"Error original_tensor.dim = {original_tensor.dim()} is not supported! "

                "Only 2d tensors are currently supported."

            )



                          

        if not original_tensor.is_contiguous():

            raise RuntimeError(

                "Error original_tensor is not contiguous!"

                "Only contiguous tensors are currently supported."

            )



                     

        if original_tensor.dtype not in cls._DTYPE_SHAPE_CONSTRAINTS:

            raise RuntimeError(

                f"Error original_tensor.dtype {original_tensor.dtype} is not a supported dtype for {cls}!"

            )



                     

        m, n = original_tensor.shape

        min_rows = cls._DTYPE_SHAPE_CONSTRAINTS[original_tensor.dtype].sparse_min_rows

        min_cols = cls._DTYPE_SHAPE_CONSTRAINTS[original_tensor.dtype].sparse_min_cols

        if m < min_rows or m % min_rows or n < min_cols or n % min_cols:

                                                                                                                 

            raise RuntimeError(

                f"Error original_tensor.shape {original_tensor.shape} is not supported! "

                f"Both dimensions must be larger or equal than and a multiple of ({min_rows}, {min_cols})"

            )



    @classmethod

    def _pad_dense_input(cls, dense_input: torch.Tensor) -> torch.Tensor:

        

                        

        assert dense_input.dim() == 2



                     

        m, n = dense_input.shape

        min_rows = cls._DTYPE_SHAPE_CONSTRAINTS[dense_input.dtype].dense_min_rows

        min_cols = cls._DTYPE_SHAPE_CONSTRAINTS[dense_input.dtype].dense_min_cols



                           

        to_pad_m = -m % min_rows if m < min_rows or m % min_rows else 0

        to_pad_n = -n % min_cols if n < min_cols or n % min_rows else 0

        if to_pad_m or to_pad_n:

            return torch.nn.functional.pad(dense_input, (0, to_pad_n, 0, to_pad_m))

        else:

            return dense_input



    def to_dense(self):                         

        col = self.shape[-1]

        return torch.mm(self, torch.eye(col, dtype=self.dtype, device=self.device))



    @classmethod

    def from_dense(cls, original_tensor: torch.Tensor) -> "SparseSemiStructuredTensor":

        raise NotImplementedError



    def _mm(

        self,

        B: torch.Tensor,

        *,

        bias: Optional[torch.Tensor] = None,

        **kwargs,

    ) -> torch.Tensor:

        raise NotImplementedError





def to_sparse_semi_structured(

    original_tensor: torch.Tensor,

    transposed: bool = False,

) -> SparseSemiStructuredTensor:

    

    if transposed:

        warnings.warn(

            "Setting transpose from `to_sparse_semi_structured` is deprecated "

            "and will be removed in a future release. "

            "`SparseSemiStructuredTensor` only support contiguous input tensors.",

            FutureWarning,

            stacklevel=2,

        )



                                  

    SPARSE_SUBCLASS = (

        torch.sparse.SparseSemiStructuredTensorCUTLASS

        if SparseSemiStructuredTensor._FORCE_CUTLASS

        else torch.sparse.SparseSemiStructuredTensorCUSPARSELT

    )



    return SPARSE_SUBCLASS.from_dense(original_tensor)





class SparseSemiStructuredTensorCUTLASS(SparseSemiStructuredTensor):

    



    BACKEND = "cutlass"

    _DTYPE_SHAPE_CONSTRAINTS = {

        torch.int8: _SEMI_STRUCTURED_SPARSE_CONFIG(16, 128, 16, 16),

        torch.float16: _SEMI_STRUCTURED_SPARSE_CONFIG(32, 64, 8, 8),

        torch.bfloat16: _SEMI_STRUCTURED_SPARSE_CONFIG(32, 64, 8, 8),

        torch.float32: _SEMI_STRUCTURED_SPARSE_CONFIG(32, 32, 4, 4),

    }



    @classmethod

    def from_dense(

        cls, original_tensor: torch.Tensor

    ) -> "SparseSemiStructuredTensorCUTLASS":

        cls._validate_device_dim_dtype_shape(original_tensor)

        (

            sparse_tensor_cutlass,

            meta_tensor_cutlass,

        ) = sparse_semi_structured_from_dense_cutlass(original_tensor)

        return cls(

            original_tensor.shape,

            packed=sparse_tensor_cutlass,

            meta=meta_tensor_cutlass,

            packed_t=None,

            meta_t=None,

            compressed_swizzled_bitmask=None,

            requires_grad=original_tensor.requires_grad,

        )



    def to_dense(self):                          

        assert self.meta is not None and self.packed is not None

        return (

            sparse_semi_structured_to_dense_cutlass(

                self.packed,

                self.meta,

            )

            if self.meta.ndim == 2

            else super().to_dense()

        )



    @classmethod

    def prune_dense_static_sort(

        cls, original_tensor: torch.Tensor, algorithm=""

    ) -> "SparseSemiStructuredTensor":

        

                                                                                                            

        (

            packed,

            meta,

            packed_t,

            meta_t,

            compressed_swizzled_bitmask,

        ) = torch._sparse_semi_structured_tile(

            original_tensor, algorithm=algorithm, use_cutlass=True

        )



        return cls(

            original_tensor.shape,

            packed=packed,

            meta=meta,

            packed_t=packed_t,

            meta_t=meta_t,

            compressed_swizzled_bitmask=compressed_swizzled_bitmask,

            requires_grad=False,

        )



    def _mm(

        self, B: torch.Tensor, *, bias: Optional[torch.Tensor] = None, **kwargs

    ) -> torch.Tensor:

        if isinstance(B, SparseSemiStructuredTensor):

            raise ValueError(

                "`SparseSemiStructuredTensor @ SparseSemiStructuredTensor` is not supported by the hardware"

            )

        cls_name = self.__class__.__name__

        if self.ndim != 2 or B.ndim != 2:

            raise NotImplementedError(

                f"`{cls_name}` matmul: Broadcasting is not implemented"

            )

        if self.packed is None or self.meta is None:

            raise NotImplementedError(

                f"`{cls_name}` matmul: operation is not supported"

            )

        else:

            if bias is None:

                res = torch._sparse_semi_structured_mm(self.packed, self.meta, B)

            else:

                res = torch._sparse_semi_structured_addmm(

                    bias, self.packed, self.meta, B

                )

            return res[: self.shape[0]]





class SparseSemiStructuredTensorCUSPARSELT(SparseSemiStructuredTensor):

    



    BACKEND = "cusparselt"

    _DTYPE_SHAPE_CONSTRAINTS = {

        torch.float8_e4m3fn: _SEMI_STRUCTURED_SPARSE_CONFIG(32, 32, 16, 16),

        torch.int8: _SEMI_STRUCTURED_SPARSE_CONFIG(32, 32, 16, 16),

        torch.float16: _SEMI_STRUCTURED_SPARSE_CONFIG(16, 16, 8, 8),

        torch.bfloat16: _SEMI_STRUCTURED_SPARSE_CONFIG(16, 16, 8, 8),

    }



    @classmethod

    def from_dense(

        cls, original_tensor: torch.Tensor

    ) -> "SparseSemiStructuredTensorCUSPARSELT":

        cls._validate_device_dim_dtype_shape(original_tensor)

        return cls(

            shape=original_tensor.shape,

            packed=torch._cslt_compress(original_tensor),

            meta=None,

            packed_t=None,

            meta_t=None,

            compressed_swizzled_bitmask=None,

            fuse_transpose_cusparselt=SparseSemiStructuredTensor._FUSE_TRANSPOSE,

            alg_id_cusparselt=SparseSemiStructuredTensor._DEFAULT_ALG_ID,

            requires_grad=original_tensor.requires_grad,

        )



    @classmethod

    def prune_dense_static_sort(

        cls, original_tensor: torch.Tensor, algorithm=""

    ) -> "SparseSemiStructuredTensor":

        

        (

            packed,

            meta,

            packed_t,

            meta_t,

            compressed_swizzled_bitmask,

        ) = torch._sparse_semi_structured_tile(

            original_tensor, algorithm=algorithm, use_cutlass=False

        )



        return cls(

            original_tensor.shape,

            packed=packed,

            meta=meta,

            packed_t=packed_t,

            meta_t=meta_t,

            compressed_swizzled_bitmask=compressed_swizzled_bitmask,

            requires_grad=False,

        )



    def _mm(

        self, B: torch.Tensor, *, bias: Optional[torch.Tensor] = None, **kwargs

    ) -> torch.Tensor:

        if isinstance(B, SparseSemiStructuredTensor):

            raise ValueError(

                "`SparseSemiStructuredTensor @ SparseSemiStructuredTensor` is not supported by the hardware"

            )

        if self.ndim != 2 or B.ndim != 2:

            raise NotImplementedError(

                f"`{self.__class__.__name__}` matmul: Broadcasting is not implemented"

            )

        if B.dtype != self.dtype:

            raise NotImplementedError(

                f"`{self.__class__.__name__}` matmul: trying to do `A={tuple(self.shape)} @ B={tuple(B.shape)}`, "

                f"with A.dtype={self.dtype} and B.dtype={B.dtype}. "

                "This operation is only supported when A and B have the same data type."

            )

        if bias is not None and bias.dtype != self.dtype:

            raise NotImplementedError(

                f"`{self.__class__.__name__}` matmul: trying to do `A={tuple(self.shape)} @ B={tuple(B.shape)} + C`, "

                f"with A.dtype=B.dtype={self.dtype} and C.dtype={B.dtype}. "

                "This operation is only supported when A, B and C have the same data type."

            )

                                                           

        if self.dtype == torch.float8_e4m3fn:

            raise NotImplementedError(

                f"`{self.__class__.__name__}` matmul: trying to do `A={tuple(self.shape)} @ B={tuple(B.shape)}`, "

                f"with A.dtype=B.dtype={self.dtype}. "

                "mm is not supported for float8_e4m3fn, please use `torch._scaled_mm` instead."

            )

        if self.packed is None:

            raise NotImplementedError(

                f"`{self.__class__.__name__}` matmul: operation is not supported"

            )

        else:

            res = torch._cslt_sparse_mm(

                self.packed,

                B,

                bias=bias,

                transpose_result=self.fuse_transpose_cusparselt,

                alg_id=self.alg_id_cusparselt,

            )

            return res.t() if self.fuse_transpose_cusparselt else res

