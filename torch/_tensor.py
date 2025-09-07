                          

import copyreg

import enum

import functools

import warnings

from collections import OrderedDict

from copy import deepcopy

from numbers import Number

from typing import Any, Callable, cast, Optional, TypeVar, Union

from typing_extensions import Concatenate, ParamSpec



import torch

import torch._C as _C

from torch._namedtensor_internals import (

    check_serializing_named_tensor,

    is_ellipsis,

    resolve_ellipsis,

    single_ellipsis_index,

    unzip_namedshape,

    update_names,

)

from torch.overrides import (

    get_default_nowrap_functions,

    handle_torch_function,

    has_torch_function,

    has_torch_function_unary,

    has_torch_function_variadic,

)





_P = ParamSpec("_P")

_TensorLike = TypeVar("_TensorLike", bound=_C.TensorBase)





def _handle_torch_function_and_wrap_type_error_to_not_implemented(

    f: Callable[Concatenate[_TensorLike, _P], "Tensor"],

) -> Callable[Concatenate[_TensorLike, _P], "Tensor"]:

    @functools.wraps(f)

    def wrapped(self: _TensorLike, *args: _P.args, **kwargs: _P.kwargs) -> "Tensor":

        try:

                                                                 

            sargs = self, *args

            if has_torch_function(sargs):

                return handle_torch_function(wrapped, sargs, *sargs, **kwargs)

            return f(self, *args, **kwargs)

        except TypeError:

            return NotImplemented



    return wrapped





                                                                                          

def _rebuild_from_type(func, type, args, dict):

    if type is Tensor:

        return func(*args)



    ret = func(*args).as_subclass(type)

    ret.__dict__ = dict

    return ret





def _rebuild_from_type_v2(func, new_type, args, state):

    ret = func(*args)

    if type(ret) is not new_type:

        ret = ret.as_subclass(new_type)

                                                                   

                                                                         

               

    if (

        getattr(ret.__class__, "__setstate__", Tensor.__setstate__)

        is not Tensor.__setstate__

    ):

        ret.__setstate__(state)

    else:

        ret = torch._utils._set_obj_state(ret, state)

    return ret





def _dtype_to_typestr(dtype):

                                                                          

                                                

    return {

        torch.complex64: "<c8",

        torch.complex128: "<c16",

        torch.bfloat16: "<V2",                                         

        torch.float16: "<f2",

        torch.float32: "<f4",

        torch.float64: "<f8",

        torch.uint8: "|u1",

        torch.int8: "|i1",

        torch.uint16: "<u2",

        torch.int16: "<i2",

        torch.uint32: "<u4",

        torch.int32: "<i4",

        torch.uint64: "<u8",

        torch.int64: "<i8",

        torch.bool: "|b1",

    }[dtype]





                                                                    

                                                                            

                                                              

 

                                                        

                                                                    

                                                 

class Tensor(torch._C.TensorBase):

    _is_param: bool



    def _clear_non_serializable_cached_data(self):

        

        if has_torch_function_unary(self):

            return handle_torch_function(

                Tensor._clear_non_serializable_cached_data, (self,), self

            )

                                                                                       

                                                    

        CACHED_SIZES_STRIDES_KEYS = [

            "_sym_sizes_capsule",

            "_sym_sizes_capsule_len",

            "_sym_strides_capsule",

            "_sym_strides_capsule_len",

        ]

        for key in CACHED_SIZES_STRIDES_KEYS:

            self.__dict__.pop(key, None)



    def __deepcopy__(self, memo):

        if has_torch_function_unary(self):

            return handle_torch_function(Tensor.__deepcopy__, (self,), self, memo)

        if not self.is_leaf:

            raise RuntimeError(

                "Only Tensors created explicitly by the user "

                "(graph leaves) support the deepcopy protocol at the moment.  "

                "If you were attempting to deepcopy a module, this may be because "

                "of a torch.nn.utils.weight_norm usage, "

                "see https://github.com/pytorch/pytorch/pull/103001"

            )

        if id(self) in memo:

            return memo[id(self)]

        with torch.no_grad():

                                                                    

                                                                   

                                     

                                                             

                                                                                  

            if (

                self.is_sparse

                or self.device.type

                in ["lazy", "xla", "mtia", "mps", "maia", "meta", "ipu"]

                or (

                    not torch._C._has_storage(self)

                    and self.device.type == torch._C._get_privateuse1_backend_name()

                )

                or (type(self) is not Tensor and self.data_ptr() == 0)

            ):

                new_tensor = self.clone()

                if type(new_tensor) is not type(self):

                    raise RuntimeError(

                        "The default implementation of __deepcopy__() for wrapper subclasses "

                        "only works for subclass types that implement clone() and for which "

                        "cloning returns another instance of the same subclass. You should either "

                        "properly implement clone() for your subclass or override __deepcopy__() "

                        "if it is intended behavior for clone() to return an instance of a "

                        "different type."

                    )

            else:

                new_storage = self._typed_storage()._deepcopy(memo)

                if self.is_quantized:

                                                                                     

                    quantizer_params: Union[

                        tuple[torch.qscheme, float, int],

                        tuple[torch.qscheme, Tensor, Tensor, int],

                    ]

                    if self.qscheme() == torch.per_tensor_affine:

                        quantizer_params = (

                            self.qscheme(),

                            self.q_scale(),

                            self.q_zero_point(),

                        )

                    elif self.qscheme() in (

                        torch.per_channel_affine,

                        torch.per_channel_affine_float_qparams,

                    ):

                        quantizer_params = (

                            self.qscheme(),

                            self.q_per_channel_scales(),

                            self.q_per_channel_zero_points(),

                            self.q_per_channel_axis(),

                        )

                    else:

                        raise RuntimeError(

                            f"Unsupported qscheme {self.qscheme()} in deepcopy"

                        )

                                                                               

                                                    

                    new_tensor = torch._utils._rebuild_qtensor(

                        torch.storage.TypedStorage(

                            wrap_storage=new_storage._untyped_storage,

                            dtype=self.dtype,

                            _internal=True,

                        ),

                        self.storage_offset(),

                        self.size(),

                        self.stride(),

                        quantizer_params,

                        self.requires_grad,

                        self._backward_hooks,

                    )

                    if type(new_tensor) is not type(self):

                        raise RuntimeError(

                            "The default implementation of __deepcopy__() for quantized tensors "

                            "expects the tensor returned by torch._utils._rebuild_qtensor() to "

                            "match the type of the instance being copied. If you encounter this, "

                            "please open an issue on PyTorch's GitHub."

                        )

                else:

                    new_tensor = self.new_empty([])

                    if type(new_tensor) is not type(self):

                        raise RuntimeError(

                            "The default implementation of __deepcopy__() for non-wrapper subclasses "

                            "only works for subclass types that implement new_empty() and for which "

                            "that function returns another instance of the same subclass. You should "

                            "either properly implement new_empty() for your subclass or override "

                            "__deepcopy__() if it is intended behavior for new_empty() to return "

                            "an instance of a different type."

                        )

                    new_tensor.set_(

                        new_storage, self.storage_offset(), self.size(), self.stride()

                    )

                    if self.is_conj():

                        new_tensor = new_tensor.conj_physical()

                    if self.is_neg():

                        new_tensor = new_tensor.neg()

            if self.requires_grad:

                new_tensor.requires_grad_()

            if self.grad is not None:

                new_tensor.grad = self.grad.__deepcopy__(memo)



            if type(self) is not Tensor:

                if type(new_tensor) is not type(self):

                    raise RuntimeError(

                        "Type of deepcopy result does not match the type of the source tensor. "

                        "If you encounter this, please open an issue on PyTorch's GitHub."

                    )



                                                

                slots_to_save = copyreg._slotnames(self.__class__)                              

                for slot in slots_to_save:

                    if hasattr(self, slot):

                        setattr(new_tensor, slot, deepcopy(getattr(self, slot), memo))



                                                                

            self._clear_non_serializable_cached_data()

            new_tensor.__dict__ = deepcopy(self.__dict__, memo)



            memo[id(self)] = new_tensor

            return new_tensor



    def __reduce_ex__(self, proto):

        materialize_fake_tensors = (

            torch.serialization._serialization_tls.materialize_fake_tensors

        )

        state = torch._utils._get_obj_state(self)

                                                                                                                

                                           

        if (

                                                                                 

                                    

            hasattr(torch, "_subclasses")

            and type(self) is torch._subclasses.fake_tensor.FakeTensor

            and materialize_fake_tensors

        ) or (type(self) is Tensor and not state):

                                                                

            return self._reduce_ex_internal(proto)

        if has_torch_function_unary(self):

            return handle_torch_function(Tensor.__reduce_ex__, (self,), self, proto)

        func, args = self._reduce_ex_internal(proto)

                                                                                        

                                                                                  

        self._clear_non_serializable_cached_data()

        return (_rebuild_from_type_v2, (func, type(self), args, state))



    def storage(self):

        

        if has_torch_function_unary(self):

            return handle_torch_function(Tensor.storage, (self,), self)



        torch.storage._warn_typed_storage_removal(stacklevel=2)

        return self._typed_storage()



                                                                 

    def _typed_storage(self):

        untyped_storage = self.untyped_storage()

        return torch.TypedStorage(

            wrap_storage=untyped_storage, dtype=self.dtype, _internal=True

        )



    def _reduce_ex_internal(self, proto):

        check_serializing_named_tensor(self)



        from torch.utils.hooks import warn_if_has_hooks



                                          

        warn_if_has_hooks(self)

        backward_hooks: dict[Any, Any] = OrderedDict()



        skip_data = torch.serialization._serialization_tls.skip_data

        materialize_fake_tensors = (

            torch.serialization._serialization_tls.materialize_fake_tensors

        )



        if self.device.type in ["xla", "maia", "mtia"] or (

            not torch._C._has_storage(self)

            and self.device.type == torch._C._get_privateuse1_backend_name()

        ):

            if skip_data:

                raise RuntimeError(

                    "Cannot serialize tensors on backends with no storage under skip_data context manager"

                )

            cpu_tensor = self.cpu()

            return (

                torch._utils._rebuild_device_tensor_from_cpu_tensor,

                (cpu_tensor, self.dtype, str(self.device), self.requires_grad),

            )

        if self.device.type == "meta":

                                                                      

                                                               

            if skip_data:

                warnings.warn(

                    "Serializing tensors on the meta device under skip_data context manager is a no-op"

                )

            arg_meta = (

                self.dtype,

                tuple(self.size()),

                self.stride(),

                self.requires_grad,

            )

            return (torch._utils._rebuild_meta_tensor_no_storage, arg_meta)

        if self.is_quantized:

            if skip_data:

                raise RuntimeError(

                    "Cannot serialize qtensor under skip_data context manager, file an issue if you need this feature"

                )

                                                                             

            quantizer_params: Union[

                tuple[torch.qscheme, float, int], tuple[Any, Tensor, Tensor, int]

            ]

            if self.qscheme() == torch.per_tensor_affine:

                quantizer_params = (

                    torch.per_tensor_affine,

                    self.q_scale(),

                    self.q_zero_point(),

                )

            elif self.qscheme() in (

                torch.per_channel_affine,

                torch.per_channel_affine_float_qparams,

            ):

                                                                                  

                                                                                      

                                                           

                quantizer_params = (

                    torch.per_channel_affine,

                    self.q_per_channel_scales(),

                    self.q_per_channel_zero_points(),

                    self.q_per_channel_axis(),

                )

            else:

                raise RuntimeError(

                    f"Serialization is not supported for tensors of type {self.qscheme()}"

                )

                                                                       

                                            

            args_qtensor = (

                torch.storage.TypedStorage(

                    wrap_storage=self._typed_storage()._untyped_storage,

                    dtype=self.dtype,

                    _internal=True,

                ),

                self.storage_offset(),

                tuple(self.size()),

                self.stride(),

                quantizer_params,

                self.requires_grad,

                backward_hooks,

            )

            return (torch._utils._rebuild_qtensor, args_qtensor)

        elif self.is_sparse:

            if self.layout == torch.sparse_coo:

                args_sparse = (

                    self.layout,

                    (self._indices(), self._values(), self.size(), self.is_coalesced()),

                )

            else:

                raise NotImplementedError(

                    f"sparse tensor __reduce_ex__ for layout `{self.layout}`"

                )

            return (torch._utils._rebuild_sparse_tensor, args_sparse)

        elif self.layout in {

            torch.sparse_csr,

            torch.sparse_csc,

            torch.sparse_bsr,

            torch.sparse_bsc,

        }:

            if self.layout in {torch.sparse_csr, torch.sparse_bsr}:

                compressed_indices, plain_indices = (

                    self.crow_indices(),

                    self.col_indices(),

                )

            else:

                compressed_indices, plain_indices = (

                    self.ccol_indices(),

                    self.row_indices(),

                )

            args_sparse_compressed = (

                self.layout,

                (

                    compressed_indices,

                    plain_indices,

                    self.values(),

                    self.size(),

                ),

            )

            return (torch._utils._rebuild_sparse_tensor, args_sparse_compressed)

        elif self.is_nested:

            if skip_data:

                raise RuntimeError(

                    "Cannot serialize nested tensor under skip_data context manager, file an issue if you need this feature"

                )

            args_nested = (

                                                                                          

                                                                                           

                                                  

                self.values(),

                self._nested_tensor_size(),

                self._nested_tensor_strides(),

                self._nested_tensor_storage_offsets(),

            )

            return (torch._utils._rebuild_nested_tensor, args_nested)

        elif (

            type(self) is not torch.Tensor

            and type(self).__torch_dispatch__ is not torch.Tensor.__torch_dispatch__

            and (

                isinstance(self, torch._subclasses.functional_tensor.FunctionalTensor)

                or (

                    not isinstance(self, torch._subclasses.fake_tensor.FakeTensor)

                    and self.data_ptr() == 0

                )

            )

        ):

            arg_wrapper_subclass = (

                type(self),

                self.dtype,

                tuple(self.size()),

                self.stride(),

                self.storage_offset(),

                self.layout,

                self.device,

                self.requires_grad,

            )

            return (torch._utils._rebuild_wrapper_subclass, arg_wrapper_subclass)

        elif (

            type(self) is not torch.Tensor

            and type(self).__torch_dispatch__ is not torch.Tensor.__torch_dispatch__

            and (

                isinstance(self, torch._subclasses.fake_tensor.FakeTensor)

                and not (skip_data and materialize_fake_tensors)

            )

        ):

            arg_wrapper_subclass = (

                type(self),

                self.dtype,

                tuple(self.size()),

                self.stride(),

                self.storage_offset(),

                self.layout,

                self.device,

                self.requires_grad,

            )

            return (torch._utils._rebuild_wrapper_subclass, arg_wrapper_subclass)

        else:

            v3_dtypes = torch.storage._new_dtypes()

            if self.dtype in v3_dtypes:

                rebuild_func = torch._utils._rebuild_tensor_v3

                storage = self.untyped_storage()

            else:

                                                                           

                                                

                rebuild_func = torch._utils._rebuild_tensor_v2                            

                storage = torch.storage.TypedStorage(

                    wrap_storage=self._typed_storage()._untyped_storage,

                    dtype=self.dtype,

                    _internal=True,

                )                            



                                                                                 

                                    

            if (

                hasattr(torch, "_subclasses")

                and isinstance(self, torch._subclasses.fake_tensor.FakeTensor)

                and skip_data

            ):

                storage._fake_device = self.device



            args = (

                storage,

                self.storage_offset(),

                tuple(self.size()),

                self.stride(),

                self.requires_grad,

                backward_hooks,

            )                                       



            if isinstance(storage, torch.storage.UntypedStorage):

                args = args + (self.dtype,)                            



            metadata = torch._utils.get_tensor_metadata(self)

            if metadata:

                args = args + (metadata,)                            



            return (rebuild_func, args)



    def __setstate__(self, state):

        if has_torch_function_unary(self):

            return handle_torch_function(Tensor.__setstate__, (self,), self, state)

                                                                            

                                               

        if not self.is_leaf:

            raise RuntimeError("__setstate__ can be only called on leaf Tensors")

        if len(state) == 4:

                                            

            self.set_(*state)

            return

        elif len(state) == 5:

                                              

            self.data = state[0]

            state = (state[3], state[4], state[2])

                                                                   

                                          

        self.requires_grad, _, self._backward_hooks = state



    def __repr__(self, *, tensor_contents=None):

        if has_torch_function_unary(self):

            return handle_torch_function(

                Tensor.__repr__, (self,), self, tensor_contents=tensor_contents

            )

                                              

        return torch._tensor_str._str(self, tensor_contents=tensor_contents)



    def backward(

        self, gradient=None, retain_graph=None, create_graph=False, inputs=None

    ):

        

        if has_torch_function_unary(self):

            return handle_torch_function(

                Tensor.backward,

                (self,),

                self,

                gradient=gradient,

                retain_graph=retain_graph,

                create_graph=create_graph,

                inputs=inputs,

            )

        torch.autograd.backward(

            self, gradient, retain_graph, create_graph, inputs=inputs

        )



    def register_hook(self, hook):

        

        if has_torch_function_unary(self):

            return handle_torch_function(Tensor.register_hook, (self,), self, hook)

        if not self.requires_grad:

            raise RuntimeError(

                "cannot register a hook on a tensor that doesn't require gradient"

            )

        if self._backward_hooks is None:

            self._backward_hooks = OrderedDict()

            if self.grad_fn is not None:

                self.grad_fn._register_hook_dict(self)



        from torch.utils.hooks import RemovableHandle



        handle = RemovableHandle(self._backward_hooks)

        self._backward_hooks[handle.id] = hook

        return handle



    def register_post_accumulate_grad_hook(self, hook):

        

        if has_torch_function_unary(self):

            return handle_torch_function(

                Tensor.register_post_accumulate_grad_hook, (self,), self, hook

            )

        if not self.requires_grad:

            raise RuntimeError(

                "cannot register a hook on a tensor that doesn't require gradient"

            )

        if self.grad_fn is not None:

            raise RuntimeError(

                "post accumulate grad hooks cannot be registered on non-leaf tensors"

            )

        if self._post_accumulate_grad_hooks is None:

            self._post_accumulate_grad_hooks: dict[Any, Any] = OrderedDict()



        from torch.utils.hooks import RemovableHandle



        handle = RemovableHandle(self._post_accumulate_grad_hooks)

        self._post_accumulate_grad_hooks[handle.id] = hook

        return handle



    def reinforce(self, reward):

        def trim(str):

            return "\n".join([line.strip() for line in str.split("\n")])



        raise RuntimeError(

            trim(

                r"""reinforce() was removed.
            Use torch.distributions instead.
            See https://pytorch.org/docs/main/distributions.html

            Instead of:

            probs = policy_network(state)
            action = probs.multinomial()
            next_state, reward = env.step(action)
            action.reinforce(reward)
            action.backward()

            Use:

            probs = policy_network(state)
            # NOTE: categorical is equivalent to what used to be called multinomial
            m = torch.distributions.Categorical(probs)
            action = m.sample()
            next_state, reward = env.step(action)
            loss = -m.log_prob(action) * reward
            loss.backward()
        """

            )

        )



    detach = _C._add_docstr(

        _C.TensorBase.detach,

        r"""
    Returns a new Tensor, detached from the current graph.

    The result will never require gradient.

    This method also affects forward mode AD gradients and the result will never
    have forward mode AD gradients.

    .. note::

      Returned Tensor shares the same storage with the original one.
      In-place modifications on either of them will be seen, and may trigger
      errors in correctness checks.
    """,

    )



    detach_ = _C._add_docstr(

        _C.TensorBase.detach_,

        r"""
    Detaches the Tensor from the graph that created it, making it a leaf.
    Views cannot be detached in-place.

    This method also affects forward mode AD gradients and the result will never
    have forward mode AD gradients.
    """,

    )



    def is_shared(self):

        

        if has_torch_function_unary(self):

            return handle_torch_function(Tensor.is_shared, (self,), self)

        return self._typed_storage()._is_shared()



    def share_memory_(self):

        

        if has_torch_function_unary(self):

            return handle_torch_function(Tensor.share_memory_, (self,), self)

        self._typed_storage()._share_memory_()

        return self



    def module_load(self, other, assign=False):

        

        if has_torch_function_variadic(self, other):

            return handle_torch_function(

                Tensor.module_load, (self, other), self, other, assign=assign

            )



        if assign:

            return other.detach()

        else:

            return self.copy_(other).detach()



    def __reversed__(self):

        

        if has_torch_function_unary(self):

            return handle_torch_function(Tensor.__reversed__, (self,), self)

        if self.dim() == 0:

            return self

        else:

            return self.flip(0)



    def norm(

        self,

        p: Optional[Union[float, str]] = "fro",

        dim=None,

        keepdim=False,

        dtype=None,

    ):

        

        if has_torch_function_unary(self):

            return handle_torch_function(

                Tensor.norm, (self,), self, p=p, dim=dim, keepdim=keepdim, dtype=dtype

            )

        return torch.norm(self, p, dim, keepdim, dtype=dtype)



    def solve(self, other):

        from torch._linalg_utils import solve



        return solve(self, other)



    def lstsq(self, other):

        from torch._linalg_utils import lstsq



        return lstsq(self, other)



    def eig(self, eigenvectors=False):

        from torch._linalg_utils import eig



        return eig(self, eigenvectors=eigenvectors)



    def symeig(self, eigenvectors=False):

        from torch._linalg_utils import _symeig



        return _symeig(self, eigenvectors=eigenvectors)



    def lu(self, pivot=True, get_infos=False):

        

                                                                                     

        if has_torch_function_unary(self):

            return handle_torch_function(

                Tensor.lu, (self,), self, pivot=pivot, get_infos=get_infos

            )



        LU, pivots, infos = torch._lu_with_info(

            self, pivot=pivot, check_errors=(not get_infos)

        )

        if get_infos:

            return LU, pivots, infos

        else:

            return LU, pivots



    def stft(

        self,

        n_fft: int,

        hop_length: Optional[int] = None,

        win_length: Optional[int] = None,

        window: "Optional[Tensor]" = None,

        center: bool = True,

        pad_mode: str = "reflect",

        normalized: bool = False,

        onesided: Optional[bool] = None,

        return_complex: Optional[bool] = None,

        align_to_window: Optional[bool] = None,

    ):

        

        if has_torch_function_unary(self):

            return handle_torch_function(

                Tensor.stft,

                (self,),

                self,

                n_fft,

                hop_length=hop_length,

                win_length=win_length,

                window=window,

                center=center,

                pad_mode=pad_mode,

                normalized=normalized,

                onesided=onesided,

                return_complex=return_complex,

                align_to_window=align_to_window,

            )

        return torch.stft(

            self,

            n_fft,

            hop_length,

            win_length,

            window,

            center,

            pad_mode,

            normalized,

            onesided,

            return_complex=return_complex,

            align_to_window=align_to_window,

        )



    def istft(

        self,

        n_fft: int,

        hop_length: Optional[int] = None,

        win_length: Optional[int] = None,

        window: "Optional[Tensor]" = None,

        center: bool = True,

        normalized: bool = False,

        onesided: Optional[bool] = None,

        length: Optional[int] = None,

        return_complex: bool = False,

    ):

        

        if has_torch_function_unary(self):

            return handle_torch_function(

                Tensor.istft,

                (self,),

                self,

                n_fft,

                hop_length=hop_length,

                win_length=win_length,

                window=window,

                center=center,

                normalized=normalized,

                onesided=onesided,

                length=length,

                return_complex=return_complex,

            )

        return torch.istft(

            self,

            n_fft,

            hop_length,

            win_length,

            window,

            center,

            normalized,

            onesided,

            length,

            return_complex=return_complex,

        )



    def resize(self, *sizes):

        if has_torch_function_unary(self):

            return handle_torch_function(Tensor.resize, (self,), self, *sizes)

        warnings.warn("non-inplace resize is deprecated")

        from torch.autograd._functions import Resize



        return Resize.apply(self, sizes)



    def resize_as(self, tensor):

        if has_torch_function_variadic(self, tensor):

            return handle_torch_function(Tensor.resize_as, (self, tensor), self, tensor)

        warnings.warn("non-inplace resize_as is deprecated")

        from torch.autograd._functions import Resize



        return Resize.apply(self, tensor.size())



    def split(self, split_size, dim=0):

        

        if has_torch_function_unary(self):

            return handle_torch_function(

                Tensor.split, (self,), self, split_size, dim=dim

            )

        if isinstance(split_size, Tensor):

            try:

                split_size = int(split_size)

            except ValueError:

                pass



        if isinstance(split_size, (int, torch.SymInt)):

            return torch._VF.split(self, split_size, dim)                              

        else:

            return torch._VF.split_with_sizes(self, split_size, dim)



    def unique(self, sorted=True, return_inverse=False, return_counts=False, dim=None):

        

        if has_torch_function_unary(self):

            return handle_torch_function(

                Tensor.unique,

                (self,),

                self,

                sorted=sorted,

                return_inverse=return_inverse,

                return_counts=return_counts,

                dim=dim,

            )

        return torch.unique(

            self,

            sorted=sorted,

            return_inverse=return_inverse,

            return_counts=return_counts,

            dim=dim,

        )



    def unique_consecutive(self, return_inverse=False, return_counts=False, dim=None):

        

        if has_torch_function_unary(self):

            return handle_torch_function(

                Tensor.unique_consecutive,

                (self,),

                self,

                return_inverse=return_inverse,

                return_counts=return_counts,

                dim=dim,

            )

        return torch.unique_consecutive(

            self, return_inverse=return_inverse, return_counts=return_counts, dim=dim

        )



    @_handle_torch_function_and_wrap_type_error_to_not_implemented

    def __rsub__(self, other: Union["Tensor", int, float, bool, complex]) -> "Tensor":

        return _C._VariableFunctions.rsub(self, other)



    @_handle_torch_function_and_wrap_type_error_to_not_implemented

    def __rdiv__(self, other: Union["Tensor", int, float, bool, complex]) -> "Tensor":

        return self.reciprocal() * other



    __rtruediv__ = __rdiv__

    __itruediv__ = _C.TensorBase.__idiv__



    __pow__ = cast(

        Callable[

            ["torch._C.TensorBase", Union["Tensor", int, float, bool, complex]],

            "Tensor",

        ],

        _handle_torch_function_and_wrap_type_error_to_not_implemented(

            _C.TensorBase.pow

        ),

    )



    __ipow__ = _handle_torch_function_and_wrap_type_error_to_not_implemented(

        _C.TensorBase.pow_

    )



    @_handle_torch_function_and_wrap_type_error_to_not_implemented

    def __rmod__(self, other: Union["Tensor", int, float, bool, complex]) -> "Tensor":

        return torch.remainder(other, self)



    def __format__(self, format_spec):

        if has_torch_function_unary(self):

            return handle_torch_function(Tensor.__format__, (self,), self, format_spec)

        if self.dim() == 0 and not self.is_meta and type(self) is Tensor:

                                                                                         

                                                                             

            return self.detach().item().__format__(format_spec)

        return object.__format__(self, format_spec)



    @_handle_torch_function_and_wrap_type_error_to_not_implemented

    def __rpow__(self, other: Union["Tensor", int, float, bool, complex]) -> "Tensor":

        return torch.pow(other, self)



    @_handle_torch_function_and_wrap_type_error_to_not_implemented

    def __floordiv__(self, other: Union["Tensor", int, float, bool]) -> "Tensor":                          

                                                                 

                                                 

        return torch.floor_divide(self, other)



    @_handle_torch_function_and_wrap_type_error_to_not_implemented

    def __rfloordiv__(self, other: Union["Tensor", int, float, bool]) -> "Tensor":                          

        return torch.floor_divide(other, self)



    @_handle_torch_function_and_wrap_type_error_to_not_implemented

    def __rlshift__(

        self, other: Union["Tensor", int, float, bool, complex]

    ) -> "Tensor":

        return torch.bitwise_left_shift(other, self)



    @_handle_torch_function_and_wrap_type_error_to_not_implemented

    def __rrshift__(

        self, other: Union["Tensor", int, float, bool, complex]

    ) -> "Tensor":

        return torch.bitwise_right_shift(other, self)



    @_handle_torch_function_and_wrap_type_error_to_not_implemented

    def __rmatmul__(self, other: "Tensor") -> "Tensor":

        return torch.matmul(other, self)



    __pos__ = _C.TensorBase.positive

    __neg__ = _C.TensorBase.neg

    __abs__ = _C.TensorBase.abs



    def __len__(self):

        if has_torch_function_unary(self):

            return handle_torch_function(Tensor.__len__, (self,), self)

        if self.dim() == 0:

            raise TypeError("len() of a 0-d tensor")

        if torch._C._get_tracing_state():

            warnings.warn(

                "Using len to get tensor shape might cause the trace to be incorrect. "

                "Recommended usage would be tensor.shape[0]. "

                "Passing a tensor of different shape might lead to errors or silently give "

                "incorrect results.",

                category=torch.jit.TracerWarning,

                stacklevel=2,

            )

        return self.shape[0]



    def __iter__(self):

                                                                            

                                                                          

                                                                        

                                                                       

                                                                      

                                    

                                                                             

                      

        if self.dim() == 0:

            raise TypeError("iteration over a 0-d tensor")

        if torch._C._get_tracing_state():

            warnings.warn(

                "Iterating over a tensor might cause the trace to be incorrect. "

                "Passing a tensor of different shape won't change the number of "

                "iterations executed (and might lead to errors or silently give "

                "incorrect results).",

                category=torch.jit.TracerWarning,

                stacklevel=2,

            )

        return iter(self.unbind(0))



    def __hash__(self):

                                                                 

                                                                                 

                                                                         

                             

        return id(self)



    def __dir__(self):

        if has_torch_function_unary(self):

            return handle_torch_function(Tensor.__dir__, (self,), self)

        tensor_methods = dir(self.__class__)

        tensor_methods.remove("volatile")              

        attrs = list(self.__dict__.keys())

        keys = tensor_methods + attrs



                                                     

        if (not self.is_cuda) or self.is_sparse:

            keys.remove("__cuda_array_interface__")



        return sorted(keys)



                                                                          

    __array_priority__ = 1000                                     



    def __array__(self, dtype=None):

        if has_torch_function_unary(self):

            return handle_torch_function(Tensor.__array__, (self,), self, dtype=dtype)

        if dtype is None:

            return self.numpy()

        else:

            return self.numpy().astype(dtype, copy=False)



                                                                            

                                                                               

    def __array_wrap__(self, array):

        if has_torch_function_unary(self):

            return handle_torch_function(

                Tensor.__array_wrap__, (self,), self, array=array

            )

        if array.dtype == bool:

                                                           

            array = array.astype("uint8")

        return torch.from_numpy(array)



    def __contains__(self, element: Any, /) -> bool:

        

        if has_torch_function_unary(self):

            return handle_torch_function(Tensor.__contains__, (self,), self, element)

        if isinstance(

            element, (torch.Tensor, Number, torch.SymInt, torch.SymFloat, torch.SymBool)

        ):

                                                                        

            return bool((element == self).any().item())                            



        raise RuntimeError(

            f"Tensor.__contains__ only supports Tensor or scalar, but you passed in a {type(element)}."

        )



    @property

    def __cuda_array_interface__(self):

        

        if has_torch_function_unary(self):

                                                                                                  

            return handle_torch_function(

                Tensor.__cuda_array_interface__.__get__,                              

                (self,),

                self,

            )



                                                               

                                                                   

        if not self.is_cuda:

            raise AttributeError(

                f"Can't get __cuda_array_interface__ on non-CUDA tensor type: {self.type()} "

                "If CUDA data is required use tensor.cuda() to copy tensor to device memory."

            )



        if self.is_sparse:

            raise AttributeError(

                f"Can't get __cuda_array_interface__ on sparse type: {self.type()} "

                "Use Tensor.to_dense() to convert to a dense tensor first."

            )



                                                             

        if self.requires_grad:

            raise RuntimeError(

                "Can't get __cuda_array_interface__ on Variable that requires grad. "

                "If gradients aren't required, use var.detach() to get Variable that doesn't require grad."

            )



        typestr = _dtype_to_typestr(self.dtype)

        itemsize = self.element_size()

        shape = tuple(self.shape)

        if self.is_contiguous():

                                                                            

                                                                      

            strides = None

        else:

            strides = tuple(s * itemsize for s in self.stride())

        data_ptr = self.data_ptr() if self.numel() > 0 else 0

        data = (data_ptr, False)                      



        return dict(typestr=typestr, shape=shape, strides=strides, data=data, version=2)



    def storage_type(self):

        

        if has_torch_function_unary(self):

            return handle_torch_function(Tensor.storage_type, (self,), self)



        torch.storage._warn_typed_storage_removal()



        return self._typed_storage()._get_legacy_storage_class()



    def refine_names(self, *names):

        

        if has_torch_function_unary(self):

            return handle_torch_function(Tensor.refine_names, (self,), self, *names)

        names = resolve_ellipsis(names, self.names, "refine_names")

        return super().refine_names(names)



    def align_to(self, *names):

        

        if has_torch_function_unary(self):

            return handle_torch_function(Tensor.align_to, (self,), self, *names)

        ellipsis_idx = single_ellipsis_index(names, "align_to")

        if ellipsis_idx is None:

            return super().align_to(names)

        return super().align_to(

            [name for name in names if not is_ellipsis(name)], ellipsis_idx

        )



    def unflatten(self, dim, sizes):                          

        

        if has_torch_function_unary(self):

            return handle_torch_function(Tensor.unflatten, (self,), self, dim, sizes)



        if not sizes:

            raise RuntimeError("unflatten: sizes must be non-empty")



        names = None

        if isinstance(sizes, OrderedDict) or (

            isinstance(sizes, (tuple, list)) and isinstance(sizes[0], (tuple, list))

        ):

            names, sizes = unzip_namedshape(sizes)

            return super().unflatten(dim, sizes, names)

        else:

            return super().unflatten(dim, sizes)



    def rename_(self, *names, **rename_map):

        



        if has_torch_function_unary(self):

            return handle_torch_function(

                Tensor.rename_, (self,), self, *names, **rename_map

            )



                                     

                                                                            

                                                              

                                                                        

                                                                           

        return update_names(self, names, rename_map, inplace=True)



    def rename(self, *names, **rename_map):

        

        if has_torch_function_unary(self):

            return handle_torch_function(

                Tensor.rename, (self,), self, *names, **rename_map

            )



                                         

        return update_names(self, names, rename_map, inplace=False)



    def to_sparse_coo(self):

        

        return self.to_sparse()



    def dim_order(

        self, *, ambiguity_check: Union[bool, list[torch.memory_format]] = False

    ):

        

        if has_torch_function_unary(self):

            return handle_torch_function(Tensor.dim_order, (self,), self)



        if self.is_sparse:

            raise AttributeError(

                f"Can't get dim order on sparse type: {self.type()} "

                "Use Tensor.to_dense() to convert to a dense tensor first."

            )



                                                 

        if not isinstance(ambiguity_check, bool):

            if not isinstance(ambiguity_check, list):

                raise TypeError(

                    "The ambiguity_check argument must be a bool or a list of memory formats."

                )

            for memory_format in ambiguity_check:

                if not isinstance(memory_format, torch.memory_format):

                    raise TypeError(

                        "The ambiguity_check argument must be a bool or a list of memory formats."

                    )



        def invalid_unique_memory_format(tensor, valid_memory_formats):

            



            n_legality = 0



            for memory_format in valid_memory_formats:

                if tensor.is_contiguous(memory_format=memory_format):

                    n_legality += 1



            return n_legality != 1



        def has_multiple_dim_order(tensor):

            



            sizes = tensor.size()

            strides = tensor.stride()



                                                      

            has_duplicate_strides = any(

                earlier == later for earlier, later in zip(strides, strides[1:])

            )



                                                         

            has_singleton_dims = any(size == 1 for size in sizes)



            return has_duplicate_strides or has_singleton_dims



        valid_memory_formats = (

            ambiguity_check if isinstance(ambiguity_check, list) else []

        )

        check_multiple_dim_order = (

            ambiguity_check if isinstance(ambiguity_check, bool) else True

        )



        if (

            check_multiple_dim_order and has_multiple_dim_order(self)

        ) and invalid_unique_memory_format(self, valid_memory_formats):

            raise RuntimeError(

                "The tensor does not have unique dim order, or cannot map to exact one of the given memory formats."

            )



        import torch._prims_common as utils



        return tuple(utils.compute_elementwise_output_logical_to_physical_perm(self))



    def _update_names(self, names, inplace):

        if has_torch_function_unary(self):

            return handle_torch_function(

                Tensor._update_names, (self,), self, names, inplace

            )



                                         

        if inplace:

            return super().rename_(names)

        else:

            return super().rename(names)



    @classmethod

    def __torch_function__(cls, func, types, args=(), kwargs=None):

        

        if kwargs is None:

            kwargs = {}



        if not all(issubclass(cls, t) for t in types):

            return NotImplemented



        with _C.DisableTorchFunctionSubclass():

            ret = func(*args, **kwargs)

            if func in get_default_nowrap_functions():

                return ret

            else:

                return _convert(ret, cls)



    __torch_dispatch__ = _C._disabled_torch_dispatch_impl



    def __dlpack__(

        self,

        *,

        stream: Optional[Any] = None,

        max_version: Optional[tuple[int, int]] = None,

        dl_device: Optional[tuple[enum.IntEnum, int]] = None,

        copy: Optional[bool] = None,

    ):

        

        if has_torch_function_unary(self):

            args = (self,)

            kwargs = {

                "stream": stream,

                "max_version": max_version,

                "dl_device": dl_device,

                "copy": copy,

            }

            return handle_torch_function(Tensor.__dlpack__, (self,), *args, **kwargs)



                                                                   

                                                                                

                                                         

        if self.requires_grad:

            raise BufferError(

                "Can't export tensors that require gradient, use tensor.detach()"

            )

        if self.is_conj():

            raise BufferError("Can't export tensors with the conjugate bit set")

        if self.layout != torch.strided:

            raise BufferError(

                "Can't export tensors with layout other than torch.strided"

            )



        if (

            self.device.type == "cuda"

            and self.device.index != torch.cuda.current_device()

        ):

            raise BufferError(

                "Can't export tensors on a different CUDA device index. "

                f"Expected: {self.device.index}. "

                f"Current device: {torch.cuda.current_device()}."

            )



        if stream is not None and type(stream) is not int:

                                                                        

                                                    

            raise TypeError("stream must be ``int`` or ``none``")

        elif self.device.type == "cuda" and stream != -1:

                                                                        

                                                                  

                                   

            is_rocm = torch.version.hip is not None

            is_cuda = not is_rocm



            if stream is None or (is_rocm and stream == 0) or (is_cuda and stream == 1):

                stream = torch.cuda.default_stream()

            else:

                if is_cuda and stream == 2:

                    raise BufferError("per-thread default stream is not supported.")



                device_str = "CUDA" if is_cuda else "ROCm"

                assert (is_cuda and stream != 0) or (

                    is_rocm and stream not in (1, 2)

                ), f"unsupported stream on {device_str}: {stream}."



                stream = torch.cuda.ExternalStream(stream)



                                                   

            current_stream = torch.cuda.current_stream()

            if stream != current_stream:

                event = torch.cuda.Event()

                event.record(current_stream)

                stream.wait_event(event)

        elif self.device.type == "cpu":

            assert stream is None, "stream should be None on cpu."



        if self.device.type == "xla":

            import torch_xla

            import torch_xla.utils.dlpack as xla_dlpack



            if (

                len(torch_xla.real_devices()) <= 0

                or "cuda" not in torch_xla.real_devices()[0].lower()

            ):

                raise RuntimeError(

                    "Can't export to dlpack an XLA tensor that is not on CUDA."

                )



                                               

            return xla_dlpack.to_dlpack(self)



        if max_version is None or max_version[0] < 1:

                                                       

            return _C._to_dlpack(self, dl_device=dl_device, copy=copy)



        return _C._to_dlpack_versioned(self, dl_device=dl_device, copy=copy)



    def __dlpack_device__(self) -> tuple[enum.IntEnum, int]:

        if has_torch_function_unary(self):

            return handle_torch_function(Tensor.__dlpack_device__, (self,), self)



        from torch.utils.dlpack import DLDeviceType



        device = self.device

        idx = device.index if device.index is not None else 0

        torch_device_type = device.type

        if torch_device_type == "cuda" and torch.version.hip is not None:

            device_type = DLDeviceType.kDLROCM

        elif torch_device_type == "cpu" and self.is_pinned():

            device_type = DLDeviceType.kDLCUDAHost

        elif torch_device_type == "cuda":

            device_type = DLDeviceType.kDLCUDA

        elif torch_device_type == "cpu":

            device_type = DLDeviceType.kDLCPU

        elif torch_device_type == "xpu":

            device_type = DLDeviceType.kDLOneAPI

        elif self.device.type == "privateuse1":

            device_type = DLDeviceType.kDLExtDev

        elif torch_device_type == "xla":

            import torch_xla



            if (

                len(torch_xla.real_devices()) <= 0

                or "cuda" not in torch_xla.real_devices()[0].lower()

            ):

                raise ValueError(f"Unknown device type {torch_device_type} for Dlpack")



            device_type = DLDeviceType.kDLCUDA

        elif torch_device_type == "mps":

            device_type = DLDeviceType.kDLMetal

        else:

            raise ValueError(f"Unknown device type {torch_device_type} for Dlpack")

        return (device_type, idx)



    __module__ = "torch"





def _convert(ret, cls):

    if cls is Tensor:

        return ret



    if isinstance(ret, Tensor) and not isinstance(ret, cls):

        ret = ret.as_subclass(cls)



    if isinstance(ret, (tuple, list)):

                                              

        ret = type(ret)(_convert(r, cls) for r in ret)



    return ret

