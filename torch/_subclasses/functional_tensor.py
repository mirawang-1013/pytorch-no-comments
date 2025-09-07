                          

import contextlib

import warnings

import weakref

from abc import ABC, abstractmethod

from contextlib import AbstractContextManager

from typing import Any, Callable, Optional, Union



import torch

import torch.utils._pytree as pytree

from torch._C import _functionalization_reapply_views_tls as _reapply_views

from torch._ops import _get_dispatch_mode_pre_dispatch

from torch._subclasses.meta_utils import is_sparse_any

from torch.utils._python_dispatch import (

    _detect_infra_mode,

    _disable_infra_mode,

    return_and_correct_aliasing,

    TorchDispatchMode,

)





not_implemented_log = torch._logging.getArtifactLogger(__name__, "not_implemented")





                                                                           

                                                                               

                                                                             

                                                                            

                                                                             

                                                                               

                                                                                  

                                                                               

                         

                                                                                 

                                                                                

                                                                                    

                                                                                     

                                                     

def _conversion_method_template(**extra_kwargs):

    def _(self, *args, **kwargs):

        return self.to(*args, **{**kwargs, **extra_kwargs})



    return _





class FunctionalTensor(torch.Tensor):

    



    elem: torch.Tensor

                                                            

                                                                

    _mode_key = torch._C._TorchDispatchModeKey.FUNCTIONAL



                                                                               

                                                                                      

                                                   

                                                                                

                                                                   

                                                                                

                                                                             

    _extra_dispatch_keys = torch._C._additional_keys_to_prop_for_wrapper_tensors.add(

        torch._C.DispatchKey.ZeroTensor

    )



                                                                 

                                                                  

    metadata_fns = [

        torch.ops.aten.is_contiguous.default,                          

        torch.ops.aten.is_contiguous.memory_format,                          

        torch.ops.aten.is_strides_like_format.default,                          

        torch.ops.aten.is_non_overlapping_and_dense.default,                          

        torch.ops.aten.size.default,                          

        torch.ops.aten.sym_size.default,                          

        torch.ops.aten.stride.default,                          

        torch.ops.aten.sym_stride.default,                          

        torch.ops.aten.storage_offset.default,                          

        torch.ops.aten.sym_storage_offset.default,                          

        torch.ops.aten.numel.default,                          

        torch.ops.aten.sym_numel.default,                          

        torch.ops.aten.dim.default,                          

        torch.ops.prim.device.default,                          

    ]



                                                                                    

    _inference_mode_base: Optional["FunctionalTensor"] = None



    def __new__(cls, elem, mode):

        assert torch._is_functional_tensor(elem)



                                                                                                         

                                                                      

                                                                                                              

                                                            

                                                                                                   

                     

                    

                                                                                               

                                                                                                 

                                                                                             

                                                  

                                

                                                            

                      

                                             

               

        extra_dispatch_keys = (

            FunctionalTensor._extra_dispatch_keys & torch._C._dispatch_keys(elem)

        )



        out = torch.Tensor._make_wrapper_subclass(

                                                                                               

                                                                                                

                                                     

                                                                                                               

            cls,

            elem.shape,         

            elem.stride() if not is_sparse_any(elem) else None,           

            (

                elem.storage_offset() if not is_sparse_any(elem) else None

            ),                  

            None,                 

            elem.dtype,         

            elem.layout,          

            elem.device,          

            False,              

            elem.requires_grad,                 

            None,                                 

            False,                   

            False,                   

            extra_dispatch_keys,                        

        )

        torch._C._set_throw_on_mutable_data_ptr(out)

        out.elem = elem



        if (

            not mode.export

            and torch.is_inference_mode_enabled()

            and torch._inductor.config.enable_auto_functionalized_v2

        ):

            if out.is_base_tensor():

                out._inference_mode_base = None

                                                                                                           

                                                  

                mode._storage_to_base[out.elem.untyped_storage()] = out

            else:

                out._inference_mode_base = mode._storage_to_base[

                    out.elem.untyped_storage()

                ]

                assert out._inference_mode_base is not None

        return out



    def __torch_dispatch__(self, func, types, args=(), kwargs=None):                          

        unrecognized_types = [

            t

            for t in types

            if t not in [torch.Tensor, torch._subclasses.FakeTensor, FunctionalTensor]

        ]

        if unrecognized_types:

            not_implemented_log.debug(

                "FunctionalTensor unrecognized subclass(es): %s", unrecognized_types

            )

            return NotImplemented



        if kwargs is None:

            kwargs = {}



                                                                                    

                                                                                                

                                                                                                

        if func in FunctionalTensor.metadata_fns:

                                                                                                          

                                                                                                 

                                                                                                       

            assert len(kwargs) == 0

            if func in [

                torch.ops.aten.is_strides_like_format.default,

                torch.ops.aten.is_contiguous.memory_format,

            ]:

                assert len(args) == 2 and isinstance(args[0], FunctionalTensor)

                return func(torch._from_functional_tensor(args[0].elem), args[1])

            assert len(args) == 1 and isinstance(args[0], FunctionalTensor)



            return func(torch._from_functional_tensor(args[0].elem))

                                                                                                        

                                                                

                                                                                                                              

                                                                                                                            

                                                                                                             

                                                                                             

                                                                  

        raise RuntimeError(

            "Attempting to use FunctionalTensor on its own. Instead, please use it with a corresponding FunctionalTensorMode()"

        )



    def __repr__(self) -> str:                          

        return f"FunctionalTensor({repr(self.elem)})"



    @staticmethod

    def to_functional(x):

                                               



        assert not torch._is_functional_tensor(x)

                                                                              

                                            

                                                                                                              

                                                             

        x_functional = torch._to_functional_tensor(x)

                                                                   

                                                                                             

                                                        

                                                                                    

                                             



        functional_mode = _detect_infra_mode(torch._C._TorchDispatchModeKey.FUNCTIONAL)

        assert functional_mode is not None



        with functional_mode:

            torch._mirror_autograd_meta_to(x, x_functional)                              

            out = FunctionalTensor(x_functional, functional_mode)

            torch._mirror_autograd_meta_to(x_functional, out)                              

        return out



    def from_functional(self):

        torch._sync(self)

        return torch._from_functional_tensor(self.elem)



    def is_base_tensor(self) -> bool:

        return torch._is_functional_tensor_base(self.elem)



    def replace_(self, output) -> None:

        torch._functionalize_replace(self.elem, output)



    def commit_update(self) -> None:

        torch._functionalize_commit_update(self.elem)



    def sync(self) -> None:

        torch._functionalize_sync(self.elem)



    def mark_mutation_hidden_from_autograd(self) -> None:

        torch._functionalize_mark_mutation_hidden_from_autograd(self.elem)



    def tolist(self) -> Any:

        if self.elem.dim() == 0:

            return self.elem.item()

        elif self.elem.dim() == 1:

            return [elem.item() for elem in self.elem]

        else:

            return [elem.tolist() for elem in self.elem]



    def to(self, *args, **kwargs):

        if _detect_infra_mode(torch._C._TorchDispatchModeKey.FUNCTIONAL).export:

            torch.ops.aten._assert_tensor_metadata(

                self,

                dtype=self.dtype,

                device=self.device,

                layout=self.layout,

            )

        return super().to(*args, **kwargs)



    def cuda(self, device=None, *args, **kwargs):

        device = device or torch.cuda.current_device()

        if len(args) > 0:

            return self.to(device, *args, **kwargs)

        else:

            return self.to(device=device, **kwargs)



    char = _conversion_method_template(dtype=torch.int8)

    cpu = _conversion_method_template(device=torch.device("cpu"))

    bfloat16 = _conversion_method_template(dtype=torch.bfloat16)

    byte = _conversion_method_template(dtype=torch.uint8)

    double = _conversion_method_template(dtype=torch.float64)

    float = _conversion_method_template(dtype=torch.float32)

    bool = _conversion_method_template(dtype=torch.bool)

    half = _conversion_method_template(dtype=torch.float16)

    int = _conversion_method_template(dtype=torch.int32)

    long = _conversion_method_template(dtype=torch.int64)



                                                                       

    def to_dense(self):                          

        return self.elem.to_dense()



    @property

    def layout(self):                          

        return self.elem.layout



    def __bool__(self):

        return bool(self.item())





class FunctionalTensorMode(TorchDispatchMode):

    def __init__(self, pre_dispatch=False, export=False, _allow_token_discovery=False):

        super().__init__()

        self.export = export

        self.is_on_stack = False

        self.enter_stack = []

                                                                

                                                                    

        self._mode_key = torch._C._TorchDispatchModeKey.FUNCTIONAL

        self.pre_dispatch = pre_dispatch

                                                                          

        self._dispatch_key = torch._C.DispatchKey.PreDispatch if pre_dispatch else None                              

                                                                                       

                                                                  

        self._tokens: dict[Any, torch.Tensor] = {}



                                       

        self._tokens_forward_output: dict[Any, torch.Tensor] = {}



                                                              

                                                                             

                                                                           

                                                                             

                                                                            

                                                                          

                                                                    

        self._allow_token_discovery = _allow_token_discovery



        self._storage_to_base: weakref.WeakKeyDictionary[

            torch.storage.UntypedStorage, Optional[FunctionalTensor]

        ] = weakref.WeakKeyDictionary()



                                                     

    def __enter__(self):

        def _get_prev_mode():

            if self._dispatch_key == torch._C.DispatchKey.PreDispatch:

                return _get_dispatch_mode_pre_dispatch(

                    torch._C._TorchDispatchModeKey.FUNCTIONAL

                )

            return torch._C._get_dispatch_mode(

                torch._C._TorchDispatchModeKey.FUNCTIONAL

            )



        if _get_prev_mode() is None:

            self.enter_stack.append(True)

            return super().__enter__()

        else:

            self.enter_stack.append(False)

            return self



    def __exit__(self, a, b, c):

        is_on_stack = self.enter_stack.pop()

        if is_on_stack:

            super().__exit__(a, b, c)



    def __torch_dispatch__(self, func, types, args=(), kwargs=None):

        if kwargs is None:

            kwargs = {}



        unrecognized_types = [

            t

            for t in types

            if not issubclass(t, torch._subclasses.FakeTensor)

            and t not in [torch.Tensor, FunctionalTensor]

        ]



        if unrecognized_types:

            not_implemented_log.debug(

                "FunctionalTensor unrecognized subclass(es): %s", unrecognized_types

            )

            return NotImplemented



        def _can_decompose(func):

                                                                                        

                                               

            if self.export and func == torch.ops.aten.dropout.default:

                return False



                                                                                      

            from torch._decomp import _should_decompose_because_unsafe_op



            if _should_decompose_because_unsafe_op(func):

                return True



                                                                                    

                                                                                                                

                                                                                                          

                                                                                                

            alias_info_present = any(arg.alias_info for arg in func._schema.arguments)

            if alias_info_present or func._schema.is_mutable:

                return True



                                                                             

                                                                     

                                                                               

                                                                                          

                                                                               

                          

            if self.export:

                if self.pre_dispatch:

                                                                                                        

                    if func.namespace not in ["aten", "prim"] and func._can_decompose():

                        warnings.warn(

                            f"At pre-dispatch tracing, we assume that any custom op marked with "

                            f"CompositeImplicitAutograd and have functional schema are safe to not decompose. "

                            f"Found {func} to be one such op."

                        )

                    return False

                return True



                                                                               

            return True



        if (

            func not in FunctionalTensor.metadata_fns

            and _can_decompose(func)

                                                                              

                              

            and torch._C._dispatch_has_kernel(func.name())

        ):

            with self:

                r = func.decompose(*args, **kwargs)

                if r is not NotImplemented:

                    return r



        def wrap(x):

                                                                                     

                                                                 

                                                          

            assert not isinstance(x, FunctionalTensor)

            if isinstance(x, torch.Tensor) and torch._is_functional_tensor(x):

                return FunctionalTensor(x, self)

            return x



        def unwrap(x):

            return x.elem



        from torch._higher_order_ops.auto_functionalize import (

            can_auto_functionalize,

            do_auto_functionalize,

            do_auto_functionalize_v2,

        )



        if can_auto_functionalize(

            func

        ) and not torch._C._dispatch_has_kernel_for_dispatch_key(

            func.name(), torch._C.DispatchKey.Functionalize

        ):

            import torch._inductor.config as inductor_config



            if self.export or not inductor_config.enable_auto_functionalized_v2:

                return do_auto_functionalize(self, func, args, kwargs)

            else:

                return do_auto_functionalize_v2(self, func, args, kwargs)



        from torch._higher_order_ops.effects import handle_effects, has_effects



        if has_effects(func, args, kwargs):

            assert not torch._C._dispatch_has_kernel_for_dispatch_key(

                func.name(), torch._C.DispatchKey.Functionalize

            )

            return handle_effects(

                self._allow_token_discovery, self._tokens, func, args, kwargs

            )



        args_unwrapped, kwargs_unwrapped = pytree.tree_map_only(

            FunctionalTensor, unwrap, (args, kwargs)

        )



                                                                                          

                                                                                                        

                                                                                                         

        is_included = torch._C._dispatch_tls_is_dispatch_key_included(

            torch._C.DispatchKey.Functionalize

        )

        is_excluded = torch._C._dispatch_tls_is_dispatch_key_excluded(

            torch._C.DispatchKey.Functionalize

        )

        assert is_excluded or not is_included

        include_to_set = (

            torch._C._dispatch_tls_local_include_set()

            | torch._C.DispatchKeySet(torch._C.DispatchKey.Functionalize)

        )

        exclude_to_set = (

            torch._C._dispatch_tls_local_exclude_set().remove(

                torch._C.DispatchKey.Functionalize

            )

            - FunctionalTensor._extra_dispatch_keys

        )



                                                                                   

                                                                                                

        with torch._C._ForceDispatchKeyGuard(include_to_set, exclude_to_set):

            try:

                                                                                              

                old_apply_views = torch._functionalize_enable_reapply_views(True)                              



                                                                                              

                                                                                    

                if func in FunctionalTensor.metadata_fns:

                    outs_unwrapped = func(*args_unwrapped, **kwargs_unwrapped)

                    outs_wrapped = pytree.tree_map_only(

                        torch.Tensor, wrap, outs_unwrapped

                    )

                else:

                                                                                                             

                                                                                                         

                                                                                                            

                                                                                                            

                                               

                    outs_unwrapped = func._op_dk(

                        torch._C.DispatchKey.Functionalize,

                        *args_unwrapped,

                        **kwargs_unwrapped,

                    )



                    if self.export:

                        if func == torch.ops.aten.dropout.default:

                            torch._freeze_functional_tensor(outs_unwrapped)                              

                    outs_wrapped = pytree.tree_map_only(

                        torch.Tensor, wrap, outs_unwrapped

                    )

            finally:

                torch._disable_functionalization()

                torch._functionalize_enable_reapply_views(old_apply_views)                              



        is_included = torch._C._dispatch_tls_is_dispatch_key_included(

            torch._C.DispatchKey.Functionalize

        )

        is_excluded = torch._C._dispatch_tls_is_dispatch_key_excluded(

            torch._C.DispatchKey.Functionalize

        )

        assert is_excluded or not is_included



        if (

                                                                                          

            not any(

                isinstance(x, FunctionalTensor)

                for x in pytree.tree_leaves(outs_wrapped)

            )

                                                                                           

                                                                                       

                                                          

                                                                   

            or func == torch.ops.aten.lift_fresh.default

        ):

            return outs_wrapped

                                                                                                      

        if (

            torch.Tag.inplace_view in func.tags

            and func is not torch.ops.aten.set_.source_Tensor

        ):

            with torch.utils._mode_utils.no_dispatch():

                func(*args, **kwargs)

                                                                                                                             

                                                                                                                              

                                                                

                                                                                                                           

        return return_and_correct_aliasing(func, args, kwargs, outs_wrapped)



    @classmethod

    def is_infra_mode(cls) -> bool:

        return True





@contextlib.contextmanager

def disable_functional_mode():

    return _disable_infra_mode(torch._C._TorchDispatchModeKey.FUNCTIONAL)





                                                   

                                                                           

                                                                     

                                                        

                                 

                                                                    

                                                                                     

                                                          

def dispatch_functionalize(func, mode: FunctionalTensorMode = FunctionalTensorMode()):

                                        

    def to_fun(t):

        if isinstance(t, torch.Tensor):

            return FunctionalTensor.to_functional(t)

        return t



    def from_fun(t):

        if not isinstance(t, FunctionalTensor):

                                 

            if isinstance(t, torch.Tensor):

                assert not torch._is_functional_tensor(t)

            return t

        torch._sync(t)

        return torch._from_functional_tensor(t.elem)



    def inner(*args, **kwargs):

        disable_above = torch._C._ExcludeDispatchKeyGuard(

            torch._C.DispatchKeySet(torch._C.DispatchKey.Functionalize)

        )

        with disable_above, mode:

            func_args = pytree.tree_map_only(torch.Tensor, to_fun, args)

            func_kwargs = pytree.tree_map_only(torch.Tensor, to_fun, kwargs)

            func_outputs = func(*func_args, **func_kwargs)

            outputs = pytree.tree_map_only(FunctionalTensor, from_fun, func_outputs)



            return outputs



    return inner





class BaseFunctionalizeAPI(ABC):

    @abstractmethod

    def wrap_tensors(self, args: tuple[Any]) -> tuple[Any]:

        pass



    @abstractmethod

    def unwrap_tensors(

        self, args: Union[torch.Tensor, tuple[torch.Tensor, ...]]

    ) -> Any:

        pass



    @abstractmethod

    def functionalize(self, inner_f: Callable) -> Callable:

        pass



    @abstractmethod

    def redispatch_to_next(self) -> AbstractContextManager:

        pass



    @abstractmethod

    def replace(self, input_tensor, output_tensor) -> None:

        pass



    @abstractmethod

    def commit_update(self, tensor) -> None:

        pass



    @abstractmethod

    def sync(self, tensor) -> None:

        pass



    @abstractmethod

    def mark_mutation_hidden_from_autograd(self, tensor) -> None:

        pass





class PythonFunctionalizeAPI(BaseFunctionalizeAPI):

    def __init__(

        self, mode: Optional[FunctionalTensorMode] = None, pre_dispatch: bool = False

    ) -> None:

        super().__init__()

        self.mode = mode if mode else FunctionalTensorMode()

        self.pre_dispatch = pre_dispatch



    def wrap_tensors(self, args: tuple[Any]) -> tuple[Any]:

        with self.mode:

            return torch.utils._pytree.tree_map_only(

                torch.Tensor, FunctionalTensor.to_functional, args

            )



    def unwrap_tensors(

        self, args: Union[torch.Tensor, tuple[torch.Tensor, ...], list[torch.Tensor]]

    ) -> Any:

        return torch.utils._pytree.tree_map_only(

            FunctionalTensor, FunctionalTensor.from_functional, args

        )



    def functionalize(self, inner_f: Callable) -> Callable:

        return dispatch_functionalize(inner_f, self.mode)



    def redispatch_to_next(self) -> AbstractContextManager:

                                                              

                                                                 

                                                                          

                                                                          

                                                  

        return contextlib.nullcontext()



    def replace(self, input_tensor, output_tensor) -> None:

        assert isinstance(input_tensor, FunctionalTensor)

        assert not isinstance(output_tensor, FunctionalTensor)

        input_tensor.replace_(output_tensor)



    def commit_update(self, tensor) -> None:

        assert isinstance(tensor, FunctionalTensor)

        tensor.commit_update()



    def sync(self, tensor) -> None:

        assert isinstance(tensor, FunctionalTensor)

        tensor.sync()



    def mark_mutation_hidden_from_autograd(self, tensor) -> None:

        assert isinstance(tensor, FunctionalTensor)

        tensor.mark_mutation_hidden_from_autograd()





class CppFunctionalizeAPI(BaseFunctionalizeAPI):

    def wrap_tensors(self, args: tuple[Any]) -> tuple[Any]:

        from torch._functorch.eager_transforms import _wrap_all_tensors_to_functional



        return _wrap_all_tensors_to_functional(args, level=0)



    def unwrap_tensors(

        self, args: Union[torch.Tensor, tuple[torch.Tensor, ...]]

    ) -> Union[torch.Tensor, tuple[torch.Tensor, ...]]:

        from torch._functorch.eager_transforms import (

            _unwrap_all_tensors_from_functional,

        )



        return _unwrap_all_tensors_from_functional(args, reapply_views=_reapply_views())



    def functionalize(self, inner_f: Callable) -> Callable:

        return torch.func.functionalize(inner_f)



    def redispatch_to_next(self) -> AbstractContextManager:

        return torch._C._ExcludeDispatchKeyGuard(

            torch._C.DispatchKeySet(torch._C.DispatchKey.Functionalize)

        )



    def replace(self, input_tensor, output_tensor) -> None:

        torch._functionalize_replace(input_tensor, output_tensor)



    def commit_update(self, tensor) -> None:

        torch._functionalize_commit_update(tensor)



    def sync(self, tensor) -> None:

        torch._functionalize_sync(tensor)



    def mark_mutation_hidden_from_autograd(self, tensor) -> None:

        torch._functionalize_mark_mutation_hidden_from_autograd(tensor)





class FunctorchFunctionalizeAPI(BaseFunctionalizeAPI):

    def __init__(self, interpreter):

        self.interpreter = interpreter



    def wrap_tensors(self, args: tuple[Any]) -> tuple[Any]:

        from torch._functorch.eager_transforms import _wrap_all_tensors_to_functional



        return _wrap_all_tensors_to_functional(args, level=self.interpreter.level())



    def unwrap_tensors(

        self, args: Union[torch.Tensor, tuple[torch.Tensor, ...]]

    ) -> Union[torch.Tensor, tuple[torch.Tensor, ...]]:

        from torch._functorch.eager_transforms import (

            _unwrap_all_tensors_from_functional,

        )



        return _unwrap_all_tensors_from_functional(

            args, reapply_views=self.interpreter.functionalize_add_back_views()

        )



    def functionalize(self, inner_f: Callable) -> Callable:

        return torch.func.functionalize(

            inner_f,

            remove=(

                "mutations_and_views"

                if self.interpreter.functionalize_add_back_views()

                else "mutations"

            ),

        )



    def redispatch_to_next(self) -> AbstractContextManager:

        return self.interpreter.lower()



    def replace(self, input_tensor, output_tensor) -> None:

        torch._functionalize_replace(input_tensor, output_tensor)



    def commit_update(self, tensor) -> None:

        torch._functionalize_commit_update(tensor)



    def sync(self, tensor) -> None:

        torch._functionalize_sync(tensor)



    def mark_mutation_hidden_from_autograd(self, tensor) -> None:

        torch._functionalize_mark_mutation_hidden_from_autograd(tensor)





def mb_unwrap_functional_tensor(tensor: torch.Tensor):

    if isinstance(tensor, FunctionalTensor):

        return torch._from_functional_tensor(tensor.elem)

    return tensor

