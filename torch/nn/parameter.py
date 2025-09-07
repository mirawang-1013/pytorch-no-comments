from collections import OrderedDict

from typing import Any



import torch

from torch._C import _disabled_torch_function_impl





__all__ = [

    "Parameter",

    "UninitializedParameter",

    "is_lazy",

    "Buffer",

    "UninitializedBuffer",

    "UninitializedTensorMixin",

]





                                                                                 

class _ParameterMeta(torch._C._TensorMeta):

                                                                                                           

    def __instancecheck__(self, instance):

        if self is Parameter:

            if isinstance(instance, torch.Tensor) and getattr(

                instance, "_is_param", False

            ):

                return True

        return super().__instancecheck__(instance)





class Parameter(torch.Tensor, metaclass=_ParameterMeta):

    



    def __new__(cls, data=None, requires_grad=True):

        if data is None:

            data = torch.empty(0)

        if type(data) is torch.Tensor or type(data) is Parameter:

                                                                             

                                                                                          

            return torch.Tensor._make_subclass(cls, data, requires_grad)



                                                                                         

        t = data.detach().requires_grad_(requires_grad)

        if type(t) is not type(data):

            raise RuntimeError(

                f"Creating a Parameter from an instance of type {type(data).__name__} "

                "requires that detach() returns an instance of the same type, but return "

                f"type {type(t).__name__} was found instead. To use the type as a "

                "Parameter, please correct the detach() semantics defined by "

                "its __torch_dispatch__() implementation."

            )

        t._is_param = True

        return t



                                                                                                

                                                                                                 

    def __deepcopy__(self, memo):

        if id(self) in memo:

            return memo[id(self)]

        else:

            result = type(self)(

                self.data.clone(memory_format=torch.preserve_format), self.requires_grad

            )

            memo[id(self)] = result

            return result



    def __repr__(self):

        return "Parameter containing:\n" + super().__repr__()



    def __reduce_ex__(self, proto):

        state = torch._utils._get_obj_state(self)



                                          

        hooks = OrderedDict()

        if not state:

            return (

                torch._utils._rebuild_parameter,

                (self.data, self.requires_grad, hooks),

            )



        return (

            torch._utils._rebuild_parameter_with_state,

            (self.data, self.requires_grad, hooks, state),

        )



    __torch_function__ = _disabled_torch_function_impl





class UninitializedTensorMixin:

    _allowed_methods = [

        torch.Tensor.__hash__,

        torch.Tensor.size,

        torch.Tensor.copy_,

        torch.Tensor.is_complex,

        torch.Tensor.is_floating_point,

        torch.Tensor.half,

        torch.Tensor.float,

        torch.Tensor.double,

        torch.Tensor.char,

        torch.Tensor.short,

        torch.Tensor.int,

        torch.Tensor.long,

        torch.Tensor.cuda,

        torch.Tensor.cpu,

        torch.Tensor.to,

        torch.Tensor.get_device,

        torch._has_compatible_shallow_copy_type,

    ]



    def materialize(self, shape, device=None, dtype=None):

        

        if device is None:

            device = self.data.device

        if dtype is None:

            dtype = self.data.dtype

        self.data = torch.empty(shape, device=device, dtype=dtype)

        self.__class__ = self.cls_to_become



    @property

    def shape(self):

        raise RuntimeError(

            "Can't access the shape of an uninitialized parameter or buffer. "

            "This error usually happens in `load_state_dict` when trying to load "

            "an uninitialized parameter into an initialized one. "

            "Call `forward` to initialize the parameters before accessing their attributes."

        )



    def share_memory_(self):

        raise RuntimeError(

            "Can't share memory on an uninitialized parameter or buffer. "

            "Call `forward` to initialize the parameters before calling "

            "`module.share_memory()`."

        )



    def __repr__(self):

        return f"<{self.__class__.__name__}>"



    def __reduce_ex__(self, proto):

                                          

        return (self.__class__, (self.requires_grad,))



    @classmethod

    def __torch_function__(cls, func, types, args=(), kwargs=None):

                                                                          

                                

        if func in cls._allowed_methods or func.__class__.__name__ == "method-wrapper":

            if kwargs is None:

                kwargs = {}

            return super().__torch_function__(func, types, args, kwargs)

        raise ValueError(

            f"Attempted to use an uninitialized parameter in {func}. "

            "This error happens when you are using a `LazyModule` or "

            f"explicitly manipulating `torch.nn.parameter.{cls.__name__}` "

            "objects. When using LazyModules Call `forward` with a dummy batch "

            "to initialize the parameters before calling torch functions"

        )





def is_lazy(param: Any) -> bool:

    

    return isinstance(param, UninitializedTensorMixin)





class UninitializedParameter(UninitializedTensorMixin, Parameter):

    



    cls_to_become = Parameter



    def __new__(cls, requires_grad=True, device=None, dtype=None) -> None:

        factory_kwargs = {"device": device, "dtype": dtype}

        data = torch.empty(0, **factory_kwargs)

        return torch.Tensor._make_subclass(cls, data, requires_grad)



    def __deepcopy__(self, memo):

        if id(self) in memo:

            return memo[id(self)]

        else:

            result = type(self)(self.requires_grad, self.data.device, self.data.dtype)

            memo[id(self)] = result

            return result





                                                                              

class _BufferMeta(torch._C._TensorMeta):

                                                                                                         

    def __instancecheck__(self, instance):

        if self is Buffer:

            if isinstance(instance, torch.Tensor) and getattr(

                instance, "_is_buffer", False

            ):

                return True

        return super().__instancecheck__(instance)





class Buffer(torch.Tensor, metaclass=_BufferMeta):

    



    def __new__(cls, data=None, *, persistent=True):

        if data is None:

            data = torch.empty(0)



        t = data.detach().requires_grad_(data.requires_grad)

        t.persistent = persistent

        t._is_buffer = True

        return t



    __torch_function__ = _disabled_torch_function_impl





class UninitializedBuffer(UninitializedTensorMixin, torch.Tensor):

    



    cls_to_become = torch.Tensor



    def __new__(

        cls, requires_grad=False, device=None, dtype=None, persistent=True

    ) -> None:

        factory_kwargs = {"device": device, "dtype": dtype}

        data = torch.empty(0, **factory_kwargs)

        ret = torch.Tensor._make_subclass(cls, data, requires_grad)

        ret.persistent = persistent

        ret._is_buffer = True

        return ret

