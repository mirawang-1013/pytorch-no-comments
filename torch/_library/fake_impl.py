                          

import contextlib

import functools

from typing import Callable

from typing_extensions import deprecated



import torch

from torch._library.utils import Kernel, RegistrationHandle





class FakeImplHolder:

    



    def __init__(self, qualname: str):

        self.qualname: str = qualname

                                                                             

                                                                               

                                                                              

                                                                              

                                                                            

                         

        self.kernels: list[Kernel] = []



    @property

    def kernel(self):

        if len(self.kernels) == 0:

            return None

        return self.kernels[-1]



    @kernel.setter

    def kernel(self, value):

        raise RuntimeError("Unable to directly set kernel.")



    def register(

        self, func: Callable, source: str, lib, *, allow_override=False

    ) -> RegistrationHandle:

        



        if not allow_override:

            if self.kernel is not None:

                raise RuntimeError(

                    f"register_fake(...): the operator {self.qualname} "

                    f"already has an fake impl registered at "

                    f"{self.kernel.source}."

                )

            if torch._C._dispatch_has_kernel_for_dispatch_key(self.qualname, "Meta"):

                raise RuntimeError(

                    f"register_fake(...): the operator {self.qualname} "

                    f"already has an DispatchKey::Meta implementation via a "

                    f"pre-existing torch.library or TORCH_LIBRARY registration. "

                    f"Please either remove that registration or don't call "

                    f"register_fake."

                )



            if torch._C._dispatch_has_kernel_for_dispatch_key(

                self.qualname, "CompositeImplicitAutograd"

            ):

                raise RuntimeError(

                    f"register_fake(...): the operator {self.qualname} "

                    f"already has an implementation for this device type via a "

                    f"pre-existing registration to "

                    f"DispatchKey::CompositeImplicitAutograd."

                    f"CompositeImplicitAutograd operators do not need an fake "

                    f"impl; "

                    f"instead, the operator will decompose into its constituents "

                    f"and those "

                    f"can have fake impls defined on them."

                )



                                         

        kernel = Kernel(func, source)

        self.kernels.append(kernel)



        def deregister_fake_kernel():

            self.kernels.remove(kernel)



        meta_kernel = construct_meta_kernel(self.qualname, self)

        lib.impl(self.qualname, meta_kernel, "Meta", allow_override=allow_override)



        handle = RegistrationHandle(deregister_fake_kernel)

        return handle





def construct_meta_kernel(qualname: str, fake_impl_holder: FakeImplHolder) -> Callable:

    assert fake_impl_holder.kernel is not None



    @functools.wraps(fake_impl_holder.kernel.func)

    def meta_kernel(*args, **kwargs):

        assert fake_impl_holder.kernel is not None

        source = fake_impl_holder.kernel.source



        def error_on_ctx():

            raise RuntimeError(

                f"{qualname} ({source}): You're trying to run this operator "

                f"with meta Tensors (as opposed to FakeTensors), but this "

                f"operator may return an output Tensor with data-dependent shape. Meta "

                f"Tensors don't support operators with outputs that have data-dependent shapes "

                f"but FakeTensors do. "

                f"If your operator does not return an output with data-dependent shape, "

                f"make sure the FakeTensor and/or meta kernel does not call "

                f"torch.library.get_ctx(). Otherwise, please use FakeTensors."

            )



        with set_ctx_getter(error_on_ctx):

            return fake_impl_holder.kernel(*args, **kwargs)



    return meta_kernel





def get_none():

    return None





global_ctx_getter: Callable = get_none





@contextlib.contextmanager

def set_ctx_getter(ctx_getter):

    global global_ctx_getter

    prev = global_ctx_getter

    try:

        global_ctx_getter = ctx_getter

        yield

    finally:

        global_ctx_getter = prev





class FakeImplCtx:

    



    def __init__(self, _fake_mode, _op):

        self._fake_mode = _fake_mode

        self._shape_env = _fake_mode.shape_env

        self._op = _op



    @deprecated(

        "`create_unbacked_symint` is deprecated, please use `new_dynamic_size` instead",

        category=FutureWarning,

    )

    def create_unbacked_symint(self, *, min=2, max=None) -> torch.SymInt:

        return self.new_dynamic_size(min=min, max=max)



    def new_dynamic_size(self, *, min=0, max=None) -> torch.SymInt:

        

        if (

            self._shape_env is None

            or not self._shape_env.allow_dynamic_output_shape_ops

        ):

            raise torch._subclasses.fake_tensor.DynamicOutputShapeException(self._op)



        if isinstance(min, torch.SymInt) or isinstance(max, torch.SymInt):

            raise ValueError(

                f"ctx.new_dynamic_size(min={min}, max={max}): expected "

                f"min and max to be statically known ints but got SymInt. "

                f"This is not supported."

            )



        if min < 0:

            raise ValueError(

                f"ctx.new_dynamic_size(min={min}, ...): expected min to be "

                f"greater than or equal to 0: this API can only create "

                f"non-negative sizes."

            )



        return allocate_size(self._shape_env, min, max)





def allocate_size(shape_env, min_val=0, max_val=None):

    result = shape_env.create_unbacked_symint()

    torch.fx.experimental.symbolic_shapes._constrain_range_for_size(

        result, min=min_val, max=max_val

    )

    return result

