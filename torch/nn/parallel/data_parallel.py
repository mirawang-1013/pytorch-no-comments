                          

import operator

import warnings

from collections.abc import Sequence

from itertools import chain

from typing import Any, Generic, Optional, TypeVar, Union



import torch

from torch._utils import (

    _get_all_device_indices,

    _get_available_device_type,

    _get_device_index,

    _get_devices_properties,

)

from torch.nn.modules import Module

from torch.nn.parallel.parallel_apply import parallel_apply

from torch.nn.parallel.replicate import replicate

from torch.nn.parallel.scatter_gather import gather, scatter_kwargs





__all__ = ["DataParallel", "data_parallel"]





def _check_balance(device_ids: Sequence[Union[int, torch.device]]) -> None:

    imbalance_warn = """
    There is an imbalance between your GPUs. You may want to exclude GPU {} which
    has less than 75% of the memory or cores of GPU {}. You can do so by setting
    the device_ids argument to DataParallel, or by setting the CUDA_VISIBLE_DEVICES
    environment variable."""

    device_ids = [_get_device_index(x, True) for x in device_ids]

    dev_props = _get_devices_properties(device_ids)



    def warn_imbalance(get_prop):

        values = [get_prop(props) for props in dev_props]

        min_pos, min_val = min(enumerate(values), key=operator.itemgetter(1))

        max_pos, max_val = max(enumerate(values), key=operator.itemgetter(1))

        if min_val / max_val < 0.75:

            warnings.warn(

                imbalance_warn.format(device_ids[min_pos], device_ids[max_pos])

            )

            return True

        return False



    if warn_imbalance(lambda props: props.total_memory):

        return

    if warn_imbalance(lambda props: props.multi_processor_count):

        return





T = TypeVar("T", bound=Module)





class DataParallel(Module, Generic[T]):

    



                                                                      



    def __init__(

        self,

        module: T,

        device_ids: Optional[Sequence[Union[int, torch.device]]] = None,

        output_device: Optional[Union[int, torch.device]] = None,

        dim: int = 0,

    ) -> None:

        super().__init__()

        torch._C._log_api_usage_once("torch.nn.parallel.DataParallel")

        device_type = _get_available_device_type()

        if device_type is None or device_type == "mps":

            self.module = module

            self.device_ids = []

            return



        if device_ids is None:

            device_ids = _get_all_device_indices()



        if device_ids is None:

            raise RuntimeError("no available devices were found")



        if output_device is None:

            output_device = device_ids[0]



        self.dim = dim

        self.module = module

        self.device_ids = [_get_device_index(x, True) for x in device_ids]

        self.output_device = _get_device_index(output_device, True)

        self.src_device_obj = torch.device(device_type, self.device_ids[0])



        if device_type == "cuda":

            _check_balance(self.device_ids)



        if len(self.device_ids) == 1:

            self.module.to(self.src_device_obj)



    def forward(self, *inputs: Any, **kwargs: Any) -> Any:

        with torch.autograd.profiler.record_function("DataParallel.forward"):

            if not self.device_ids:

                return self.module(*inputs, **kwargs)



            for t in chain(self.module.parameters(), self.module.buffers()):

                if t.device != self.src_device_obj:

                    raise RuntimeError(

                        "module must have its parameters and buffers "

                        f"on device {self.src_device_obj} (device_ids[0]) but found one of "

                        f"them on device: {t.device}"

                    )



            inputs, module_kwargs = self.scatter(inputs, kwargs, self.device_ids)

                                                                                          

                                                                                              

            if not inputs and not module_kwargs:

                inputs = ((),)

                module_kwargs = ({},)



            if len(self.device_ids) == 1:

                return self.module(*inputs[0], **module_kwargs[0])

            replicas = self.replicate(self.module, self.device_ids[: len(inputs)])

            outputs = self.parallel_apply(replicas, inputs, module_kwargs)

            return self.gather(outputs, self.output_device)



    def replicate(

        self, module: T, device_ids: Sequence[Union[int, torch.device]]

    ) -> list[T]:

        return replicate(module, device_ids, not torch.is_grad_enabled())



    def scatter(

        self,

        inputs: tuple[Any, ...],

        kwargs: Optional[dict[str, Any]],

        device_ids: Sequence[Union[int, torch.device]],

    ) -> Any:

        return scatter_kwargs(inputs, kwargs, device_ids, dim=self.dim)



    def parallel_apply(

        self, replicas: Sequence[T], inputs: Sequence[Any], kwargs: Any

    ) -> list[Any]:

        return parallel_apply(

            replicas, inputs, kwargs, self.device_ids[: len(replicas)]

        )



    def gather(self, outputs: Any, output_device: Union[int, torch.device]) -> Any:

        return gather(outputs, output_device, dim=self.dim)





def data_parallel(

    module: Module,

    inputs: Any,

    device_ids: Optional[Sequence[Union[int, torch.device]]] = None,

    output_device: Optional[Union[int, torch.device]] = None,

    dim: int = 0,

    module_kwargs: Optional[Any] = None,

) -> torch.Tensor:

    

    if not isinstance(inputs, tuple):

        inputs = (inputs,) if inputs is not None else ()



    device_type = _get_available_device_type()



    if device_type is None:

        raise RuntimeError("device type could not be determined")



    if device_ids is None:

        device_ids = _get_all_device_indices()



    if device_ids is None:

        raise RuntimeError("no available devices were found")



    if output_device is None:

        output_device = device_ids[0]



    device_ids = [_get_device_index(x, True) for x in device_ids]

    output_device = _get_device_index(output_device, True)

    src_device_obj = torch.device(device_type, device_ids[0])



    for t in chain(module.parameters(), module.buffers()):

        if t.device != src_device_obj:

            raise RuntimeError(

                "module must have its parameters and buffers "

                f"on device {src_device_obj} (device_ids[0]) but found one of "

                f"them on device: {t.device}"

            )



    inputs, module_kwargs = scatter_kwargs(inputs, module_kwargs, device_ids, dim)

                                                                        

                                                                                      

    if not inputs and not module_kwargs:

        inputs = ((),)

        module_kwargs = ({},)



    assert module_kwargs is not None



    if len(device_ids) == 1:

        return module(*inputs[0], **module_kwargs[0])

    used_device_ids = device_ids[: len(inputs)]

    replicas = replicate(module, used_device_ids)

    outputs = parallel_apply(replicas, inputs, module_kwargs, used_device_ids)

    return gather(outputs, output_device, dim)

