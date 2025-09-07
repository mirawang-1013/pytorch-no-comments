                          

from typing import Optional, Union



import torch

from torch._C import _get_privateuse1_backend_name, _rename_privateuse1_backend

from torch.overrides import handle_torch_function, has_torch_function_unary





__all__ = ["rename_privateuse1_backend", "generate_methods_for_privateuse1_backend"]



                                                                    

                                                                    

                                                                  

                              

_privateuse1_backend_name = "privateuseone"





def rename_privateuse1_backend(backend_name: str) -> None:

    

    _rename_privateuse1_backend(backend_name)

    global _privateuse1_backend_name

    _privateuse1_backend_name = backend_name





def _check_register_once(module, attr):

    if hasattr(module, attr):

        raise RuntimeError(

            f"The custom device module of {module} has already been registered with {attr}"

        )





def _normalization_device(

    custom_backend_name: str, device: Optional[Union[int, str, torch.device]] = None

) -> int:

    def _get_current_device_index():

        _get_device_index = "current_device"

        if hasattr(torch, custom_backend_name) and hasattr(

            getattr(torch, custom_backend_name), _get_device_index

        ):

            return getattr(getattr(torch, custom_backend_name), _get_device_index)()

        else:

                                            

            return 0



    if device is None:

        return _get_current_device_index()

                                                                                                         

                                                                              

    elif isinstance(device, str):

        device = torch.device(device)



                                                               

    if isinstance(device, torch.device):

        if device.type != custom_backend_name:

            raise RuntimeError(f"Invalid device, must be {custom_backend_name} device")

        elif device.index is None:

            device_idx = _get_current_device_index()

        else:

            device_idx = device.index

                                                                       

    else:

        device_idx = device

    return device_idx





def _generate_tensor_methods_for_privateuse1_backend(custom_backend_name: str) -> None:

    @property                      

    def wrap_tensor_backend(self: torch.Tensor) -> bool:

        if has_torch_function_unary(self):

                                                                                                  

            return handle_torch_function(wrap_tensor_backend.__get__, (self,), self)                              

        return self.device.type == custom_backend_name



    _check_register_once(torch.Tensor, f"is_{custom_backend_name}")

    wrap_tensor_backend.fget.__name__ = f"is_{custom_backend_name}"                              

    setattr(torch.Tensor, f"is_{custom_backend_name}", wrap_tensor_backend)



    def wrap_tensor_to(

        self: torch.Tensor,

        device: Optional[Union[int, torch.device]] = None,

        non_blocking=False,

        **kwargs,

    ) -> torch.Tensor:

        

        if has_torch_function_unary(self):

            return handle_torch_function(

                wrap_tensor_to,

                (self,),

                self,

                device=device,

                non_blocking=False,

                **kwargs,

            )

        device_idx = _normalization_device(custom_backend_name, device)

        return self.to(

            device=torch.device(f"{custom_backend_name}:{device_idx}"),

            non_blocking=non_blocking,

            **kwargs,

        )



    _check_register_once(torch.Tensor, custom_backend_name)

    wrap_tensor_to.__name__ = custom_backend_name

    setattr(torch.Tensor, custom_backend_name, wrap_tensor_to)





def _generate_module_methods_for_privateuse1_backend(custom_backend_name: str) -> None:

                                                                       

                                                                       

    if not hasattr(torch.Tensor, custom_backend_name):

        raise RuntimeError(

            f"Can not automatically generate {custom_backend_name}() method for torch.nn.Module."

            f"Because torch.Tensor doesn't has the method {custom_backend_name}()."

            f"For this error, you can try setting for_tensor=True."

        )



    def wrap_module_to(

        self: torch.nn.modules.module.T,

        device: Optional[Union[int, torch.device]] = None,

    ) -> torch.nn.modules.module.T:

        

        return self._apply(lambda t: getattr(t, custom_backend_name)(device))



    _check_register_once(torch.nn.Module, custom_backend_name)

    setattr(torch.nn.Module, custom_backend_name, wrap_module_to)





def _generate_packed_sequence_methods_for_privateuse1_backend(

    custom_backend_name: str,

) -> None:

                                                                                      

                                                                       

    if not hasattr(torch.Tensor, f"is_{custom_backend_name}") or not hasattr(

        torch.Tensor, custom_backend_name

    ):

        raise RuntimeError(

            f"Can not automatically generate is_{custom_backend_name}() or "

            f"{custom_backend_name}() method for torch.nn.utils.rnn.PackedSequence."

            f"Because torch.Tensor doesn't has the method is_{custom_backend_name}()"

            f"or {custom_backend_name}()."

            f"For this error, you can try setting for_tensor=True."

        )



    @property                      

    def wrap_tensor_backend(self: torch.nn.utils.rnn.PackedSequence) -> bool:

        return self.data.device.type == custom_backend_name



    _check_register_once(torch.nn.utils.rnn.PackedSequence, f"is_{custom_backend_name}")

    setattr(

        torch.nn.utils.rnn.PackedSequence,

        f"is_{custom_backend_name}",

        wrap_tensor_backend,

    )



    def wrap_module_to(

        self: torch.nn.utils.rnn.PackedSequence, *args, **kwargs

    ) -> torch.nn.utils.rnn.PackedSequence:

        

        ex = torch.tensor((), dtype=self.data.dtype, device=self.data.device).to(

            *args, **kwargs

        )

        if ex.device.type == custom_backend_name:

            return self.to(*args, **kwargs)

        kwargs.update({"device": custom_backend_name})

        return self.to(*args, **kwargs)



    _check_register_once(torch.nn.utils.rnn.PackedSequence, custom_backend_name)

    setattr(torch.nn.utils.rnn.PackedSequence, custom_backend_name, wrap_module_to)





def _generate_storage_methods_for_privateuse1_backend(

    custom_backend_name: str, unsupported_dtype: Optional[list[torch.dtype]] = None

) -> None:

                                                       

                                                     

    @property                      

    def wrap_storage_backend(self: torch.storage._StorageBase) -> bool:

        

        return self.device.type == custom_backend_name



    _check_register_once(torch.storage._StorageBase, f"is_{custom_backend_name}")

    setattr(

        torch.storage._StorageBase, f"is_{custom_backend_name}", wrap_storage_backend

    )



    def wrap_storage_to(self, device=None, non_blocking=False):

        

                                                                                                      

                                                                                                                   

        device_idx = _normalization_device(custom_backend_name, device)



        if getattr(self, f"is_{custom_backend_name}"):

                                                     

            if self.get_device() == device_idx:

                return self

                                                                                     

        if self.is_sparse:

            raise RuntimeError(

                f"Can not support a sparse storage move to {custom_backend_name} backend"

            )

                                              

        untyped_storage = torch.UntypedStorage(

            self.size(), device=torch.device(f"{custom_backend_name}:{device_idx}")

        )

        untyped_storage.copy_(self, non_blocking)

        return untyped_storage



    _check_register_once(torch.storage._StorageBase, custom_backend_name)

    setattr(torch.storage._StorageBase, custom_backend_name, wrap_storage_to)



                                                                      

                                                                               



    @property                      

    def wrap_typed_storage_backend(self: torch.storage.TypedStorage) -> bool:

        torch.storage._warn_typed_storage_removal()

        return self._untyped_storage.device.type == custom_backend_name



    _check_register_once(torch.TypedStorage, f"is_{custom_backend_name}")

    setattr(

        torch.storage.TypedStorage,

        f"is_{custom_backend_name}",

        wrap_typed_storage_backend,

    )



    def wrap_typed_storage_to(

        self: torch.storage.TypedStorage, device=None, non_blocking=False, **kwargs

    ) -> torch.storage.TypedStorage:

        torch.storage._warn_typed_storage_removal()

        if unsupported_dtype and self.dtype in unsupported_dtype:

            raise RuntimeError(

                f"Cannot create {custom_backend_name} storage "

                f"as {self.dtype} dtype is not supported by this backend"

            )

        custom_backend_storage: torch.UntypedStorage = getattr(

            self._untyped_storage, custom_backend_name

        )(device, non_blocking, **kwargs)

        return self._new_wrapped_storage(custom_backend_storage)



    _check_register_once(torch.TypedStorage, custom_backend_name)

    setattr(torch.TypedStorage, custom_backend_name, wrap_typed_storage_to)





def generate_methods_for_privateuse1_backend(

    for_tensor: bool = True,

    for_module: bool = True,

    for_packed_sequence: bool = True,

    for_storage: bool = False,

    unsupported_dtype: Optional[list[torch.dtype]] = None,

) -> None:

    

    custom_backend_name = _get_privateuse1_backend_name()



    if for_tensor:

        _generate_tensor_methods_for_privateuse1_backend(custom_backend_name)



    if for_module:

        _generate_module_methods_for_privateuse1_backend(custom_backend_name)



    if for_storage:

        _generate_storage_methods_for_privateuse1_backend(

            custom_backend_name, unsupported_dtype

        )



    if for_packed_sequence:

        _generate_packed_sequence_methods_for_privateuse1_backend(custom_backend_name)





def _get_custom_mod_func(func_name: str):

    

    assert isinstance(func_name, str), (

        f"func_name must be `str`, but got `{type(func_name)}`."

    )

    backend_name = _get_privateuse1_backend_name()

    custom_device_mod = getattr(torch, backend_name, None)                          

    function = getattr(custom_device_mod, func_name, None)                          

    if custom_device_mod is None or function is None:

        message = f"Try to call torch.{backend_name}.{func_name}. The backend must register a custom backend "

        message += f"module with `torch._register_device_module('{backend_name}', BackendModule)`. And "

        message += f"BackendModule needs to have the following API's:\n `{func_name}(*args, **kwargs)`. \n"

        raise RuntimeError(message)

    return function

