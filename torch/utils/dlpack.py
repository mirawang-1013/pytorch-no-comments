from typing import Any, Optional



import torch

import enum



from torch._C import _to_dlpack as to_dlpack

from torch.types import Device as _Device



__all__ = [

    "DLDeviceType",

    "from_dlpack",

]



class DLDeviceType(enum.IntEnum):

                                                               

    kDLCPU = 1,

    kDLCUDA = 2,

    kDLCUDAHost = 3,

    kDLOpenCL = 4,

    kDLVulkan = 7,

    kDLMetal = 8,

    kDLVPI = 9,

    kDLROCM = 10,

    kDLROCMHost = 11,

    kDLExtDev = 12,

    kDLCUDAManaged = 13,

    kDLOneAPI = 14,

    kDLWebGPU = 15,

    kDLHexagon = 16,

    kDLMAIA = 17,





torch._C._add_docstr(to_dlpack, r"""to_dlpack(tensor) -> PyCapsule

Returns an opaque object (a "DLPack capsule") representing the tensor.

.. note::
  ``to_dlpack`` is a legacy DLPack interface. The capsule it returns
  cannot be used for anything in Python other than use it as input to
  ``from_dlpack``. The more idiomatic use of DLPack is to call
  ``from_dlpack`` directly on the tensor object - this works when that
  object has a ``__dlpack__`` method, which PyTorch and most other
  libraries indeed have now.

.. warning::
  Only call ``from_dlpack`` once per capsule produced with ``to_dlpack``.
  Behavior when a capsule is consumed multiple times is undefined.

Args:
    tensor: a tensor to be exported

The DLPack capsule shares the tensor's memory.
""")





                                                                            

                                                        

def from_dlpack(

    ext_tensor: Any,

    *,

    device: Optional[_Device] = None,

    copy: Optional[bool] = None

) -> 'torch.Tensor':

    

    if hasattr(ext_tensor, '__dlpack__'):

                                                                                                  

                                                                                                

        kwargs: dict[str, Any] = {}

        kwargs["max_version"] = (1, 0)



        if copy is not None:

            kwargs["copy"] = copy



                                     

                                                                               

                                                  

        if device is not None:

            if isinstance(device, str):

                device = torch.device(device)

            assert isinstance(device, torch.device), (

                f"from_dlpack: unsupported device type: {type(device)}"

            )

            kwargs["dl_device"] = torch._C._torchDeviceToDLDevice(device)



        ext_device = ext_tensor.__dlpack_device__()

                                                                        

                

        if ext_device[0] in (DLDeviceType.kDLCUDA, DLDeviceType.kDLROCM):

            stream = torch.cuda.current_stream(f'cuda:{ext_device[1]}')

                                                                         

                                                 

                                                                                 

                                        

                                                                                                                                        

            is_cuda = ext_device[0] == DLDeviceType.kDLCUDA

                                                                            

                               

            stream_ptr = 1 if is_cuda and stream.cuda_stream == 0 else stream.cuda_stream

            kwargs["stream"] = stream_ptr



        try:

                                                                             

            dlpack = ext_tensor.__dlpack__(**kwargs)

        except TypeError:

                                                                            

            kwargs.pop("max_version")

            dlpack = ext_tensor.__dlpack__(**kwargs)



    else:

        assert device is None and copy is None, (

            "device and copy kwargs not supported when ext_tensor is "

            "already a DLPack capsule."

        )

                                              

        dlpack = ext_tensor

    return torch._C._from_dlpack(dlpack)

