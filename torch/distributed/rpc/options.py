                          

from typing import Optional, Union



import torch



from . import _is_tensorpipe_available, constants as rpc_contants





DeviceType = Union[int, str, torch.device]



__all__ = ["TensorPipeRpcBackendOptions"]





def _to_device(device: DeviceType) -> torch.device:

    device = torch.device(device)

    if device.type != "cuda":

        raise ValueError(

            "`set_devices` expect a list of CUDA devices, but got "

            f"device type {device.type}."

        )

    return device





def _to_device_map(

    device_map: dict[DeviceType, DeviceType],

) -> dict[torch.device, torch.device]:

    full_device_map: dict[torch.device, torch.device] = {}

    reverse_map: dict[torch.device, torch.device] = {}

    for k, v in device_map.items():

        k, v = torch.device(k), torch.device(v)

        if v in reverse_map:

            raise ValueError(

                "`device_map` only supports 1-to-1 mapping, "

                f"trying to map {k} and {reverse_map[v]} to {v}"

            )

        full_device_map[k] = v

        reverse_map[v] = k

    return full_device_map





def _to_device_list(devices: list[DeviceType]) -> list[torch.device]:

    return list(map(_to_device, devices))





if _is_tensorpipe_available:                          

    from torch._C._distributed_rpc import _TensorPipeRpcBackendOptionsBase

else:

    _TensorPipeRpcBackendOptionsBase = object                                  





class TensorPipeRpcBackendOptions(_TensorPipeRpcBackendOptionsBase):

    



    def __init__(

        self,

        *,

        num_worker_threads: int = rpc_contants.DEFAULT_NUM_WORKER_THREADS,

        rpc_timeout: float = rpc_contants.DEFAULT_RPC_TIMEOUT_SEC,

        init_method: str = rpc_contants.DEFAULT_INIT_METHOD,

        device_maps: Optional[dict[str, dict[DeviceType, DeviceType]]] = None,

        devices: Optional[list[DeviceType]] = None,

        _transports: Optional[list] = None,

        _channels: Optional[list] = None,

    ):

        full_device_maps = (

            {}

            if device_maps is None

            else {k: _to_device_map(v) for k, v in device_maps.items()}

        )

        full_device_list = [] if devices is None else _to_device_list(devices)

        super().__init__(

            num_worker_threads,

            _transports,

            _channels,

            rpc_timeout,

            init_method,

            full_device_maps,

            full_device_list,

        )



    def set_device_map(self, to: str, device_map: dict[DeviceType, DeviceType]):

        

        full_device_map = _to_device_map(device_map)

        curr_device_maps = super().device_maps



        if to in curr_device_maps:

            for k, v in full_device_map.items():

                if k in curr_device_maps[to] and v != curr_device_maps[to][k]:

                    raise ValueError(

                        "`set_device_map` only supports 1-to-1 mapping, trying"

                        f" to map {k} to {v} and {curr_device_maps[to][k]}"

                    )



        super()._set_device_map(to, full_device_map)



    def set_devices(self, devices: list[DeviceType]):

        

        self.devices = _to_device_list(devices)

