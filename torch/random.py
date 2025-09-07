                          

import contextlib

import warnings

from collections.abc import Generator



import torch

from torch._C import default_generator





def set_rng_state(new_state: torch.Tensor) -> None:

    

    default_generator.set_state(new_state)





def get_rng_state() -> torch.Tensor:

    

    return default_generator.get_state()





def manual_seed(seed) -> torch._C.Generator:

    

    seed = int(seed)

    import torch.cuda



    if not torch.cuda._is_in_bad_fork():

        torch.cuda.manual_seed_all(seed)



    import torch.mps



    if not torch.mps._is_in_bad_fork():

        torch.mps.manual_seed(seed)



    import torch.xpu



    if not torch.xpu._is_in_bad_fork():

        torch.xpu.manual_seed_all(seed)



    _seed_custom_device(seed)



    return default_generator.manual_seed(seed)





def seed() -> int:

    

    seed = default_generator.seed()

    import torch.cuda



    if not torch.cuda._is_in_bad_fork():

        torch.cuda.manual_seed_all(seed)



    import torch.mps



    if not torch.mps._is_in_bad_fork():

        torch.mps.manual_seed(seed)



    import torch.xpu



    if not torch.xpu._is_in_bad_fork():

        torch.xpu.manual_seed_all(seed)



    _seed_custom_device(seed)



    return seed





def _seed_custom_device(seed) -> None:

    

    seed = int(seed)

    custom_backend_name = torch._C._get_privateuse1_backend_name()

    if hasattr(torch, custom_backend_name):

        custom_device_mod = getattr(torch, custom_backend_name)

        _bad_fork_name = "_is_in_bad_fork"

        _seed_all_name = "manual_seed_all"

        if hasattr(custom_device_mod, _bad_fork_name) and hasattr(

            custom_device_mod, _seed_all_name

        ):

            if not getattr(custom_device_mod, _bad_fork_name)():

                getattr(custom_device_mod, _seed_all_name)(seed)

        else:

            message = f"Set seed for `{custom_backend_name}` device does not take effect, please add API's "

            message += f"`{_bad_fork_name}` and `{_seed_all_name}` to `{custom_backend_name}` device module."

            warnings.warn(message, UserWarning, stacklevel=3)





def initial_seed() -> int:

    

    return default_generator.initial_seed()





_fork_rng_warned_already = False





@contextlib.contextmanager

def fork_rng(

    devices=None,

    enabled=True,

    _caller="fork_rng",

    _devices_kw="devices",

    device_type="cuda",

) -> Generator:

    



    if device_type == "meta":

        yield

        return



    device_type = torch.device(device_type).type

    device_mod = getattr(torch, device_type, None)

    if device_mod is None:

        raise RuntimeError(

            f"torch has no module of `{device_type}`, you should register "

            + "a module by `torch._register_device_module`."

        )

    global _fork_rng_warned_already



                         

                                                                        

                                                   



    if not enabled:

        yield

        return



    if devices is None:

        num_devices = device_mod.device_count()

        if num_devices > 1 and not _fork_rng_warned_already:

            message = (

                f"{device_type.upper()} reports that you have {num_devices} available devices, and "

                f"you have used {_caller} without explicitly specifying which devices are being used. "

                f"For safety, we initialize *every* {device_type.upper()} device by default, which can "

                f"be quite slow if you have a lot of {device_type.upper()}s. If you know that you are only"

                f" making use of a few {device_type.upper()} devices, set the environment variable "

                f"{device_type.upper()}_VISIBLE_DEVICES or the '{_devices_kw}' keyword argument of {_caller} "

                "with the set of devices you are actually using. For example, if you are using CPU only, "

                "set device.upper()_VISIBLE_DEVICES= or devices=[]; if you are using device 0 only, "

                f"set {device_type.upper()}_VISIBLE_DEVICES=0 or devices=[0].  To initialize all devices "

                f"and suppress this warning, set the '{_devices_kw}' keyword argument to "

                f"`range(torch.{device_type}.device_count())`."

            )

            warnings.warn(message)

            _fork_rng_warned_already = True

        devices = list(range(num_devices))

    else:

                                                                               

                                                                               

        devices = list(devices)



    cpu_rng_state = torch.get_rng_state()

    device_rng_states = [device_mod.get_rng_state(device) for device in devices]



    try:

        yield

    finally:

        torch.set_rng_state(cpu_rng_state)

        for device, device_rng_state in zip(devices, device_rng_states):

            device_mod.set_rng_state(device_rng_state, device)

