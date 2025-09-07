                          

from collections.abc import Iterable

from typing import Union



import torch

from torch import Tensor



from . import _lazy_call, _lazy_init, current_device, device_count, is_initialized





__all__ = [

    "get_rng_state",

    "get_rng_state_all",

    "set_rng_state",

    "set_rng_state_all",

    "manual_seed",

    "manual_seed_all",

    "seed",

    "seed_all",

    "initial_seed",

]





def get_rng_state(device: Union[int, str, torch.device] = "cuda") -> Tensor:

    

    _lazy_init()

    if isinstance(device, str):

        device = torch.device(device)

    elif isinstance(device, int):

        device = torch.device("cuda", device)

    idx = device.index

    if idx is None:

        idx = current_device()

    default_generator = torch.cuda.default_generators[idx]

    return default_generator.get_state()





def get_rng_state_all() -> list[Tensor]:

    

    results = [get_rng_state(i) for i in range(device_count())]

    return results





def set_rng_state(

    new_state: Tensor, device: Union[int, str, torch.device] = "cuda"

) -> None:

    

    if not is_initialized():

        with torch._C._DisableFuncTorch():

                                                                    

                                                  

            new_state = new_state.clone(memory_format=torch.contiguous_format)

    if isinstance(device, str):

        device = torch.device(device)

    elif isinstance(device, int):

        device = torch.device("cuda", device)



    def cb():

        idx = device.index

        if idx is None:

            idx = current_device()

        default_generator = torch.cuda.default_generators[idx]

        default_generator.set_state(new_state)



    _lazy_call(cb)





def set_rng_state_all(new_states: Iterable[Tensor]) -> None:

    

    for i, state in enumerate(new_states):

        set_rng_state(state, i)





def manual_seed(seed: int) -> None:

    

    seed = int(seed)



    def cb():

        idx = current_device()

        default_generator = torch.cuda.default_generators[idx]

        default_generator.manual_seed(seed)



    _lazy_call(cb, seed=True)





def manual_seed_all(seed: int) -> None:

    

    seed = int(seed)



    def cb():

        for i in range(device_count()):

            default_generator = torch.cuda.default_generators[i]

            default_generator.manual_seed(seed)



    _lazy_call(cb, seed_all=True)





def seed() -> None:

    



    def cb():

        idx = current_device()

        default_generator = torch.cuda.default_generators[idx]

        default_generator.seed()



    _lazy_call(cb)





def seed_all() -> None:

    



    def cb():

        random_seed = 0

        seeded = False

        for i in range(device_count()):

            default_generator = torch.cuda.default_generators[i]

            if not seeded:

                default_generator.seed()

                random_seed = default_generator.initial_seed()

                seeded = True

            else:

                default_generator.manual_seed(random_seed)



    _lazy_call(cb)





def initial_seed() -> int:

    

    _lazy_init()

    idx = current_device()

    default_generator = torch.cuda.default_generators[idx]

    return default_generator.initial_seed()

