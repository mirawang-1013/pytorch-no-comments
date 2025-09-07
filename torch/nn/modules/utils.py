                          

import collections

from itertools import repeat

from typing import Any





__all__ = ["consume_prefix_in_state_dict_if_present"]





def _ntuple(n, name="parse"):

    def parse(x):

        if isinstance(x, collections.abc.Iterable):

            return tuple(x)

        return tuple(repeat(x, n))



    parse.__name__ = name

    return parse





_single = _ntuple(1, "_single")

_pair = _ntuple(2, "_pair")

_triple = _ntuple(3, "_triple")

_quadruple = _ntuple(4, "_quadruple")





def _reverse_repeat_tuple(t, n):

    

    return tuple(x for x in reversed(t) for _ in range(n))





def _list_with_default(out_size: list[int], defaults: list[int]) -> list[int]:

    import torch



    if isinstance(out_size, (int, torch.SymInt)):

        return out_size

    if len(defaults) <= len(out_size):

        raise ValueError(f"Input dimension should be at least {len(out_size) + 1}")

    return [

        v if v is not None else d for v, d in zip(out_size, defaults[-len(out_size) :])

    ]





def consume_prefix_in_state_dict_if_present(

    state_dict: dict[str, Any],

    prefix: str,

) -> None:

    

    keys = list(state_dict.keys())

    for key in keys:

        if key.startswith(prefix):

            newkey = key[len(prefix) :]

            state_dict[newkey] = state_dict.pop(key)



                                               

    if hasattr(state_dict, "_metadata"):

        keys = list(state_dict._metadata.keys())

        for key in keys:

                                                    

                                                              

                                             

                                           

            if len(key) == 0:

                continue

                                                               

            if key == prefix.replace(".", "") or key.startswith(prefix):

                newkey = key[len(prefix) :]

                state_dict._metadata[newkey] = state_dict._metadata.pop(key)

