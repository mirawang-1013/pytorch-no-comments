import functools

import importlib.util

from types import ModuleType

from typing import Optional





def _check_module_exists(name: str) -> bool:

    

    try:

        spec = importlib.util.find_spec(name)

        return spec is not None

    except ImportError:

        return False





@functools.lru_cache

def dill_available() -> bool:

    return _check_module_exists("dill")





@functools.lru_cache

def import_dill() -> Optional[ModuleType]:

    if not dill_available():

        return None



    import dill



                                                                           

                                                                                 

                                                                   

                                                                                 

    dill.extend(use_dill=False)

    return dill

