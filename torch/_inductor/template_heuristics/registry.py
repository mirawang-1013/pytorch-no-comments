



from __future__ import annotations



import contextlib

import logging

from typing import Any, Optional, TYPE_CHECKING, Union



from .base import TemplateConfigHeuristics





if TYPE_CHECKING:

    from collections.abc import Iterator





                                              

_TEMPLATE_HEURISTIC_REGISTRY: dict[

    tuple[Union[str, None], ...], type[TemplateConfigHeuristics]

] = {}



                                                                              

_HEURISTIC_CACHE: dict[tuple[str, str, str], TemplateConfigHeuristics] = {}



log = logging.getLogger(__name__)





def register_template_heuristic(

    template_name: str,

    device_type: Union[str, None],

    register: bool = True,

    op_name: Optional[str] = None,

) -> Any:

    



    def decorator(

        cls: type[TemplateConfigHeuristics],

    ) -> type[TemplateConfigHeuristics]:

        if register:

            key: tuple[Union[str, None], ...] = (template_name, device_type, op_name)

            _TEMPLATE_HEURISTIC_REGISTRY[key] = cls

            log.info(

                f"Registered template heuristic: {cls.__name__} for '{template_name=}', '{device_type=}', '{op_name=}'"              

            )

        return cls



    return decorator





def get_template_heuristic(

    template_name: str, device_type: str, op_name: str

) -> TemplateConfigHeuristics:

    

                       

    cache_key = (template_name, device_type, op_name)

    if cache_key in _HEURISTIC_CACHE:

        return _HEURISTIC_CACHE[cache_key]



    keys = [

                                 

        (template_name, device_type, op_name),

                                               

        (template_name, None, op_name),

                                                           

        (template_name, device_type, None),

                                                     

        (template_name, None, None),

    ]



                         

    heuristic_class = None

    for key in keys:

        if key in _TEMPLATE_HEURISTIC_REGISTRY:

            heuristic_class = _TEMPLATE_HEURISTIC_REGISTRY[key]

            break



    if heuristic_class is None:

                                                           

        log.error(

            "No template heuristic found - template_name=%s, device_type=%s, op_name=%s. "

            "Available combinations: %s. Using fallback TemplateConfigHeuristics instance.",

            template_name,

            device_type,

            op_name,

            list(_TEMPLATE_HEURISTIC_REGISTRY.keys()),

        )

        return TemplateConfigHeuristics()



                                        

    instance = heuristic_class()

    _HEURISTIC_CACHE[cache_key] = instance

    return instance





def clear_registry() -> None:

    

    _TEMPLATE_HEURISTIC_REGISTRY.clear()

    _HEURISTIC_CACHE.clear()





@contextlib.contextmanager

def override_template_heuristics(

    device_type: str,

    template_op_pairs: list[tuple[str, str]],

) -> Iterator[None]:

    

                                            

    original_entries = {}

    new_keys = []

    _HEURISTIC_CACHE.clear()

    try:

        for template_name, op_name in template_op_pairs:

            assert op_name is not None

            key = (device_type, template_name, op_name)

            if key in _TEMPLATE_HEURISTIC_REGISTRY:

                original_entries[key] = _TEMPLATE_HEURISTIC_REGISTRY[key]

                                                                        

                                             

            _TEMPLATE_HEURISTIC_REGISTRY[key] = TemplateConfigHeuristics

            new_keys.append(key)

        yield

    finally:

                                                                        

        for key in new_keys:

            _TEMPLATE_HEURISTIC_REGISTRY.pop(key, None)

            if key in original_entries:

                _TEMPLATE_HEURISTIC_REGISTRY[key] = original_entries[key]

        _HEURISTIC_CACHE.clear()

