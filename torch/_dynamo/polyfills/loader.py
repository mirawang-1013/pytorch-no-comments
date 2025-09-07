                                                                            

                                                            



import importlib

from typing import TYPE_CHECKING



from .. import polyfills, trace_rules





if TYPE_CHECKING:

    from types import ModuleType





                                                                         

POLYFILLED_MODULE_NAMES: tuple[str, ...] = (

    "_collections",

    "builtins",

    "functools",

    "itertools",

    "operator",

    "os",

    "pytree",

    "struct",

    "sys",

    "fx",

    "tensor",

)

POLYFILLED_MODULES: tuple["ModuleType", ...] = tuple(

    importlib.import_module(f".{submodule}", package=polyfills.__name__)

    for submodule in POLYFILLED_MODULE_NAMES

)





                                                                               

                                                                               

                                                                      

for polyfill_module in POLYFILLED_MODULES:

    for polyfill_name in polyfill_module.__all__:

        polyfill_handler = getattr(polyfill_module, polyfill_name)

        original_fn = polyfill_handler.__torch_dynamo_original__

        trace_rules._builtin_function_ids.remove(id(original_fn))

