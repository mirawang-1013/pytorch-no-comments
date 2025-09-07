                          

import inspect

import sys

import typing

from collections import defaultdict

from collections.abc import Iterable

from pathlib import Path

from types import CodeType

from typing import Optional



import torch





_IS_MONKEYTYPE_INSTALLED = True

try:

    import monkeytype                        

    from monkeytype import trace as monkeytype_trace

    from monkeytype.config import _startswith, LIB_PATHS                        

    from monkeytype.db.base import (                        

        CallTraceStore,

        CallTraceStoreLogger,

        CallTraceThunk,

    )

    from monkeytype.tracing import CallTrace, CodeFilter                        

except ImportError:

    _IS_MONKEYTYPE_INSTALLED = False





                                                        

def is_torch_native_class(cls):

    if not hasattr(cls, "__module__"):

        return False



    parent_modules = cls.__module__.split(".")

    if not parent_modules:

        return False



    root_module = sys.modules.get(parent_modules[0])

    return root_module is torch





def get_type(type):

    

    if isinstance(type, str):

        return type

    elif inspect.getmodule(type) == typing:

                                                    

                                                       

                                                         

                                                     

        type_to_string = str(type)

        return type_to_string.replace(type.__module__ + ".", "")

    elif is_torch_native_class(type):

                                                                                                   

                                                                                    

        return type.__module__ + "." + type.__name__

    else:

                                                        

        return type.__name__





def get_optional_of_element_type(types):

    

    elem_type = types[1] if type(None) == types[0] else types[0]

    elem_type = get_type(elem_type)



                                                                           

                                                                                           

    return "Optional[" + elem_type + "]"





def get_qualified_name(func):

    return func.__qualname__





if _IS_MONKEYTYPE_INSTALLED:



    class JitTypeTraceStoreLogger(CallTraceStoreLogger):

        



        def __init__(self, store: CallTraceStore):

            super().__init__(store)



        def log(self, trace: CallTrace) -> None:

            self.traces.append(trace)



    class JitTypeTraceStore(CallTraceStore):

        def __init__(self) -> None:

            super().__init__()

                                                          

                                                            

                                            

            self.trace_records: dict[str, list] = defaultdict(list)



        def add(self, traces: Iterable[CallTrace]):

            for t in traces:

                qualified_name = get_qualified_name(t.func)

                self.trace_records[qualified_name].append(t)



        def filter(

            self,

            qualified_name: str,

            qualname_prefix: Optional[str] = None,

            limit: int = 2000,

        ) -> list[CallTraceThunk]:

            return self.trace_records[qualified_name]



        def analyze(self, qualified_name: str) -> dict:

                                                    

                                                      

                            

            records = self.trace_records[qualified_name]

            all_args = defaultdict(set)

            for record in records:

                for arg, arg_type in record.arg_types.items():

                    all_args[arg].add(arg_type)

            return all_args



        def consolidate_types(self, qualified_name: str) -> dict:

            all_args = self.analyze(qualified_name)

                                                      

                                                                      

                            

            for arg, types in all_args.items():

                types = list(types)

                type_length = len(types)

                if type_length == 2 and type(None) in types:

                                                                                         

                    all_args[arg] = get_optional_of_element_type(types)

                elif type_length > 1:

                    all_args[arg] = "Any"

                elif type_length == 1:

                    all_args[arg] = get_type(types[0])

            return all_args



        def get_args_types(self, qualified_name: str) -> dict:

            return self.consolidate_types(qualified_name)



    class JitTypeTraceConfig(monkeytype.config.Config):

        def __init__(self, s: JitTypeTraceStore):

            super().__init__()

            self.s = s



        def trace_logger(self) -> JitTypeTraceStoreLogger:

            

            return JitTypeTraceStoreLogger(self.trace_store())



        def trace_store(self) -> CallTraceStore:

            return self.s



        def code_filter(self) -> Optional[CodeFilter]:

            return jit_code_filter



else:

                                                                          

                            

    class JitTypeTraceStoreLogger:                           

        def __init__(self) -> None:

            pass



    class JitTypeTraceStore:                           

        def __init__(self) -> None:

            self.trace_records = None



    class JitTypeTraceConfig:                           

        def __init__(self) -> None:

            pass



    monkeytype_trace = None                                          





def jit_code_filter(code: CodeType) -> bool:

    

                                                                                   

    if code.co_name != "forward" and (

        not code.co_filename or code.co_filename[0] == "<"

    ):

        return False



    filename = Path(code.co_filename).resolve()

    return not any(_startswith(filename, lib_path) for lib_path in LIB_PATHS)

