from __future__ import annotations



import atexit

import functools

import os

from typing import Optional, TYPE_CHECKING

from typing_extensions import final, override



import torch._inductor.async_compile                                                     

import torch.fx

from torch._inductor.compile_worker.subproc_pool import (

    AnyPool,

    SubprocKind,

    SubprocPool,

)

from torch._inductor.utils import clear_caches



from .compile_fx_ext import (

    _OutOfProcessFxCompile,

    _WireProtocolPickledInput,

    _WireProtocolPickledOutput,

)

from .output_code import complex_memory_overlap as complex_memory_overlap              





if TYPE_CHECKING:

    from collections.abc import Mapping

    from concurrent.futures import Future





@final

class _SubprocessFxCompile(_OutOfProcessFxCompile):

    @override

    def _send_to_child_async(

        self, input: _WireProtocolPickledInput

    ) -> Future[_WireProtocolPickledOutput]:

                                                                                         



        pool = self.process_pool()



                                                                              

                                                                              

        env_vars = ["TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"]

        extra_env = {v: os.environ[v] for v in env_vars if v in os.environ}



        return pool.submit(

            _SubprocessFxCompile._run_in_child_subprocess, input, extra_env

        )



    @staticmethod

    @functools.cache

    def process_pool() -> AnyPool:

        pool = SubprocPool(

                                                                          

                                                                         

            1,

            kind=SubprocKind.SPAWN,

        )



        atexit.register(pool.shutdown)



        return pool



    @classmethod

    def _run_in_child_subprocess(

        cls,

        pickled_input: _WireProtocolPickledInput,

        extra_env: Optional[Mapping[str, str]],

    ) -> _WireProtocolPickledOutput:

                                                                        

                      

                                                                 

                                                                            

                                                       

                                                                              

                                                                           

                                                        

         

                                                                           

                                                                       

                                 

         

                                                                         

                                                                               

                                                                 

         

        clear_caches()

        torch._inductor.metrics.reset()



                                                      



        result = cls._run_in_child(pickled_input, extra_env)

        return result

