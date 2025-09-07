from datetime import timedelta



from torch._C._distributed_rpc import (

    _DEFAULT_INIT_METHOD,

    _DEFAULT_NUM_WORKER_THREADS,

    _DEFAULT_RPC_TIMEOUT_SEC,

    _UNSET_RPC_TIMEOUT,

)





                   

DEFAULT_RPC_TIMEOUT_SEC: float = _DEFAULT_RPC_TIMEOUT_SEC

DEFAULT_INIT_METHOD: str = _DEFAULT_INIT_METHOD

DEFAULT_SHUTDOWN_TIMEOUT: float = 0



                      

DEFAULT_NUM_WORKER_THREADS: int = _DEFAULT_NUM_WORKER_THREADS

                                                                           

                                                     

DEFAULT_PROCESS_GROUP_TIMEOUT: timedelta = timedelta(milliseconds=2**31 - 1)

                                                                                        

UNSET_RPC_TIMEOUT: float = _UNSET_RPC_TIMEOUT



__all__: list[str] = []

