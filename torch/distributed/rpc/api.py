                                

                          



import collections

import contextlib

import functools

import inspect

import logging

import threading

from typing import Any, Generic, TYPE_CHECKING, TypeVar



import torch

from torch._C._distributed_rpc import (

    _cleanup_python_rpc_handler,

    _delete_all_user_and_unforked_owner_rrefs,

    _destroy_rref_context,

    _get_current_rpc_agent,

    _invoke_remote_builtin,

    _invoke_remote_python_udf,

    _invoke_remote_torchscript,

    _invoke_rpc_builtin,

    _invoke_rpc_python_udf,

    _invoke_rpc_torchscript,

    _is_current_rpc_agent_set,

    _reset_current_rpc_agent,

    _set_and_start_rpc_agent,

    get_rpc_timeout,

    PyRRef,

    RemoteProfilerManager,

    WorkerInfo,

)

from torch.futures import Future



from ._utils import _group_membership_management, _update_group_membership

from .constants import DEFAULT_SHUTDOWN_TIMEOUT, UNSET_RPC_TIMEOUT

from .internal import (

    _build_rpc_profiling_key,

    _internal_rpc_pickler,

    PythonUDF,

    RPCExecMode,

)





__all__ = [

    "shutdown",

    "get_worker_info",

    "remote",

    "rpc_sync",

    "rpc_async",

    "RRef",

    "AllGatherStates",

    "method_factory",

    "new_method",

]





logger = logging.getLogger(__name__)



                                                                             

                                                                          

                                                                               

                                                                             

                                                                             

                                                                           

               

 

                                                                   

_ignore_rref_leak = True

_default_pickler = _internal_rpc_pickler





@contextlib.contextmanager

def _use_rpc_pickler(rpc_pickler):

    

    global _default_pickler

    _default_pickler = rpc_pickler

    try:

        yield

    finally:

        _default_pickler = _internal_rpc_pickler





def _require_initialized(func):

    @functools.wraps(func)

    def wrapper(*args, **kwargs):

        if not _is_current_rpc_agent_set():

            raise RuntimeError(

                "RPC has not been initialized. Call "

                "torch.distributed.rpc.init_rpc first."

            )

        return func(*args, **kwargs)



    return wrapper





class AllGatherStates:

    def __init__(self):

                                                                

                                                                             

                                                                            

                                                                          

                                                                               

                                     

                                                                              

                                                                                

                                                                  

        self.gathered_objects = {}

                                                                        

                  

        self.proceed_signal = threading.Event()





                                     

                                                               

_ALL_WORKER_NAMES: set[Any] = set()

_all_gather_dict_lock = threading.RLock()

_all_gather_sequence_id: dict[str, int] = {}

_all_gather_sequence_id_to_states: collections.defaultdict = collections.defaultdict(

    AllGatherStates

)





def _init_rpc_states(agent):

    worker_infos = agent.get_worker_infos()

    global _ALL_WORKER_NAMES

    _ALL_WORKER_NAMES = {worker_info.name for worker_info in worker_infos}



                                                                      

    if not _is_current_rpc_agent_set():

        _set_and_start_rpc_agent(agent)





def _gather_to_leader(sequence_id, worker_name, obj, worker_names=None):

    with _all_gather_dict_lock:

        if not worker_names:

            worker_names = _ALL_WORKER_NAMES

            assert worker_name in worker_names, (

                f"{worker_name} is not expected by leader."

            )

        states = _all_gather_sequence_id_to_states[sequence_id]

        assert worker_name not in states.gathered_objects, (

            f"{worker_name} reported intent sequence id {sequence_id} twice. "

        )

        states.gathered_objects[worker_name] = obj

        if worker_names == set(states.gathered_objects.keys()):

            states.proceed_signal.set()





def _broadcast_to_followers(sequence_id, objects_map):

    with _all_gather_dict_lock:

        states = _all_gather_sequence_id_to_states[sequence_id]



    assert not states.proceed_signal.is_set(), (

        f"Termination signal sequence id {sequence_id} got set twice."

    )

    states.gathered_objects = objects_map

    states.proceed_signal.set()





_thread_local_var = threading.local()





@contextlib.contextmanager

def _wait_all():

    

    _thread_local_var.future_list = []

    try:

        yield

    finally:

        try:

            torch.futures.wait_all(_thread_local_var.future_list)

        finally:

            del _thread_local_var.future_list





@_require_initialized

def _all_gather(obj, worker_names=None, timeout: float = UNSET_RPC_TIMEOUT):

    

    if not worker_names:

        assert _ALL_WORKER_NAMES is not None, (

            "`_ALL_WORKER_NAMES` is not initialized for `def _all_gather`."

        )

        worker_names = _ALL_WORKER_NAMES

    leader_name = min(worker_names)



    self_name = _get_current_rpc_agent().get_worker_info().name



    with _all_gather_dict_lock:

        concat_names = "".join(sorted(worker_names))

        sequence_num = _all_gather_sequence_id.get(concat_names, 0)

        _all_gather_sequence_id[concat_names] = sequence_num + 1

        sequence_id = concat_names + str(sequence_num)



    is_leader = leader_name == self_name



    if timeout == UNSET_RPC_TIMEOUT:

                                                     

        rpc_timeout = get_rpc_timeout()

                               

        signal_timeout = None

    elif timeout == DEFAULT_SHUTDOWN_TIMEOUT:

                            

        rpc_timeout = timeout

                               

        signal_timeout = None

    else:

                                                     

        signal_timeout = rpc_timeout = timeout



                                                       

    if is_leader:

        _gather_to_leader(sequence_id, self_name, obj, worker_names)

    else:

        rpc_sync(

            leader_name,

            _gather_to_leader,

            args=(sequence_id, self_name, obj, worker_names),

            timeout=rpc_timeout,

        )



    with _all_gather_dict_lock:

        states = _all_gather_sequence_id_to_states[sequence_id]



                                                                               

    states.proceed_signal.wait(timeout=signal_timeout)



                                                                 

                                                                       

                              

    if is_leader:

        worker_name_to_response_future_dict = {}

        for follower_name in worker_names - {leader_name}:

            fut = rpc_async(

                follower_name,

                _broadcast_to_followers,

                args=(sequence_id, states.gathered_objects),

                timeout=rpc_timeout,

            )

            worker_name_to_response_future_dict[follower_name] = fut



        errors = []

        for follower_name, fut in worker_name_to_response_future_dict.items():

            try:

                fut.wait()

            except RuntimeError as ex:

                errors.append((follower_name, ex))



        if errors:

            raise RuntimeError(

                f"Followers {[e[0] for e in errors]} timed out in _all_gather "

                f"after {rpc_timeout:.2f} seconds. The first exception is {errors[0][1]}"

            )



                                                   

    with _all_gather_dict_lock:

        states = _all_gather_sequence_id_to_states.pop(sequence_id)

    return states.gathered_objects





@_require_initialized

def _barrier(worker_names):

    

    try:

        _all_gather(None, set(worker_names))

    except RuntimeError as ex:

        logger.error("Failed to complete barrier, got error %s", ex)





@_require_initialized

def _wait_all_workers(timeout=DEFAULT_SHUTDOWN_TIMEOUT):

    

    try:

        _all_gather(None, timeout=timeout)

    except RuntimeError as ex:

        logger.error(

            "Failed to respond to 'Shutdown Proceed' in time, got error %s", ex

        )

        raise ex





@_require_initialized

def shutdown(graceful=True, timeout=DEFAULT_SHUTDOWN_TIMEOUT):

    

    if graceful:

        try:

            agent = _get_current_rpc_agent()

            from torch._C._distributed_rpc import TensorPipeAgent



            if not isinstance(agent, TensorPipeAgent) or agent.is_static_group:

                _wait_all_workers(timeout)

                _delete_all_user_and_unforked_owner_rrefs()

                agent.join(shutdown=True, timeout=timeout)

            else:

                                                                                        

                my_worker_info = agent.get_worker_info()

                my_name = my_worker_info.name

                with _group_membership_management(agent.store, my_name, False):

                    all_worker_infos = agent.get_worker_infos()

                    for worker in all_worker_infos:

                        if worker.name != my_name:

                            rpc_sync(

                                worker.name,

                                _update_group_membership,

                                args=(my_worker_info, [], {}, False),

                            )

                    agent.join(shutdown=True, timeout=timeout)

        finally:

                                                                         

            _finalize_shutdown()

    else:

        _finalize_shutdown()





def _finalize_shutdown():

    try:

                                                                        

        _destroy_rref_context(_ignore_rref_leak)

    finally:

        _get_current_rpc_agent().shutdown()

                                                                    

                                                                        

                                                                     

                             

                                                                        

                                                               

         

                                                              

                                                             

                                                                             

                   

        _cleanup_python_rpc_handler()

        _reset_current_rpc_agent()





@_require_initialized

def get_worker_info(worker_name=None):

    

    if worker_name is not None:

        return _get_current_rpc_agent().get_worker_info(worker_name)

    else:

        return _get_current_rpc_agent().get_worker_info()





def _to_worker_info(to):

    if isinstance(to, WorkerInfo):

        return to

    elif isinstance(to, (str, int)):

        return get_worker_info(to)

    else:

        raise ValueError(f"Cannot get WorkerInfo from name {to}")





def _rref_typeof_on_owner(rref, blocking: bool = True):

    rref_type = type(rref.local_value())

    if blocking:

        return rref_type

    else:

                                                                                  

                                                                                

                   

        future = Future[type]()

        future.set_result(rref_type)

        return future





def _rref_typeof_on_user(

    rref, timeout: float = UNSET_RPC_TIMEOUT, blocking: bool = True

):

    fut = rpc_async(rref.owner(), _rref_typeof_on_owner, args=(rref,), timeout=timeout)

    if blocking:

        return fut.wait()

    else:

        return fut





T = TypeVar("T")

GenericWithOneTypeVar = Generic[T]





if TYPE_CHECKING:



    class RRef(PyRRef[T], Generic[T]):

        pass



else:

    try:

                                                              

        class RRef(PyRRef, Generic[T]):

            pass



    except TypeError:

                                                                         

                                                                             

                                                            

        class RRefMeta(PyRRef.__class__, GenericWithOneTypeVar.__class__):                                                

            pass



                                                              

                                                                                  

        class RRef(PyRRef, GenericWithOneTypeVar, metaclass=RRefMeta):                                            

            pass





                                             

 

                                                            

                                                         

                                            

                                                                              

 

def method_factory(method_name, docstring):

    def method(self, *args, **kwargs):

        return getattr(super(RRef, self), method_name)(*args, **kwargs)



    if method.__doc__:

        method.__doc__ = docstring

    return method





for method_name, method in inspect.getmembers(PyRRef):

                                             

    if method_name.startswith("_") and method_name != "__str__":

        continue



                                       

                

    """
    to_here(self: torch.distributed.rpc.PyRRef, timeout: float=-1.0) -> object

        Blocking call that copies the value of the RRef from the owner
        to the local node and returns it. If the current node is the
        owner, returns a reference to the local value.
    """

    docstring = getattr(method, "__doc__", None)

    assert docstring is not None, "RRef user-facing methods should all have docstrings."



                                                  

    docstring = docstring.replace(

        "torch.distributed.rpc.PyRRef", "torch.distributed.rpc.RRef"

    )



                                                             

    new_method = method_factory(method_name, docstring)

    setattr(RRef, method_name, new_method)





@_require_initialized

def remote(to, func, args=None, kwargs=None, timeout=UNSET_RPC_TIMEOUT):

    

    torch._C._log_api_usage_once("torch.distributed.rpc_remote")

    qualified_name = torch.jit._builtins._find_builtin(func)

    dst_worker_info = _to_worker_info(to)

    should_profile = _get_should_profile()



    ctx_manager = _enable_rpc_profiler(

        should_profile, qualified_name, func, RPCExecMode.REMOTE, dst_worker_info

    )



    with ctx_manager as rf:

        args = args if args else ()

        kwargs = kwargs if kwargs else {}



        is_async_exec = hasattr(func, "_wrapped_async_rpc_function")



        if is_async_exec:

            wrapped = func._wrapped_async_rpc_function

            if isinstance(wrapped, torch.jit.ScriptFunction):

                func = wrapped



        if qualified_name is not None:

            rref = _invoke_remote_builtin(

                dst_worker_info, qualified_name, timeout, *args, **kwargs

            )

        elif isinstance(func, torch.jit.ScriptFunction):

            rref = _invoke_remote_torchscript(

                dst_worker_info.name,

                torch._jit_internal._qualified_name(func),

                timeout,

                is_async_exec,

                *args,

                **kwargs,

            )

        else:

            (pickled_python_udf, tensors) = _default_pickler.serialize(

                PythonUDF(func, args, kwargs)

            )

            rref = _invoke_remote_python_udf(

                dst_worker_info, pickled_python_udf, tensors, timeout, is_async_exec

            )

                                      

        if should_profile:

            assert torch.autograd._profiler_enabled()

            assert rf is not None

            fut = rf._call_end_callbacks_on_future(rref._get_future())

            rref._set_profiling_future(fut)



    return rref





def _invoke_rpc(

    to, func, rpc_type, args=None, kwargs=None, rpc_timeout: float = UNSET_RPC_TIMEOUT

):

    if not callable(func):

        raise TypeError("function should be callable.")



    qualified_name = torch.jit._builtins._find_builtin(func)

    dst_worker_info = _to_worker_info(to)



    should_profile = _get_should_profile()



    ctx_manager = _enable_rpc_profiler(

        should_profile, qualified_name, func, rpc_type, dst_worker_info

    )



    with ctx_manager as rf:

        args = args if args else ()

        kwargs = kwargs if kwargs else {}



        is_async_exec = hasattr(func, "_wrapped_async_rpc_function")



        if is_async_exec:

            wrapped = func._wrapped_async_rpc_function

            if isinstance(wrapped, torch.jit.ScriptFunction):

                func = wrapped



        if qualified_name is not None:

            fut = _invoke_rpc_builtin(

                dst_worker_info, qualified_name, rpc_timeout, *args, **kwargs

            )

        elif isinstance(func, torch.jit.ScriptFunction):

            fut = _invoke_rpc_torchscript(

                dst_worker_info.name,

                torch._jit_internal._qualified_name(func),

                args,

                kwargs,

                rpc_timeout,

                is_async_exec,

            )

        else:

            (pickled_python_udf, tensors) = _default_pickler.serialize(

                PythonUDF(func, args, kwargs)

            )

            fut = _invoke_rpc_python_udf(

                dst_worker_info, pickled_python_udf, tensors, rpc_timeout, is_async_exec

            )

        if should_profile:

            assert torch.autograd._profiler_enabled()

            assert rf is not None

                                                                            

                                                                              

                                                                                

                                                                            

                                                                        

            fut = rf._call_end_callbacks_on_future(fut)

    return fut





@_require_initialized

def rpc_sync(to, func, args=None, kwargs=None, timeout: float = UNSET_RPC_TIMEOUT):

    

    torch._C._log_api_usage_once("torch.distributed.rpc_sync")

    fut = _invoke_rpc(to, func, RPCExecMode.SYNC, args, kwargs, timeout)

    return fut.wait()





@_require_initialized

def rpc_async(to, func, args=None, kwargs=None, timeout=UNSET_RPC_TIMEOUT):

    

    torch._C._log_api_usage_once("torch.distributed.rpc_async")

    fut = _invoke_rpc(to, func, RPCExecMode.ASYNC, args, kwargs, timeout)

    if hasattr(_thread_local_var, "future_list"):

        _thread_local_var.future_list.append(fut)

    return fut





def _get_should_profile():

                                                                            

                      

    ActiveProfilerType = torch._C._profiler.ActiveProfilerType

    return (

        torch.autograd._profiler_enabled()

        and torch._C._autograd._profiler_type() == ActiveProfilerType.LEGACY                              

    )





def _enable_rpc_profiler(

    should_profile, qualified_name, func, rpc_type, dst_worker_info

):

    ctx_manager = contextlib.nullcontext()



    if should_profile:

                                                                        

                                   

        if qualified_name is None:

            func_name = (

                torch._jit_internal._qualified_name(func)

                if isinstance(func, torch.jit.ScriptFunction)

                else func.__qualname__

            )

        else:

            func_name = qualified_name

                                  

        rpc_profiling_key = _build_rpc_profiling_key(

            rpc_type,

            func_name,

            get_worker_info().name,

            dst_worker_info.name,

        )

        RemoteProfilerManager.set_current_profiling_key(rpc_profiling_key)

                                                                                 

        ctx_manager = torch.autograd.profiler.record_function(rpc_profiling_key)                            



    return ctx_manager

