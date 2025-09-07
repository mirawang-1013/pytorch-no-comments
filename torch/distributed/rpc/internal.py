                          

import collections

import copyreg

import io

import pickle

import sys

import threading

import traceback

from enum import Enum



import torch

import torch.distributed as dist

from torch._C._distributed_rpc import _get_current_rpc_agent





__all__ = ["RPCExecMode", "serialize", "deserialize", "PythonUDF", "RemoteException"]



                                                                         

         

_thread_local_tensor_tables = threading.local()

_pickler = pickle.Pickler

_unpickler = pickle.Unpickler





class RPCExecMode(Enum):

    SYNC = "sync"

    ASYNC = "async"

    ASYNC_JIT = "async_jit"

    REMOTE = "remote"





class _InternalRPCPickler:

    



    def __init__(self):

                                                                                    

        self._dispatch_table = copyreg.dispatch_table.copy()                              

        self._dispatch_table[torch.Tensor] = self._tensor_reducer

                                                   

        self._class_reducer_dict = {}



    def _register_reducer(self, obj_class, reducer):

                                                             

        if obj_class not in self._class_reducer_dict:

            self._class_reducer_dict[obj_class] = reducer



    @classmethod

    def _tensor_receiver(cls, tensor_index):

        global _thread_local_tensor_tables

        return _thread_local_tensor_tables.recv_tables[tensor_index]



    def _tensor_reducer(self, tensor):

        global _thread_local_tensor_tables

        _thread_local_tensor_tables.send_tables.append(tensor)

        tensor_index = len(_thread_local_tensor_tables.send_tables) - 1

        return (_InternalRPCPickler._tensor_receiver, (tensor_index,))



    @classmethod

    def _py_rref_receiver(cls, rref_fork_data):

        return dist.rpc.PyRRef._deserialize(rref_fork_data)



    def _py_rref_reducer(self, py_rref):

        rref_fork_data = py_rref._serialize()

        return (_InternalRPCPickler._py_rref_receiver, (rref_fork_data,))



    def _rref_reducer(self, rref):

        return self._py_rref_reducer(rref)



    @classmethod

    def _script_module_receiver(cls, script_module_serialized):

        

        f = io.BytesIO(script_module_serialized)

        m = torch.jit.load(f)

        return m



    def _script_module_reducer(self, script_module):

        

        f = io.BytesIO()

        torch.jit.save(script_module, f)

        return (_InternalRPCPickler._script_module_receiver, (f.getvalue(),))



    def serialize(self, obj):

        

        f = io.BytesIO()

        p = _pickler(f)

        p.dispatch_table = self._dispatch_table



                                                                                                   

                                                                                              

                                                                                                

                                                                                                

                                                                                                       

                                               

         

                                                                              

                                                                                       

                                                                                    

        p.dispatch_table[dist.rpc.PyRRef] = self._py_rref_reducer                       

                                                                                   

                                                                                    

        p.dispatch_table[dist.rpc.RRef] = self._rref_reducer                       



                                                                 

        if isinstance(obj, torch.jit.ScriptModule):

                                                                                        

            p.dispatch_table[obj.__class__] = self._script_module_reducer                       



                                      

        for class_name in self._class_reducer_dict.keys():

            p.dispatch_table[class_name] = self._class_reducer_dict[class_name]                       



                                                                              

        global _thread_local_tensor_tables

        if hasattr(_thread_local_tensor_tables, "send_tables"):

            old_send_tables = _thread_local_tensor_tables.send_tables

        else:

            old_send_tables = None

        _thread_local_tensor_tables.send_tables = []



        p.dump(obj)



                                                                   

                                                        

        tensors = _thread_local_tensor_tables.send_tables

        if old_send_tables is not None:

            _thread_local_tensor_tables.send_tables = old_send_tables

        else:

            del _thread_local_tensor_tables.send_tables



        return (f.getvalue(), tensors)



    def deserialize(self, binary_data, tensor_table):

        

                                                                              

        global _thread_local_tensor_tables

        if hasattr(_thread_local_tensor_tables, "recv_tables"):

            old_recv_tables = _thread_local_tensor_tables.recv_tables

        else:

            old_recv_tables = None

        _thread_local_tensor_tables.recv_tables = tensor_table



        try:

            unpickler = _unpickler(io.BytesIO(binary_data))

            ret = unpickler.load()

        except AttributeError as e:

                                                                      

                         

            except_str = (

                str(e)

                + """ Default RPC pickler does not serialize
            function code. Ensure that UDFs are defined on both caller and
            callee modules."""

            )

            ret = AttributeError(except_str)

                                                   

            ret.__cause__ = e



                                                                   

                                                        

        if old_recv_tables is not None:

            _thread_local_tensor_tables.recv_tables = old_recv_tables

        else:

            del _thread_local_tensor_tables.recv_tables



        return ret





                                                                                

_internal_rpc_pickler = _InternalRPCPickler()





def serialize(obj):

    return _internal_rpc_pickler.serialize(obj)





def deserialize(binary_data, tensor_table):

    return _internal_rpc_pickler.deserialize(binary_data, tensor_table)





def _run_function(python_udf):

    

    try:

        if isinstance(python_udf, AttributeError):

            raise python_udf

        result = python_udf.func(*python_udf.args, **python_udf.kwargs)

    except Exception as e:

                                                        

        except_str = (

            f"On {_get_current_rpc_agent().get_worker_info()}:\n"

            f"{repr(e)}\n{traceback.format_exc()}"

        )

        print(except_str, file=sys.stderr)

        result = RemoteException(except_str, type(e))

    return result





def _handle_exception(result):

    if isinstance(result, RemoteException):

        exception_msg = result.msg.encode("utf-8").decode("unicode_escape")

                                                                           

                                                       

        exc = None

        try:

            exc = result.exception_type(exception_msg)

        except BaseException as e:              

            raise RuntimeError(              

                f"Failed to create original exception type. Error msg was {str(e)}"

                f" Original exception on remote side was {exception_msg}"

            ) from e



        if exc is not None:

            raise exc





def _build_rpc_profiling_key(

    exec_type, func_name, current_worker_name, dst_worker_name

):

    

    profile_key = (

        f"rpc_{exec_type.value}#{func_name}({current_worker_name} -> {dst_worker_name})"

    )

    return profile_key





def _start_record_function(exec_type, func_name, current_worker_name, dest_worker_name):

    

    assert torch.autograd._profiler_enabled(), "Autograd profiler should be enabled."

    profile_key = f"rpc_{exec_type.value}#{str(func_name)}({current_worker_name} -> {dest_worker_name})"

    rf = torch.autograd._RecordFunction()                              

    torch.autograd._run_before_callbacks(rf, profile_key)                              

    return rf





PythonUDF = collections.namedtuple("PythonUDF", ["func", "args", "kwargs"])

RemoteException = collections.namedtuple("RemoteException", ["msg", "exception_type"])

