                          

import logging

from collections import defaultdict

from threading import Lock

from typing import Optional



import torch

import torch.distributed.autograd as dist_autograd

import torch.distributed.rpc as rpc

import torch.jit as jit

import torch.nn as nn

from torch import Tensor

from torch.distributed.rpc import RRef



from .utils import functional_optim_map





__all__ = ["DistributedOptimizer"]



logger = logging.getLogger(__name__)





                                                            

                                                        

                                                     

                                                         

                                                

                                                   

                                             

 

                                                        

                           

@jit.interface

class _ScriptLocalOptimizerInterface:

    def step(self, autograd_ctx_id: int) -> None:

        pass





class _ScriptLocalOptimizer(nn.Module):

                                                                    

                                                               

                                         

    compile_lock = Lock()



    def __init__(self, optim_cls, local_params_rref, *args, **kwargs):

        super().__init__()

        self._local_params = [rref.local_value() for rref in local_params_rref]

        self.optim = optim_cls(self._local_params, *args, **kwargs)



    @jit.export

    def step(self, autograd_ctx_id: int):

        all_local_grads = dist_autograd.get_gradients(autograd_ctx_id)

                                                                  

        grads: list[Optional[Tensor]] = [

            all_local_grads[p] if p in all_local_grads else None

            for p in self._local_params

        ]



        self.optim.step(grads)





                                                                   

                                                                    

class _LocalOptimizer:

                                                                 

                                                                

                                                                

                                                                

                                                                

                                                                 

                                                                

    global_lock = Lock()



    def __init__(self, optim_cls, local_params_rref, *args, **kwargs):

        self._local_params = [rref.local_value() for rref in local_params_rref]

        self.optim = optim_cls(self._local_params, *args, **kwargs)



    def step(self, autograd_ctx_id):

        all_local_grads = dist_autograd.get_gradients(autograd_ctx_id)



        with _LocalOptimizer.global_lock:

            for param, grad in all_local_grads.items():

                param.grad = grad

            self.optim.step()





def _new_local_optimizer(optim_cls, local_params_rref, *args, **kwargs):

    return rpc.RRef(_LocalOptimizer(optim_cls, local_params_rref, *args, **kwargs))





def _local_optimizer_step(local_optim_rref, autograd_ctx_id):

    local_optim = local_optim_rref.local_value()

    local_optim.step(autograd_ctx_id)





                                                                                      

def _new_script_local_optimizer(optim_cls, local_params_rref, *args, **kwargs):

    optim = _ScriptLocalOptimizer(optim_cls, local_params_rref, *args, **kwargs)



    with _ScriptLocalOptimizer.compile_lock:

        script_optim = jit.script(optim)

        return rpc.RRef(script_optim, _ScriptLocalOptimizerInterface)





@jit.script

def _script_local_optimizer_step(

    local_optim_rref: RRef[_ScriptLocalOptimizerInterface], autograd_ctx_id: int

) -> None:

    local_optim = local_optim_rref.local_value()

    local_optim.step(autograd_ctx_id)





def _wait_for_all(rpc_futs):

                                     

    exception = None

    results = []

    for fut in rpc_futs:

        try:

            results.append(fut.wait())

        except Exception as e:

            results.append(e)

            exception = e

    if exception is not None:

        raise exception

    return results





class DistributedOptimizer:

    



    def __init__(self, optimizer_class, params_rref, *args, **kwargs):

        torch._C._log_api_usage_once("torch.distributed.optim.DistributedOptimizer")

        per_worker_params_rref = defaultdict(list)

        for param in params_rref:

            per_worker_params_rref[param.owner()].append(param)



        if optimizer_class in functional_optim_map and jit._state._enabled:

            optim_ctor = functional_optim_map.get(optimizer_class)

        else:

            optim_ctor = optimizer_class

        self.is_functional_optim = optim_ctor != optimizer_class



        if self.is_functional_optim:

            optimizer_new_func = _new_script_local_optimizer

        else:

            logger.warning(

                "Creating the optimizer %s without TorchScript support, "

                "this might result in slow computation time in multithreading environment"

                "(i.e. Distributed Model Parallel training on CPU) due to the Python's "

                "Global Interpreter Lock (GIL). Please file an issue if you need this "

                "optimizer in TorchScript. ",

                optimizer_class,

            )

            optimizer_new_func = _new_local_optimizer



        remote_optim_futs = []

        for worker, param_rrefs in per_worker_params_rref.items():

            remote_optim_rref_fut = rpc.rpc_async(

                worker,

                optimizer_new_func,

                args=(optim_ctor, param_rrefs) + args,

                kwargs=kwargs,

            )

            remote_optim_futs.append(remote_optim_rref_fut)



        self.remote_optimizers = _wait_for_all(remote_optim_futs)



    def step(self, context_id):

        

        dist_autograd._is_valid_context(context_id)



        optimizer_step_func = (

            _script_local_optimizer_step

            if self.is_functional_optim

            else _local_optimizer_step

        )



        rpc_futs = [

            rpc.rpc_async(

                optimizer.owner(),

                optimizer_step_func,

                args=(optimizer, context_id),

            )

            for optimizer in self.remote_optimizers

        ]

        _wait_for_all(rpc_futs)

