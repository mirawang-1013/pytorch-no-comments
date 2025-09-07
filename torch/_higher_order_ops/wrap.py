                          

import inspect

import itertools

import logging

from typing import Any, Optional



import torch

import torch.utils._pytree as pytree

from torch._logging import warning_once

from torch._ops import HigherOrderOperator

from torch.fx import GraphModule

from torch.fx.experimental.proxy_tensor import ProxyTorchDispatchMode, track_tensor_tree

from torch.types import _dtype





log = logging.getLogger(__name__)



uid = itertools.count(1)





                                                    

class Wrap(HigherOrderOperator):

    def __init__(self) -> None:

        super().__init__("wrap")



    def __call__(self, func, *args, **kwargs):

                                                                            

                                      

        import torch._dynamo              

        from torch._dynamo import disable



        @disable

        def wrapper():

            result = func(*args, **kwargs)

            return result



        return wrapper()





wrap = Wrap()





class WrapWithSetGradEnabled(HigherOrderOperator):

    def __init__(self) -> None:

        super().__init__("wrap_with_set_grad_enabled")



    def __call__(self, enable_grad, wrapped_func, *args, **kwargs):

                                                                            

                                      

        import torch._dynamo              

        from torch._dynamo import disable



        @disable

        def wrapper():

            with torch.set_grad_enabled(enable_grad):

                return wrapped_func(*args, **kwargs)



        return wrapper()





wrap_with_set_grad_enabled = WrapWithSetGradEnabled()





class WrapWithAutocast(HigherOrderOperator):

    def __init__(self):

        super().__init__("wrap_with_autocast")



    def __call__(

        self,

        device_type: str,

        dtype: Optional[_dtype],

        enabled: bool,

        cache_enabled: Optional[bool],

        wrapped_func,

        *args,

        **kwargs,

    ):

                                                                            

                                      

        import torch._dynamo              

        from torch._dynamo import disable



        @disable

        def wrapper():

            with torch.autocast(device_type, dtype, enabled, cache_enabled):

                return wrapped_func(*args, **kwargs)



        return wrapper()





wrap_with_autocast = WrapWithAutocast()





                                                                            

                                   

                                                                                

                                                                            

                                                                             

           

class DynamoBypassingWrapper(HigherOrderOperator):

    def __init__(self):

        super().__init__("dynamo_bypassing_wrapper")



    def __call__(

        self,

        wrapper_fn_or_key,

        inner_fn,

        *args,

        **kwargs,

    ):

                                                                            

                                      

        import torch._dynamo              

        from torch._dynamo import disable



        is_compiling = isinstance(wrapper_fn_or_key, str)

        if is_compiling:

            assert isinstance(inner_fn, torch.fx.GraphModule)

            wrapper_fn = inner_fn.meta[wrapper_fn_or_key]

        else:

            wrapper_fn = wrapper_fn_or_key



        @disable

        def wrapper():

            return wrapper_fn(inner_fn)(*args, **kwargs)



        return wrapper()





dynamo_bypassing_wrapper = DynamoBypassingWrapper()





class WrapActivationCheckpoint(HigherOrderOperator):

    



    def __init__(self) -> None:

        super().__init__("wrap_activation_checkpoint", cacheable=False)



    def __call__(self, function, *args, **kwargs):

                                                                              

                                                                          

                                   

        import torch.fx.traceback as fx_traceback

        from torch.fx import Interpreter



        kwargs["use_reentrant"] = False

        kwargs["preserve_rng_state"] = False

                                                                                        

        with fx_traceback.preserve_node_meta():

            from torch.utils.checkpoint import checkpoint



            return checkpoint(Interpreter(function).run, *args, **kwargs)





wrap_activation_checkpoint = WrapActivationCheckpoint()





class TagActivationCheckpoint(HigherOrderOperator):

    



    def __init__(self) -> None:

        super().__init__("tag_activation_checkpoint", cacheable=False)



    @staticmethod

    def divide_kwargs(kwargs):

        

        from torch.utils.checkpoint import checkpoint



        ckpt_signature = inspect.signature(checkpoint)

        checkpoint_keys = set()

        for name in ckpt_signature.parameters:

            if name in ("function", "args", "kwargs"):

                continue

            checkpoint_keys.add(name)



                                                     

        checkpoint_keys.add("preserve_rng_state")



        checkpoint_kwargs = {

            name: kwargs[name] for name in kwargs.keys() if name in checkpoint_keys

        }

        gmod_kwargs = {

            name: kwargs[name] for name in kwargs.keys() if name not in checkpoint_keys

        }

        return checkpoint_kwargs, gmod_kwargs



    @staticmethod

    def tag_nodes(gmod, is_sac):

        from torch.utils.checkpoint import CheckpointPolicy



        unique_graph_id = next(uid)

        for node in gmod.graph.nodes:

            if node.op in ("call_function", "call_method", "call_module"):

                node.meta["ac_graph_id"] = unique_graph_id

                if is_sac:

                                                                                                                

                    node.meta["recompute"] = None

                else:

                                                                                             

                    node.meta["recompute"] = CheckpointPolicy.PREFER_RECOMPUTE

        return gmod



    def __call__(self, gmod, *args, **kwargs):

        dispatch_key_set = torch._ops._compute_keyset(

            args, kwargs, self.non_fallthrough_keys

        )

        dispatch_key = dispatch_key_set.highestPriorityTypeId()

        if dispatch_key == torch._C.DispatchKey.PreDispatch:

            return super().__call__(gmod, *args, **kwargs)



        return tag_activation_checkpoint_impl(gmod, *args, **kwargs)





tag_activation_checkpoint = TagActivationCheckpoint()





def tag_activation_checkpoint_impl(gmod, *args, **kwargs):

    import torch.fx.traceback as fx_traceback

    from torch.fx import Interpreter



    if "_checkpoint_context_fn" in gmod.meta:

        warning_once(

            log,

            """
Detected that context_fn is passed to torch.utils.checkpoint under torch.compile.
Please make sure the checkpointed region does not contain in-place ops (e.g. torch.relu_).
""",

        )

                                                                              

                                                                          

                                   

        kwargs["use_reentrant"] = False

                                                                                                        

                                                                             

                                                                                                        

                                                                                                         

                                     

        kwargs["preserve_rng_state"] = False

        kwargs["context_fn"] = gmod.meta["_checkpoint_context_fn"]

                                                                                                   

                                                                                       

        gmod = TagActivationCheckpoint.tag_nodes(gmod, is_sac=True)

                                                                                        

        with fx_traceback.preserve_node_meta():

            from torch.utils.checkpoint import checkpoint



            return checkpoint(Interpreter(gmod).run, *args, **kwargs)

    else:

        gmod = TagActivationCheckpoint.tag_nodes(gmod, is_sac=False)

                                                                                        

                                                                                                 

                                                                                                                         

                                                                                                          

        with fx_traceback.preserve_node_meta():

            return Interpreter(gmod).run(*args)





@tag_activation_checkpoint.py_impl(ProxyTorchDispatchMode)

def proxy_mode_key(

    proxy_mode: ProxyTorchDispatchMode,

    gmod: GraphModule,

    *args: Any,

    **kwargs: Any,

) -> tuple[torch.Tensor]:

    assert proxy_mode.pre_dispatch, (

        "post-dispatch mode should have inlined in the Autograd key"

    )

    example_out = tag_activation_checkpoint(gmod, *args, **kwargs)

    proxy_args = pytree.tree_map(proxy_mode.tracer.unwrap_proxy, args)                            

    proxy_kwargs = pytree.tree_map(proxy_mode.tracer.unwrap_proxy, kwargs)                            

    qualname = proxy_mode.tracer.get_fresh_qualname("wrap_body")                            

    proxy_mode.tracer.root.register_module(qualname, gmod)                            

    proxy_gmod = proxy_mode.tracer.unwrap_proxy(gmod)                                           

    for node in proxy_gmod.graph.nodes:

        if "example_value" in node.meta:

            node.meta["val"] = node.meta["example_value"]

    out_proxy = proxy_mode.tracer.create_proxy(

        "call_function",

        tag_activation_checkpoint,

        (proxy_gmod, *proxy_args),

        proxy_kwargs,

    )

    return track_tensor_tree(

        example_out, out_proxy, constant=None, tracer=proxy_mode.tracer

    )

