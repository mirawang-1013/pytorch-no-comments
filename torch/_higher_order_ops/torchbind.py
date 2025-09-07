                          

import logging

from contextlib import contextmanager



import torch

from torch._C import DispatchKey           

from torch._functorch._aot_autograd.utils import KNOWN_TYPES

from torch._higher_order_ops.utils import autograd_not_implemented

from torch._library.fake_class_registry import (

    _is_script_object,

    _ns_and_class_name,

    FakeScriptObject,

)

from torch._ops import HigherOrderOperator

from torch._subclasses.fake_tensor import FakeTensorMode

from torch.fx.experimental.proxy_tensor import ProxyTorchDispatchMode, track_tensor_tree

from torch.fx.node import has_side_effect

from torch.utils import _pytree as pytree





log = logging.getLogger(__name__)





                                                                           

                                    

                                                                                       

                                                                            

                                                               

class CallTorchBind(HigherOrderOperator):

    def __init__(self):

        super().__init__("call_torchbind")



    def __call__(self, obj, method, *args, **kwargs):

        return super().__call__(obj, method, *args, **kwargs)



    @staticmethod

    def schema(obj, method) -> torch.FunctionSchema:

        

        assert isinstance(obj, torch._inductor.ir.TorchBindObject)

        val = obj.get_real_obj()

        schema = val._get_method(method).schema

        schema_str = str(schema)

        new_schema_str = f"call_torchbind({str(schema.arguments[0].real_type)} {schema.arguments[0].name},"

        first_comma_index = schema_str.find(",")

        if first_comma_index == -1:

                                                                     

            first_comma_index = schema_str.rfind(") ->")

        new_schema_str = new_schema_str + " str method" + schema_str[first_comma_index:]

        new_schema = torch._C.parse_schema(new_schema_str)

        return new_schema





call_torchbind = CallTorchBind()



                                                   

                                                                     

                                                                             

                                                                                

                                         

has_side_effect(call_torchbind)



_orig_scriptmethod_call = torch.ScriptMethod.__call__





def torchbind_method_redispatch(self, *args, **kwargs):

    if _is_script_object(self.raw_owner):

        return call_torchbind(self.raw_owner, self.name, *args, **kwargs)

    return _orig_scriptmethod_call(self, *args, **kwargs)





@contextmanager

def enable_torchbind_tracing():

    

    try:

        KNOWN_TYPES.append(torch.ScriptObject)

        torch.ScriptMethod.__call__ = torchbind_method_redispatch                               

        yield

    finally:

        assert KNOWN_TYPES.pop() is torch.ScriptObject, (

            "Someone else messed with KNOWN_TYPES during tracing, exploding."

        )

        torch.ScriptMethod.__call__ = _orig_scriptmethod_call                               





@call_torchbind.py_impl(DispatchKey.CompositeExplicitAutograd)

def call_torchbind_impl(obj, method, *args, **kwargs):

    if isinstance(obj, torch.ScriptObject):

        return _orig_scriptmethod_call(getattr(obj, method), *args, **kwargs)

    elif isinstance(obj, FakeScriptObject):

        return getattr(obj.wrapped_obj, method)(*args, **kwargs)

    else:

        raise RuntimeError(f"Unsupported first arg type {type(obj)} for call_torchbind")





@call_torchbind.py_impl(ProxyTorchDispatchMode)

def inner(mode, *args, **kwargs):

    proxy_args = pytree.tree_map(mode.tracer.unwrap_proxy, args)

    proxy_kwargs = pytree.tree_map(mode.tracer.unwrap_proxy, kwargs)



    out_proxy = mode.tracer.create_proxy(

        "call_function",

        call_torchbind,

        proxy_args,

        proxy_kwargs,

    )

    out = call_torchbind(*args, **kwargs)



    obj, method, *_rest_args = args

    if isinstance(obj, torch.ScriptObject):

        ns, class_name = _ns_and_class_name(

            obj._type().qualified_name()                              

        )

        log.warning(

            "Tracing torchbind method %s.%s with real ScriptObject. This may"

            " cause the original object being mutated. If this is not intended,"

            ' You can register a fake class with torch._library.register_fake_class("%s::%s").',

            class_name,

            method,

            ns,

            class_name,

        )



    ret = track_tensor_tree(out, out_proxy, constant=None, tracer=mode.tracer)

    if "val" not in out_proxy.node.meta:

        assert out is None or isinstance(out, (int, float, bool)), (

            "Currently, only these constant dtypes are supported to be returned from torchbind methods."

        )

        out_proxy.node.meta["val"] = out

    return ret





                                                                                       

                                                                                       

                                                                            

@call_torchbind.py_impl(FakeTensorMode)

def call_torchbind_fake(mode, *args, **kwargs):

    with mode:

        out = call_torchbind_impl(*args, **kwargs)

        return pytree.tree_map_only(

            torch.Tensor,

            lambda x: mode.from_tensor(x, static_shapes=True)

            if not isinstance(x, torch._subclasses.fake_tensor.FakeTensor)

            else x,

            out,

        )





call_torchbind.py_autograd_impl(

    autograd_not_implemented(call_torchbind, deferred_error=True)

)





@call_torchbind.py_functionalize_impl

def call_torchbind_func(ctx, *args, **kwargs):

    from torch._higher_order_ops.effects import handle_effects



    return handle_effects(

        ctx.mode._allow_token_discovery, ctx.mode._tokens, call_torchbind, args, kwargs

    )

