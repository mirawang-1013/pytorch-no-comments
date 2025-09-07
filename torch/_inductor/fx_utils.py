                          

import contextlib

import operator

from collections import defaultdict

from typing import Any, Callable, Optional



import sympy



import torch

import torch.fx

from torch._dispatch.python import enable_python_dispatcher

from torch._subclasses.fake_tensor import FakeTensorMode

from torch.fx.experimental.symbolic_shapes import (

    compute_unbacked_bindings,

    rebind_unbacked,

    statically_known_true,

    sym_eq,

)

from torch.utils import _pytree as pytree

from torch.utils._ordered_set import OrderedSet

from torch.utils._pytree import tree_map

from torch.utils.flop_counter import flop_registry



from .virtualized import V





                                                                         

                                                                  

def matches_module_function_pattern(

    pattern: tuple[type[torch.nn.modules.Module], Callable[..., Any]],

    node: torch.fx.node.Node,

    modules: dict[str, torch.nn.modules.Module],

) -> bool:

    if len(node.args) == 0:

        return False

    if not isinstance(node.args[0], torch.fx.Node) or not isinstance(

        node, torch.fx.Node

    ):

        return False

                                   

    if node.args[0].op != "call_module":

        return False

    if not isinstance(node.args[0].target, str):

        return False

    if node.args[0].target not in modules:

        return False

    if type(modules[node.args[0].target]) is not pattern[0]:

        return False

                                                     

    if node.op != "call_function" and node.op != "call_method":

        return False

    if node.target != pattern[1]:

        return False

                                                                 

    if len(node.args[0].users) > 1:

        return False

    return True





class FakeTensorUpdater:

    



    def __init__(self, graph: torch.fx.Graph) -> None:

        self.processed_hashes = OrderedSet[Any]()

        self.graph = graph



        for node in self.graph.nodes:

            self.processed_hashes.add(self.hash_node(node))



    def hash_node(self, node: torch.fx.Node):

                                                 

        return (node, node.target, id(node.args), id(node.kwargs))



    def incremental_update(self):

        

        existing_storages: defaultdict[Optional[int], int] = defaultdict(int)

        for node in self.graph.nodes:

            existing_storages[get_node_storage(node)] += 1



        def is_intlist_same(new, old):

            return statically_known_true(sym_eq(new, old))



        def is_fake_tensor_same(new, old, *, node):

            if type(new) != type(old):

                return False

            if isinstance(new, (list, tuple)):

                if len(new) != len(old):

                    return False

                return all(

                    is_fake_tensor_same(new_i, old_i, node=node)

                    for new_i, old_i in zip(new, old)

                )

            if new is None:

                return old is None

            if not isinstance(new, torch.Tensor):

                assert isinstance(new, (torch.SymInt, torch.SymBool, torch.SymFloat)), (

                    f"Unknown type {type(new)} in {self.graph}"

                )

                return (

                    new.node.shape_env._maybe_evaluate_static(

                        sympy.Eq(new.node.expr, old.node.expr)

                    )

                    == sympy.true

                )

            if not is_intlist_same(new.shape, old.shape) or new.layout != old.layout:

                return False

            if new.layout == torch.strided and (

                not is_intlist_same(new.stride(), old.stride())

                or not statically_known_true(

                    new.storage_offset() == old.storage_offset()

                )

            ):

                return False



            if new.device != old.device:

                return False



            if get_storage(new) == get_storage(old):

                return True



            def any_user_may_alias(node):

                if not isinstance(node.meta["val"], torch.Tensor):

                                                                                  

                    return True

                for user in node.users:

                    if not (

                        isinstance(

                            user.target,

                            (torch._ops.OpOverload, torch._ops.HigherOrderOperator),

                        )

                        or user.target

                        == torch._inductor.fx_passes.reinplace._generalized_scatter

                    ):

                        return True

                    if isinstance(user.target, torch._ops.HigherOrderOperator):

                                                                                     

                                                                              

                        continue

                                                                                 

                                                                             

                                                                                              

                                                                   

                    is_valid, args, kwargs = get_fake_args_kwargs(user)

                    if not is_valid:

                        return True

                    with (

                        V.fake_mode,

                        enable_python_dispatcher(),

                        contextlib.ExitStack() as stack,

                    ):

                                                                               

                                                                    

                        shape_env = V.fake_mode.shape_env

                        if shape_env is not None:

                            stack.enter_context(

                                shape_env.ignore_fresh_unbacked_symbols()

                            )

                        new_fake_tensor = user.target(*args, **kwargs)

                    if not isinstance(new_fake_tensor, torch.Tensor):

                                                                                      

                        return True

                    if get_storage(new_fake_tensor) == get_storage(node.meta["val"]):

                        return True

                return False



                                                                                                    

                                                                                                  

                                                

            if (

                existing_storages[get_storage(old)] == 1

                and get_storage(new) not in existing_storages

                and not any_user_may_alias(node)

            ):

                return True



            return False



        def should_process_node(node):

                                                                     

                                                                       

                                                                        

                                                                       

                                 

            return node.op == "call_function" and (

                isinstance(node.target, torch._ops.OpOverload)

                or node.target == operator.getitem

                or node.target

                == torch._inductor.fx_passes.reinplace._generalized_scatter

            )



        to_process = OrderedSet[int]()

        for node in self.graph.nodes:

                                                                           

                                                                       

                                                                                 

                                   

            if (

                self.hash_node(node) in self.processed_hashes

                and id(node) not in to_process

            ):

                continue



            if not should_process_node(node):

                continue



            is_valid, args, kwargs = get_fake_args_kwargs(node)

            if not is_valid:

                continue

            with V.fake_mode, enable_python_dispatcher():

                new_fake_tensor = node.target(*args, **kwargs)



            if "val" in node.meta and is_fake_tensor_same(

                new_fake_tensor, node.meta["val"], node=node

            ):

                continue



            rebind_unbacked(V.fake_mode.shape_env, node, new_fake_tensor)



            node.meta["val"] = new_fake_tensor

            if (shape_env := V.fake_mode.shape_env) and (

                symbol_to_path := compute_unbacked_bindings(shape_env, new_fake_tensor)

            ):

                                                         

                node.meta["unbacked_bindings"] = symbol_to_path



            existing_storages[get_node_storage(node)] += 1



            to_process.update([id(user) for user in node.users])



            self.processed_hashes.add(self.hash_node(node))





def get_storage(t: torch.Tensor) -> int:

    return t.untyped_storage()._cdata





def get_node_storage(node: torch.fx.Node) -> Optional[int]:

    if "val" not in node.meta:

        return None

    if not isinstance(node.meta["val"], torch.Tensor):

        return None

    if not torch._C._has_storage(node.meta["val"]):

        return None

    return get_storage(node.meta["val"])





def get_fake(x):

    if isinstance(x, torch.fx.Node):

        if "val" not in x.meta:

            return x

        return x.meta["val"]

    return x





def get_fake_args_kwargs(x: torch.fx.Node) -> tuple[bool, tuple[Any], dict[str, Any]]:

    

    args, kwargs = tree_map(get_fake, (x.args, x.kwargs))

    if any(

        isinstance(a, torch.fx.Node) for a in pytree.arg_tree_leaves(*args, **kwargs)

    ):

        return False, args, kwargs

    return True, args, kwargs





def is_node_realized(node: torch.fx.Node) -> bool:

    

    from torch._inductor.lowering import fallbacks, needs_realized_inputs



    def is_buffer(node: torch.fx.Node) -> bool:

        if node.op == "call_function" and node.target is operator.getitem:

                                                                   

                                               

                                  

                                    

                                                                

            return is_buffer(node.args[0])                          

        return node.op in ("placeholder", "output") or node.target in fallbacks



    if is_buffer(node):

        return True



    def realizes_inputs(node: torch.fx.Node) -> bool:

        return node.op == "output" or node.target in needs_realized_inputs



    if any(realizes_inputs(user) for user in node.users):

        return True



                                           

    return False





def count_flops_fx(node: torch.fx.Node) -> Optional[int]:

    if not countable_fx(node) or isinstance(node.target, str):

        return None

    with FakeTensorMode(allow_non_fake_inputs=True):

        success, args, kwargs = get_fake_args_kwargs(node)



        if success:

            with torch.utils.flop_counter.FlopCounterMode(

                display=False

            ) as flop_counter_mode:

                node.target(*args, **kwargs)



            counted_flops = flop_counter_mode.get_total_flops()

            return counted_flops

    return None





def countable_fx(node: torch.fx.Node) -> bool:

    

    assert isinstance(node, torch.fx.Node)

    if not hasattr(node, "target"):

        return False

    target = node.target

    if not hasattr(target, "overloadpacket"):

        return target in flop_registry

    packet = target.overloadpacket

    return packet in flop_registry

