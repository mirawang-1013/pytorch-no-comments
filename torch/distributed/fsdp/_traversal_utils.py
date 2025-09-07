



import collections



import torch.nn as nn

from torch.distributed._composable.contract import _get_registry

from torch.distributed.fsdp._common_utils import _FSDPState, _get_module_fsdp_state





"""
[Note: FSDP State Traversal]
For the wrapper code path, ``_FSDPState`` is the ``FullyShardedDataParallel``
module wrapping a fully sharded module, and for the non-wrapper code path,
``_FSDPState`` is an object that gets embedded on a fully sharded module.
See [Note: Fully Sharded Module] for the definition.

There are three common traversal idioms: Given a root module,
- ``_get_fsdp_states()`` returns all ``_FSDPState`` s in the tree.
- ``get_fsdp_root_states()`` returns all local root ``_FSDPState`` s in the
tree (i.e. those with ``_is_root == True``).
- ``_get_fsdp_handles()``returns all ``FlatParamHandle`` s in the tree.

All of these methods must take in the root module (i.e. an ``nn.Module``) and
not a general ``_FSDPState`` because ``_FSDPState`` does not support a graph
traversal, whereas ``nn.Module`` has ``nn.Module.modules()`` for traversal.
"""





def _composable(module: nn.Module) -> bool:

    

                                                                      

    registry = _get_registry(module)

    if registry is None:

        return True

    return "replicate" not in registry





                                                                       

                                                                            

                                                                               

def _get_fsdp_states_with_modules(

    module: nn.Module,

) -> tuple[list[_FSDPState], list[nn.Module]]:

    

    fsdp_states: list[_FSDPState] = []

    fsdp_modules: list[nn.Module] = []

                                                                             

                                                    

    visited_fsdp_states: set[_FSDPState] = set()

                                                                            

                                      

    visited_modules: set[nn.Module] = set()



                                                                       

                                                                            

                               

    deque: collections.deque[nn.Module] = collections.deque([module])

    while deque:

        submodule = deque.popleft()

        visited_modules.add(submodule)

        if not _composable(submodule):

            continue

        for child_module in reversed(list(submodule.children())):

            if child_module not in visited_modules:

                deque.appendleft(child_module)

        optional_state = _get_module_fsdp_state(submodule)

        if optional_state is not None and optional_state not in visited_fsdp_states:

            visited_fsdp_states.add(optional_state)

            fsdp_states.append(optional_state)

            fsdp_modules.append(submodule)

    return fsdp_states, fsdp_modules





def _get_fsdp_states(module: nn.Module) -> list[_FSDPState]:

    

    fsdp_states, _ = _get_fsdp_states_with_modules(module)

    return fsdp_states





def _get_fsdp_handles(module: nn.Module) -> list:

    

    handles = [

        fsdp_state._handle

        for fsdp_state in _get_fsdp_states(module)

        if fsdp_state._handle is not None

    ]

    return handles

