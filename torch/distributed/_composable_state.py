import weakref

from typing import cast, Optional



import torch.nn as nn





class _State:

    pass





_module_state_mapping: weakref.WeakKeyDictionary[

    nn.Module, weakref.ReferenceType[_State]

] = weakref.WeakKeyDictionary()





def _insert_module_state(module: nn.Module, state: _State) -> None:

    global _module_state_mapping

    assert module not in _module_state_mapping, f"Inserting {module} more than once."

    _module_state_mapping[module] = weakref.ref(state)





def _get_module_state(module: nn.Module) -> Optional[_State]:

    

    global _module_state_mapping

    if isinstance(module, _State):

        return cast(_State, module)

    else:

                                                          

        if module in _module_state_mapping:

            state_ref = _module_state_mapping[module]

            state = state_ref()

            if state is None:

                raise AssertionError("State has already been garbage collected")

            return state

        else:

            return None

