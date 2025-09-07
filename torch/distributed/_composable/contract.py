                          

import uuid

from collections import OrderedDict

from functools import wraps

from typing import Callable, Generic, Optional, Protocol

from typing_extensions import Concatenate, ParamSpec, TypeVar



import torch

import torch.nn as nn

from torch.distributed._composable_state import _State

from torch.distributed.utils import _get_root_modules





_T = TypeVar("_T", covariant=True)

_P = ParamSpec("_P")





def generate_state_key(string="__composable_api_state_key"):

    return f"{string}_{str(uuid.uuid4())}"





STATE_KEY = generate_state_key()

REGISTRY_KEY = generate_state_key()





                                                                              

                                                                             

                                                                                

          

class RegistryItem:

    pass





_TState = TypeVar("_TState", bound="_State", covariant=True)

_M = TypeVar("_M", nn.Module, list[nn.Module])





class _ContractFn(Protocol, Generic[_P, _T, _TState]):

    def __call__(self, *args: _P.args, **kwargs: _P.kwargs) -> _T: ...



    def state(self, module: nn.Module) -> _TState: ...





def contract(

    state_cls: type[_TState] = _State,                            

) -> Callable[

    [Callable[Concatenate[_M, _P], _M]],

    _ContractFn[Concatenate[_M, _P], _M, _TState],

]:

    



                                                                                                                

    @wraps(state_cls)                          

    def inner(

        func: Callable[Concatenate[_M, _P], _M],

    ) -> _ContractFn[Concatenate[_M, _P], _M, _TState]:

        @wraps(func)

        def wrapper(

            module: _M,

            *args: _P.args,

            **kwargs: _P.kwargs,

        ) -> _M:

            inp_module = module

            modules: list[nn.Module]

            if isinstance(module, nn.Module):

                modules = [module]

            else:

                                                                               

                                                                             

                                                                            

                modules = _get_root_modules(list(module))

            state = state_cls()                             

            registry_item = RegistryItem()                             



                                                                             

                                                                             

                          

            all_orig_named_params: list[dict[str, nn.Parameter]] = []

            all_orig_named_buffers: list[dict[str, torch.Tensor]] = []

            all_orig_named_modules: list[dict[str, nn.Module]] = []



            for module in modules:

                default_all_state: dict[Callable, _State] = OrderedDict()

                default_registry: dict[str, RegistryItem] = OrderedDict()

                all_state: dict[Callable, _State] = module.__dict__.setdefault(                               

                    STATE_KEY, default_all_state

                )

                if not isinstance(all_state, dict):

                    raise AssertionError(

                        f"Distributed composable API states corrupted: {all_state}"

                    )

                registry: dict[str, RegistryItem] = module.__dict__.setdefault(                               

                    REGISTRY_KEY, default_registry

                )

                if not isinstance(registry, dict):

                    raise AssertionError(

                        f"Distributed composable API registry corrupted: {registry}"

                    )

                if func in all_state or func.__name__ in registry:

                    raise AssertionError(

                        "Each distinct composable distributed API can only be applied to a "

                        f"module once. {func.__name__} has already been applied to the "

                        f"following module:\n{module}"

                    )

                all_state.setdefault(func, state)

                registry.setdefault(func.__name__, registry_item)



                all_orig_named_params.append(OrderedDict(module.named_parameters()))

                all_orig_named_buffers.append(OrderedDict(module.named_buffers()))

                all_orig_named_modules.append(OrderedDict(module.named_modules()))



            updated = func(inp_module, *args, **kwargs)

            if updated is None:

                updated = inp_module                            

            updated_modules: list[nn.Module]

            if isinstance(updated, nn.Module):

                updated_modules = [updated]

            else:

                updated_modules = _get_root_modules(list(inp_module))                                         



            all_new_named_params: list[dict[str, nn.Parameter]] = []

            all_new_named_buffers: list[dict[str, torch.Tensor]] = []

            all_new_named_modules: list[dict[str, nn.Module]] = []

            for module in updated_modules:

                all_new_named_params.append(OrderedDict(module.named_parameters()))

                all_new_named_buffers.append(OrderedDict(module.named_buffers()))

                all_new_named_modules.append(OrderedDict(module.named_modules()))



            num_orig_modules = len(all_orig_named_modules)

            num_new_modules = len(all_new_named_modules)

            if num_orig_modules != num_new_modules:

                raise AssertionError(

                    f"{func.__name__} should return the same number of modules as input modules"

                    f"Inputs: {num_orig_modules} modules\n"

                    f"Outputs: {num_new_modules} modules"

                )



            def check_fqn(orig_fqns: list[str], new_fqns: list[str], check_key: str):

                if orig_fqns == new_fqns:

                    return



                orig_fqn_set, new_fqn_set = set(orig_fqns), set(new_fqns)

                orig_only = orig_fqn_set - new_fqn_set

                new_only = new_fqn_set - orig_fqn_set

                if len(orig_only) or len(new_only):

                    raise RuntimeError(

                        f"{check_key}"

                        "Composable distributed API implementations cannot modify FQNs.\n"

                        f"FQNs only in original: {orig_only}\n"

                        f"FQNs only in new: {new_only}"

                    )

                else:

                    raise RuntimeError(

                        f"{check_key}"

                        "Composable distributed API implementations cannot modify "

                        "the order of FQNs.\n"

                        f"Original FQNs: {orig_only}\n"

                        f"New FQNs: {new_only}"

                    )



            for orig_named_params, new_named_params in zip(

                all_orig_named_params, all_new_named_params

            ):

                check_fqn(

                    list(orig_named_params.keys()),

                    list(new_named_params.keys()),

                    "Checking parameters: ",

                )

            for orig_named_buffers, new_named_buffers in zip(

                all_orig_named_buffers, all_new_named_buffers

            ):

                check_fqn(

                    list(orig_named_buffers.keys()),

                    list(new_named_buffers.keys()),

                    "Checking buffers: ",

                )

            for orig_named_modules, new_named_modules in zip(

                all_orig_named_modules, all_new_named_modules

            ):

                check_fqn(

                    list(orig_named_modules.keys()),

                    list(new_named_modules.keys()),

                    "Checking modules: ",

                )



                                                                                   

                         



            return updated



        def get_state(module: nn.Module) -> _State:

            return module.__dict__.setdefault(                               

                STATE_KEY,

                {},                                                                

            ).get(func)                               



        wrapper.state = get_state                              



        return wrapper                              



    return inner                              





def _get_registry(module: nn.Module) -> Optional[dict[str, RegistryItem]]:

    

    return getattr(module, REGISTRY_KEY, None)

