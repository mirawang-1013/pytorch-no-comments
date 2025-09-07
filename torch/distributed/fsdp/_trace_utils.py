                          

import functools

from contextlib import contextmanager

from dataclasses import dataclass, field

from typing import Any, Callable, NamedTuple, Optional



import torch

import torch.nn as nn





@dataclass

class TracingConfig:

    



    tracer: torch.fx.Tracer = field(default_factory=torch.fx.Tracer)

    concrete_args: Optional[dict[str, Any]] = None





class _ParamUsageInfo(NamedTuple):

    



    module: nn.Module

    named_params: list[tuple[str, nn.Parameter]]





class _ExecutionInfo:

    



    def __init__(self, root_module: nn.Module) -> None:

        self.curr_module: nn.Module = root_module

        self.module_forward_order: list[nn.Module] = [root_module]

        self.module_to_param_usage_infos: dict[nn.Module, list[_ParamUsageInfo]] = {

            root_module: []

        }

        self.param_forward_order: list[nn.Parameter] = []

        self.visited_params: set[nn.Parameter] = set()





class _ExecOrderTracer:

    def __init__(self) -> None:

        self.exec_info: Optional[_ExecutionInfo] = None



    @contextmanager

    def patch_tracer(self, tracer: torch.fx.Tracer, root_module: nn.Module):

        self.exec_info = _ExecutionInfo(root_module)

        orig_call_module = tracer.call_module

        orig_create_proxy = tracer.create_proxy

        tracer.call_module = functools.partial(                               

            self._patched_call_module, orig_call_module, self.exec_info

        )

        fqn_to_param = dict(root_module.named_parameters())

        tracer.create_proxy = functools.partial(                               

            self._patched_create_proxy,

            orig_create_proxy,

            self.exec_info,

            fqn_to_param,

        )

        try:

            yield

        finally:

            tracer.call_module = orig_call_module                               

            tracer.create_proxy = orig_create_proxy                               



    def _patched_call_module(

        self,

        call_module: Callable,

        exec_info: _ExecutionInfo,

                                                             

        module: nn.Module,

        forward: Callable,

        args: tuple[Any, ...],

        kwargs: dict[str, Any],

    ) -> Any:

        

        exec_info.module_forward_order.append(module)

        named_params = list(module.named_parameters())

        curr_module = exec_info.curr_module

        if named_params:

            assert curr_module in exec_info.module_to_param_usage_infos, (

                "The current module should have already been processed by a patched `call_module`"

            )

            exec_info.module_to_param_usage_infos[exec_info.curr_module].append(

                _ParamUsageInfo(module, named_params)

            )

        prev_curr_module = curr_module

        exec_info.curr_module = module

        exec_info.module_to_param_usage_infos[module] = []

        output = call_module(module, forward, args, kwargs)

        exec_info.curr_module = prev_curr_module

        return output



    def _patched_create_proxy(

        self,

        create_proxy: Callable,

        exec_info: _ExecutionInfo,

        fqn_to_param: dict[str, nn.Parameter],

                                                              

        kind: str,

        target: torch.fx.node.Target,

        args: tuple[Any, ...],

        kwargs: dict[str, Any],

        name: Optional[str] = None,

        type_expr: Optional[Any] = None,

        proxy_factory_fn: Optional[Callable[[torch.fx.Node], torch.fx.Proxy]] = None,

    ) -> torch.fx.Proxy:

        

        proxy = create_proxy(

            kind, target, args, kwargs, name, type_expr, proxy_factory_fn

        )

        curr_module = exec_info.curr_module

        if kind in ("call_function", "call_method"):

            if args is not None:

                named_params: list[tuple[str, nn.Parameter]] = []

                for arg in args:

                    if (

                        isinstance(arg, torch.fx.Proxy)

                        and arg.node.target in fqn_to_param

                    ):

                        param = fqn_to_param[arg.node.target]                       

                        named_params.append((arg.node.target, param))                          

                        if param not in exec_info.visited_params:

                            exec_info.visited_params.add(param)

                            exec_info.param_forward_order.append(param)

                if named_params:

                    exec_info.module_to_param_usage_infos[curr_module].append(

                        _ParamUsageInfo(curr_module, named_params)

                    )

        elif kind == "call_module":

            named_params = list(curr_module.named_parameters())

            if named_params:

                exec_info.module_to_param_usage_infos[curr_module].append(

                    _ParamUsageInfo(curr_module, named_params)

                )

            for _, param in named_params:

                if param not in exec_info.visited_params:

                    exec_info.visited_params.add(param)

                    exec_info.param_forward_order.append(param)

        return proxy

