from typing import Any, Callable, Optional, TypeVar

from typing_extensions import ParamSpec, TypeVarTuple, Unpack



from torch._prims.context import TorchRefsMode

from torch.fx import GraphModule

from torch.fx.experimental.proxy_tensor import make_fx, wrapper_and_args_for_make_fx





T = TypeVar("T")

P = ParamSpec("P")

Ts = TypeVarTuple("Ts")





def execute(

    gm: GraphModule,

    *args: Unpack[Ts],

    executor: str = "aten",

    executor_parameters: Optional[dict] = None,

) -> Any:

    



    if executor == "aten":

        return gm.forward(*args)



    msg = f"Received unexpected value for 'executor': {executor}. Allowed values are: aten."

    raise ValueError(msg)





def make_traced(fn: Callable[P, T]) -> Callable[P, T]:

    



    def _traced(*args: P.args, **kwargs: P.kwargs) -> T:

        executor = str(kwargs.pop("executor", "aten"))



                       

        wrapped, all_args = wrapper_and_args_for_make_fx(fn, args, kwargs)



        with TorchRefsMode():

            gm = make_fx(wrapped)(all_args)

        return execute(gm, all_args, executor=executor)



    return _traced                              

