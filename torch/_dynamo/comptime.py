



import builtins

import dis

import time

import traceback

from collections.abc import Sequence

from typing import Any, Callable, Optional, TextIO, Union



import torch

from torch._dynamo.symbolic_convert import InstructionTranslatorBase

from torch._dynamo.variables.base import VariableTracker

from torch._subclasses.fake_tensor import FakeTensor

from torch.fx.experimental.symbolic_shapes import free_symbols



from .exc import unimplemented_v2

from .variables import CellVariable

from .variables.constant import ConstantVariable

from .variables.tensor import SymNodeVariable





class ComptimeVar:

    



    def __init__(self, v: VariableTracker) -> None:

        self.__variable = v



    def as_proxy(self) -> Union[VariableTracker, Sequence[VariableTracker]]:

        

        return self.__variable.as_proxy()



    def is_proxy(self) -> bool:

        

        return self.__variable.is_proxy()



    def as_fake(self) -> Union[FakeTensor, torch.SymInt]:

        

        return self.__variable.as_proxy().node.meta["example_value"]



    def size(self, dim: Optional[int] = None) -> Union[int, torch.SymInt]:

        

        return self.as_fake().size(dim)                                          



    def python_type(self) -> type:

        

        return self.__variable.python_type()



    def as_python_constant(self) -> Any:

        

        return self.__variable.as_python_constant()



    def is_python_constant(self) -> bool:

        

        return self.__variable.is_python_constant()



    def is_dynamic(self) -> bool:

        if isinstance(self.__variable, SymNodeVariable):

            fs = free_symbols(self.__variable.sym_num)

            return bool(fs)

        return False



    def force_static(self) -> None:

        

        if isinstance(self.__variable, SymNodeVariable):

            self.__variable.evaluate_expr()

        elif isinstance(self.__variable, ConstantVariable):

                                                                          

            pass

        else:

            raise AssertionError(

                f"cannot force {self.__variable} ({type(self.__variable)}) static"

            )



    def _i_will_not_complain_if_bc_breaks_VariableTracker(self) -> VariableTracker:

        

        return self.__variable



    def __repr__(self) -> str:

        return self.__variable.debug_repr()



                                         





class ComptimeContext:

    



    def __init__(self, tx: InstructionTranslatorBase) -> None:

        self.__tx = tx



    def get_local(self, name: str, *, stacklevel: int = 0) -> ComptimeVar:

        

        tx = self.__get_tx(stacklevel)

        var = tx.symbolic_locals[name]



                                                                

        if isinstance(var, CellVariable):

            return ComptimeVar(tx.output.side_effects.load_cell(var))



        return ComptimeVar(var)



    def graph_break(self, msg: str = "ComptimeContext.graph_break") -> None:

        

        unimplemented_v2(

            gb_type="ComptimeContext graph break",

            context=msg,

            explanation=f"Manually triggered ComptimeContext graph break with message {msg}.",

            hints=[],

        )



    def graph(self) -> torch.fx.Graph:

        

        return self.__tx.output.graph



    def assert_static(self, val: ComptimeVar) -> None:

        

        assert not val.is_dynamic(), (

            "expected static but got dynamic (run with TORCH_LOGS=dynamic for more info)"

        )



    def print_graph(

        self, *, verbose: bool = True, file: Optional[TextIO] = None

    ) -> None:

        

        print(

            self.__tx.output.graph.python_code("self", verbose=verbose).src, file=file

        )



    def parent(self) -> "ComptimeContext":

        return ComptimeContext(self.__tx.parent)                          



    def __get_tx(self, stacklevel: int) -> Any:

        tx = self.__tx

        for _ in range(stacklevel):

            tx = tx.parent                            

        return tx



    def print(self, val: Any, *, file: Optional[TextIO] = None) -> None:

        print(repr(val), file=file)



    def print_disas(

        self, *, file: Optional[TextIO] = None, stacklevel: int = 0

    ) -> None:

        

        tx = self.__get_tx(stacklevel)

        print(

            dis.Bytecode(

                tx.f_code,

                current_offset=tx.instructions[tx.instruction_pointer].offset,

            ).dis(),

            file=file,

        )



    def print_value_stack(

        self, *, file: Optional[TextIO] = None, stacklevel: int = 0

    ) -> None:

        

        tx = self.__get_tx(stacklevel)

        for s in tx.stack:

            print(f"- {s.debug_repr()}", file=file)



    def print_locals(

        self, *, file: Optional[TextIO] = None, stacklevel: int = 0

    ) -> None:

        

        tx = self.__get_tx(stacklevel)

        for k, v in tx.symbolic_locals.items():

            print(f"{k} = {v.debug_repr()}", file=file)



    def print_bt(self, *, file: Optional[TextIO] = None, stacklevel: int = 0) -> None:

        

        stack = []

        tx = self.__get_tx(stacklevel)

        while tx is not None:

            stack.append(tx.frame_summary())

            tx = getattr(tx, "parent", None)

        print(

            "".join(traceback.StackSummary.from_list(reversed(stack)).format()),

            file=file,

        )



    def print_guards(self, *, file: Optional[TextIO] = None) -> None:

        

                                                                       

                 

        print(

            "\n".join(f"{repr(guard)}" for guard in sorted(self.__tx.output.guards)),

            file=file,

        )



    def _i_will_not_complain_if_bc_breaks_InstructionTranslator(

        self,

    ) -> InstructionTranslatorBase:

        

        return self.__tx



    def sleep(self, sec: Union[int, float]) -> None:

        time.sleep(sec)





class _Comptime:

    @staticmethod

    def __call__(

        fn: Callable[[ComptimeContext], Any],

        fallback_fn: Callable[[], Any] = lambda: None,

    ) -> Any:

        

        fallback_fn()



                                                       



    @staticmethod

    def graph_break() -> None:

        comptime(lambda ctx: ctx.graph_break())



    @staticmethod

    def print(e: Any) -> None:

        comptime(lambda ctx: ctx.print(ctx.get_local("e")), lambda: print(e))



    @staticmethod

    def print_graph() -> None:

        comptime(lambda ctx: ctx.print_graph())



    @staticmethod

    def print_disas(*, stacklevel: int = 0) -> None:

        comptime(

            lambda ctx: ctx.print_disas(

                stacklevel=ctx.get_local("stacklevel").as_python_constant() + 1

            )

        )



    @staticmethod

    def print_value_stack(*, stacklevel: int = 0) -> None:

        comptime(

            lambda ctx: ctx.print_value_stack(

                stacklevel=ctx.get_local("stacklevel").as_python_constant() + 1

            )

        )



                                                                         

                                                                              

                                                                 

    @staticmethod

    def print_value_stack_and_return(e: Any, *, stacklevel: int = 0) -> Any:

        comptime(

            lambda ctx: ctx.print_value_stack(

                stacklevel=ctx.get_local("stacklevel").as_python_constant() + 1

            )

        )

        return e



    @staticmethod

    def print_locals(*, stacklevel: int = 0) -> None:

        comptime(

            lambda ctx: ctx.print_locals(

                stacklevel=ctx.get_local("stacklevel").as_python_constant() + 1

            )

        )



    @staticmethod

    def print_bt(*, stacklevel: int = 0) -> None:

        comptime(

            lambda ctx: ctx.print_bt(

                stacklevel=ctx.get_local("stacklevel").as_python_constant() + 1

            )

        )



    @staticmethod

    def print_guards() -> None:

        comptime(lambda ctx: ctx.print_guards())



    @staticmethod

    def assert_static(val: Any) -> None:

        comptime(lambda ctx: ctx.assert_static(ctx.get_local("val")))



    @staticmethod

    def force_static(val: Any) -> None:

        comptime(lambda ctx: ctx.get_local("val").force_static())



    @staticmethod

    def breakpoint() -> None:

        



        def inner(inner_ctx: ComptimeContext) -> None:

            ctx = inner_ctx.parent()              

            builtins.breakpoint()



        comptime(inner)



    @staticmethod

    def sleep(sec: Union[int, float]) -> None:

        comptime(lambda ctx: ctx.sleep(ctx.get_local("sec").as_python_constant()))





comptime = _Comptime()

