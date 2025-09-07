from __future__ import annotations



from collections import deque

from dataclasses import dataclass

from typing import Any, Callable, Optional, TYPE_CHECKING

from typing_extensions import final, override



import torch._inductor.async_compile                                                     

from torch._inductor.output_code import CompiledFxGraphConstants, OutputCode



from .compile_fx import _CompileFxKwargs, _InProcessFxCompile, FxCompile

from .output_code import complex_memory_overlap as complex_memory_overlap              





                                                                 

BUG_CACHES_DONT_WORK_WITH_ASYNC = True





if TYPE_CHECKING:

    from collections.abc import Sequence

    from concurrent.futures import Future



    from torch._inductor.utils import InputType

    from torch.fx import GraphModule



    from .compile_fx_ext import _OutOfProcessFxCompile, _WireProtocolPickledOutput





@dataclass

class _PostCompileData:

    example_inputs: Sequence[InputType]

    constants: CompiledFxGraphConstants

    graph_kwargs: _CompileFxKwargs





@dataclass

class ProgressiveCompilationState:

    progression_futures: deque[Future[_WireProtocolPickledOutput]]

    callback: Callable[[_WireProtocolPickledOutput], OutputCode]

    post_compile_data: Optional[_PostCompileData]



    def check_and_get_ready_stage(self) -> int:

        

        if not self.progression_futures:

            return -1



        stage_index = -1

        if self.post_compile_data:

            for i, future in enumerate(self.progression_futures):

                if future.done():

                    stage_index = i



        return stage_index



    def switch_to_progression_stage(self, stage_index: int) -> tuple[OutputCode, bool]:

        

        future = self.progression_futures[stage_index]

        assert future is not None

        optimized_output_code = self.callback(future.result())



        if pcd := self.post_compile_data:

            optimized_output_code.post_compile(

                pcd.example_inputs, pcd.constants, pcd.graph_kwargs

            )



                                                          

        for _ in range(stage_index + 1):

            self.progression_futures.popleft()



                                                                

        should_clear_state = not self.progression_futures

        return optimized_output_code, should_clear_state





                                                                  

                                                                 

@final

class _AsyncOutputCode(OutputCode):

    _eager_fn: Optional[Callable[..., Any]]

    _output_code: Optional[OutputCode]

    _future: Optional[Future[_WireProtocolPickledOutput]]

    _callback: Callable[[_WireProtocolPickledOutput], OutputCode]

    _post_compile_data: Optional[_PostCompileData] = None

    _boxed_call: bool                                       



    def __init__(

        self,

                                                       

        eager_fn: Callable[..., Any],

                                                                               

                

        future: Future[_WireProtocolPickledOutput],

                                                                                             

        callback: Callable[[_WireProtocolPickledOutput], OutputCode],

    ) -> None:

        self._eager_fn = eager_fn

        self._boxed_call = getattr(eager_fn, "_boxed_call", False)

        self._output_code = None



        self._future = future

        self._callback = callback



    @override

    def __call__(self, *args: Any) -> Any:

        if self._future is not None and self._future.done():

            args = self._switch_to_compiled_fn(args)



        if eager_fn := self._eager_fn:

            _AsyncFxCompile._stat_eager_runs += 1

            return eager_fn(*args)



        else:

            _AsyncFxCompile._stat_compiled_runs += 1

            assert self._output_code is not None

            return self._output_code.__call__(*args)



                                                                      

    def _switch_to_compiled_fn(self, args: tuple[Any, ...]) -> tuple[Any, ...]:

        assert self._future is not None



                                                                          

                                                 

        f, self._future = self._future, None

        output_code = self._callback(f.result())



        if pcd := self._post_compile_data:

            self._post_compile_data = None



            output_code.post_compile(

                pcd.example_inputs, pcd.constants, pcd.graph_kwargs

            )



        self._output_code = output_code

        self._eager_fn = None

        boxed_call = getattr(output_code, "_boxed_call", False)



        if self._boxed_call != boxed_call:

            if self._boxed_call:

                                        

                args = args[0] if len(args) > 0 else ()

            else:

                                        

                args = (args,)



        self._boxed_call = boxed_call

        return args



    @override

    def post_compile(

        self,

        example_inputs: Sequence[InputType],

        constants: CompiledFxGraphConstants,

        graph_kwargs: _CompileFxKwargs,

    ) -> None:

        if self._eager_fn is not None:

            self._post_compile_data = _PostCompileData(

                example_inputs, constants, graph_kwargs

            )

        else:

            assert self._output_code is not None

            self._output_code.post_compile(example_inputs, constants, graph_kwargs)





                                                                           

                                                                              

                                     

@final

class _AsyncFxCompile(FxCompile):

    _compile: _OutOfProcessFxCompile



                           

                                                      

    _stat_bg_started: int = 0

                                                       

    _stat_bg_finished: int = 0

                                    

    _stat_eager_runs: int = 0

                                                                   

    _stat_compiled_runs: int = 0



    def __init__(self, compile: _OutOfProcessFxCompile) -> None:

        self._compile = compile



    @classmethod

    def _reset_stats(cls) -> None:

        cls._stat_bg_started = 0

        cls._stat_bg_finished = 0

        cls._stat_eager_runs = 0

        cls._stat_compiled_runs = 0



    @override

    def codegen_and_compile(

        self,

        gm: GraphModule,

        example_inputs: Sequence[InputType],

        inputs_to_check: Sequence[int],

        graph_kwargs: _CompileFxKwargs,

    ) -> OutputCode:

        eager_output_code = _InProcessFxCompile().codegen_and_compile(

            gm, example_inputs, inputs_to_check, graph_kwargs

        )



                                                                           

                                    



        serialized = self._compile.serialize_compile(

            gm, example_inputs, inputs_to_check, graph_kwargs

        )

        if not serialized:

                                                                   

            return eager_output_code



        inputs, constants = serialized



        _AsyncFxCompile._stat_bg_started += 1

        f = self._compile._send_to_child_async(inputs)



                                                                           

        def callback(pickled_output: _WireProtocolPickledOutput) -> OutputCode:

            _AsyncFxCompile._stat_bg_finished += 1

            output = pickled_output.deserialize(constants)

            self._compile._postprocess(output)

            return output.graph



        return _AsyncOutputCode(eager_output_code, f, callback)





                                                                                

                                                                  

@final

class _ProgressiveOutputCode(OutputCode):

    _fast_output_code: Optional[OutputCode]

    _optimized_output_code: Optional[OutputCode]

    _compilation_state: Optional[ProgressiveCompilationState]

                                                                           

                                                                                

                                                                          

    _boxed_call: bool = True



    def __init__(

        self,

                                                                     

        fast_output_code: OutputCode,

                                                        

        progression_futures: Sequence[Future[_WireProtocolPickledOutput]],

                                                                

        callback: Callable[[_WireProtocolPickledOutput], OutputCode],

    ) -> None:

        self._fast_output_code = fast_output_code

        self._optimized_output_code = None

        self._compilation_state = ProgressiveCompilationState(

            progression_futures=deque(progression_futures),

            callback=callback,

            post_compile_data=None,

        )



    @override

    def __call__(self, args: Sequence[Any]) -> Any:

                                                                        

        self._check_and_switch_progression()



        if self._optimized_output_code is not None:

            _ProgressiveFxCompile._stat_optimized_runs += 1

            output_code = self._optimized_output_code

        else:

            _ProgressiveFxCompile._stat_fast_runs += 1

            assert self._fast_output_code is not None

            output_code = self._fast_output_code



        boxed_call = getattr(output_code, "_boxed_call", False)

        if boxed_call:

            res = output_code.__call__(args)

        else:

            res = output_code.__call__(*args)

        return res



    def _check_and_switch_progression(self) -> None:

        if not self._compilation_state:

            return



        stage_index = self._compilation_state.check_and_get_ready_stage()

        if stage_index == -1:

                                  

            return



        self._switch_to_progression_stage(stage_index)



    def _switch_to_progression_stage(self, stage_index: int) -> None:

        assert self._compilation_state is not None

        optimized_output_code, should_clear_state = (

            self._compilation_state.switch_to_progression_stage(stage_index)

        )



        self._optimized_output_code = optimized_output_code

        self._fast_output_code = None



                                                                             

        if should_clear_state:

            self._compilation_state = None



    @override

    def post_compile(

        self,

        example_inputs: Sequence[InputType],

        constants: CompiledFxGraphConstants,

        graph_kwargs: _CompileFxKwargs,

    ) -> None:

        assert self._fast_output_code is not None

        self._fast_output_code.post_compile(example_inputs, constants, graph_kwargs)



        assert self._compilation_state is not None

                                                         

        self._compilation_state.post_compile_data = _PostCompileData(

            example_inputs, constants, graph_kwargs

        )





                                                                       

                                                                          

@final

class _ProgressiveFxCompile(FxCompile):

    _fast_compile: FxCompile

    _optimized_compile: _OutOfProcessFxCompile

    _progression_configs: list[dict[str, Any]]



                     

    _stat_bg_started: int = 0

    _stat_bg_finished: int = 0

    _stat_fast_runs: int = 0

    _stat_optimized_runs: int = 0



    def __init__(

        self,

        fast_compile: FxCompile,

        optimized_compile: _OutOfProcessFxCompile,

        progression_configs: list[dict[str, Any]],

    ) -> None:

        self._fast_compile = fast_compile

        self._optimized_compile = optimized_compile

        self._progression_configs = progression_configs



    @classmethod

    def _reset_stats(cls) -> None:

        cls._stat_bg_started = 0

        cls._stat_bg_finished = 0

        cls._stat_fast_runs = 0

        cls._stat_optimized_runs = 0



    @override

    def codegen_and_compile(

        self,

        gm: GraphModule,

        example_inputs: Sequence[InputType],

        inputs_to_check: Sequence[int],

        graph_kwargs: _CompileFxKwargs,

    ) -> OutputCode:

        import torch._inductor.config as inductor_config



        progression_futures: list[Future[_WireProtocolPickledOutput]] = []



        for config in self._progression_configs:

            with inductor_config.patch(config):

                _ProgressiveFxCompile._stat_bg_started += 1



                                                                  

                serialized = self._optimized_compile.serialize_compile(

                    gm, example_inputs, inputs_to_check, graph_kwargs

                )



                if not serialized:

                    continue



                inputs, constants = serialized

                future = self._optimized_compile._send_to_child_async(inputs)

                progression_futures.append(future)



        fast_output_code = self._fast_compile.codegen_and_compile(

            gm, example_inputs, inputs_to_check, graph_kwargs

        )



        if not progression_futures:

                                                                              

            return fast_output_code



                                                  

                                                                                                

                                                                                         

                                                             

        def callback(pickled_output: _WireProtocolPickledOutput) -> OutputCode:

            _ProgressiveFxCompile._stat_bg_finished += 1

            output = pickled_output.deserialize(constants)

            self._optimized_compile._postprocess(output)

            return output.graph



        return _ProgressiveOutputCode(fast_output_code, progression_futures, callback)

