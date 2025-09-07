                          

"""Tracing.

This module contains functionality to support the JIT's tracing frontend, notably:
    * torch.jit.trace
    * torch.jit.trace_module

This is not intended to be imported directly; please use the exposed
functionalities in `torch.jit`.
"""



import contextlib

import copy

import functools

import inspect

import os

import re

import warnings

from enum import Enum

from typing import Any, Callable, Optional, TypeVar

from typing_extensions import ParamSpec



import torch

from torch._jit_internal import (

    _get_model_id,

    _qualified_name,

    get_callable_argument_names,

    is_scripting,

)

from torch.autograd import function

from torch.jit._script import _CachedForward, script, ScriptModule

from torch.jit._state import _enabled, _python_cu

from torch.nn import Module

from torch.testing._comparison import default_tolerances





_flatten = torch._C._jit_flatten

_unflatten = torch._C._jit_unflatten



R = TypeVar("R", covariant=True)                                  

P = ParamSpec("P")





def _create_interpreter_name_lookup_fn(frames_up=1):

    def _get_interpreter_name_for_var(var):

        frame = inspect.currentframe()

        if not frame:

            raise RuntimeError("failed to inspect frame")



        i = 0

        while i < frames_up + 1:

            frame = frame.f_back

            if not frame:

                raise RuntimeError("failed to get frame")

            i += 1



        f_locals = frame.f_locals



        for k, v in f_locals.items():

            if isinstance(v, torch.Tensor) and var is v:

                return k if k != "self" else ""

        return ""



    return _get_interpreter_name_for_var





def _unique_state_dict(module, keep_vars=False):

                                                                          

                                                                          

                                                                        

    state_dict = module.state_dict(keep_vars=True)

    filtered_dict = type(state_dict)()

    seen_ids: set[int] = set()

    for k, v in state_dict.items():

        if id(v) in seen_ids:

            continue

        seen_ids.add(id(v))

        if keep_vars:

            filtered_dict[k] = v

        else:

            filtered_dict[k] = v.detach()

    return filtered_dict





class ONNXTracedModule(torch.nn.Module):

    def __init__(

        self,

        inner,

        strict=True,

        force_outplace=False,

        return_inputs=False,

        return_inputs_states=False,

    ):

        super().__init__()

                                                                   

                                                                           

                                                             

        self.inner = inner

        self.strict = strict

        self._force_outplace = force_outplace

        self._return_inputs = return_inputs

        self._return_inputs_states = return_inputs_states



    def forward(self, *args: torch.Tensor):

        in_vars, in_desc = _flatten(args)

                                                                       

                                                                                      

        module_state = list(_unique_state_dict(self, keep_vars=True).values())



        ret_inputs = []

        inputs_states = []

        outs = []



        def wrapper(*args):

            in_args: list[torch.Tensor] = []

            for i in range(len(in_vars)):

                if not isinstance(args[i], torch.Tensor):

                    raise RuntimeError("Expected Tensor argument")

                in_args.append(args[i])



            trace_inputs = _unflatten(in_args, in_desc)



            if self._return_inputs:

                ret_inputs.append(

                    tuple(x.clone(memory_format=torch.preserve_format) for x in args)

                )

            if self._return_inputs_states:

                inputs_states.append(_unflatten(in_args, in_desc))

            outs.append(self.inner(*trace_inputs))

            if self._return_inputs_states:

                inputs_states[0] = (inputs_states[0], trace_inputs)

            out_vars, _ = _flatten(outs)

            if len(out_vars) == 1:

                return out_vars[0]

            else:

                return tuple(out_vars)



        graph, _out = torch._C._create_graph_by_tracing(

            wrapper,

            in_vars + module_state,

            _create_interpreter_name_lookup_fn(),

            self.strict,

            self._force_outplace,

        )



        if self._return_inputs:

            return graph, outs[0], ret_inputs[0]

        if self._return_inputs_states:

            return graph, outs[0], inputs_states[0]

        else:

            return graph, outs[0]





def _clone_inputs(args):

    def clone_input(a):

        if a is None:

            return None

        elif isinstance(a, torch.Tensor):

                                                                          

            v = (

                a.detach()

                .clone(memory_format=None if a.is_mkldnn else torch.preserve_format)

                .requires_grad_(a.requires_grad)

            )

            if a.grad is not None:

                v.grad = clone_input(v.grad)

            return v

        else:

            return a.clone(memory_format=torch.preserve_format)



    return function._nested_map(

        lambda x: isinstance(x, torch.Tensor), clone_input, condition_msg="tensors"

    )(args)





                                                                            

_JIT_TIME = os.environ.get("PYTORCH_JIT_TIME", False)                    

_JIT_DISABLE = os.environ.get("PYTORCH_JIT_DISABLE", False)

_JIT_STATS = os.environ.get("PYTORCH_JIT_STATS", False)





@contextlib.contextmanager

def _time(trace_name, name, time=True):

    if (not _JIT_TIME and not time) or not torch.cuda.is_available():

        yield

        return

    stream = torch.cuda.current_stream()

    start = torch.cuda.Event(enable_timing=True)

    end = torch.cuda.Event(enable_timing=True)

    stream.record_event(start)

    try:

        yield

    finally:

        stream.record_event(end)

        end.synchronize()

        print(f"{trace_name} {name} time: {start.elapsed_time(end)} ms")





def verify(model, args, loss_fn=torch.sum, devices=None):

    

                                                                         

                                                                                

                        



                                                                   

                   

    if not isinstance(model, torch._C.CompiledFunction):                              

        raise TypeError(

            "Cannot verify an uncompiled module.  Add @torch.jit.compile to compile it"

        )

    is_module = isinstance(model, Module)



    if not isinstance(args, tuple):

        args = (args,)



    if is_module:

        saved_state = copy.deepcopy(model.state_dict())



    def run_fwd_bwd(args, force_trace=False, assert_compiled=False):

        params = list(model.parameters()) if is_module else []

        in_vars, _ = _flatten((args, params))

                                                                              

        compiled_fn = model

        if force_trace:

            compiled_fn.clear_cache()

        if assert_compiled:

            hits = compiled_fn.hits

        out = model(*args)

        if assert_compiled and compiled_fn.hits == hits:                                    

            raise RuntimeError("failed to use the compiled function")

        if not isinstance(out, tuple):

            out = (out,)

        if loss_fn == torch.sum and len(out) != 1:

            raise ValueError(

                f"Model returns {len(out)} outputs, but default loss function "

                "(torch.sum) can only handle a single output"

            )

        out_vars, _ = _flatten(out)

        saved_outs = [

            v.detach().clone(memory_format=torch.preserve_format) for v in out_vars

        ]

        loss = loss_fn(*out)

        grads = torch.autograd.grad([loss], in_vars)

                                                                           

        saved_grads = [

            v.detach().clone(memory_format=torch.preserve_format) for v in grads

        ]

        return (saved_outs, saved_grads)



    with torch.random.fork_rng(devices, _caller="torch.jit.verify"):

        uncompiled_outs, uncompiled_grads = run_fwd_bwd(args, force_trace=True)

        assert model.has_trace_for(*args)



    if is_module:

        model.load_state_dict(saved_state)                                    

    compiled_outs, compiled_grads = run_fwd_bwd(args, assert_compiled=True)



    _verify_equal(uncompiled_outs, compiled_outs)

    _verify_equal(uncompiled_grads, compiled_grads)





def _verify_equal(xs, ys):

    for x, y in zip(xs, ys):

        if x.sub(y).abs().max() > 1e-6:

            raise RuntimeError("JIT and real computation mismatch")





def indent(s):

    return "\n".join(["\t" + line for line in s.splitlines()])





class TracingCheckError(Exception):

    def __init__(self, graph_diff_error, tensor_compare_error, extra_msg=None):

        self.message = "Tracing failed sanity checks!\n"

        if extra_msg is not None:

            self.message += extra_msg + "\n"

        if graph_diff_error is not None:

            self.message += "ERROR: Graphs differed across invocations!\n"

            self.message += indent(graph_diff_error) + "\n"

        if tensor_compare_error is not None:

            self.message += (

                "ERROR: Tensor-valued Constant nodes differed in value "

                "across invocations. This often indicates that the tracer has"

                " encountered untraceable code.\n"

            )

            self.message += indent(tensor_compare_error) + "\n"

        super().__init__(self.message)





                                                                          

@torch.no_grad()

def _check_trace(

    check_inputs,

    func,

    traced_func,

    check_tolerance,

    strict,

    force_outplace,

    is_trace_module,

    _module_class,

    example_inputs_is_kwarg=False,

):

                                                                            

    for inputs in check_inputs:

        if isinstance(inputs, torch.Tensor):

            inputs = (inputs,)



        if is_trace_module:

            copied_dict = {}

            for name, data in inputs.items():

                copied_dict[name] = _clone_inputs(data)

            check_mod = torch.jit.trace_module(

                getattr(func, "__self__", func),

                copied_dict,

                check_trace=False,

                strict=strict,

                _force_outplace=force_outplace,

                _module_class=_module_class,

                _compilation_unit=torch._C.CompilationUnit(),

                example_inputs_is_kwarg=example_inputs_is_kwarg,

                _store_inputs=False,

            )

            check_mod_func = check_mod._c._get_method(traced_func.name)

            inputs = inputs[traced_func.name]

            if (

                isinstance(inputs, (torch.Tensor))

                or isinstance(inputs, dict)

                and not example_inputs_is_kwarg

            ):

                inputs = (inputs,)

        else:

            if example_inputs_is_kwarg:

                check_mod = torch.jit.trace(

                    func,

                    check_trace=False,

                    strict=strict,

                    _force_outplace=force_outplace,

                    _module_class=_module_class,

                    example_kwarg_inputs=_clone_inputs(inputs),

                    _store_inputs=False,

                )

            else:

                check_mod = torch.jit.trace(

                    func,

                    _clone_inputs(inputs),

                    check_trace=False,

                    strict=strict,

                    _force_outplace=force_outplace,

                    _module_class=_module_class,

                    _store_inputs=False,

                )

            check_mod_func = check_mod



        def graph_diagnostic_info():

            mod_canonicalized = torch._C._jit_pass_canonicalize(traced_func.graph)

            torch._C._jit_pass_inline(mod_canonicalized)

            torch._C._jit_pass_erase_shape_information(mod_canonicalized)

            mod_str = str(mod_canonicalized)

            mod_str = re.sub(r"___torch_mangle_[0-9]+\.", "", mod_str)

            check_canonicalized = torch._C._jit_pass_canonicalize(check_mod_func.graph)

            torch._C._jit_pass_inline(check_canonicalized)

            torch._C._jit_pass_erase_shape_information(check_canonicalized)

            check_str = str(check_canonicalized)

            check_str = re.sub(r"___torch_mangle_[0-9]+\.", "", check_str)



            graph_diff_errors = None

            if mod_str != check_str:

                import difflib



                graph_diff = difflib.ndiff(

                    mod_str.splitlines(True), check_str.splitlines(True)

                )

                graph_diff_errors = "Graph diff:\n" + indent("".join(graph_diff)) + "\n"



                for n_mod, n_check in zip(

                    mod_canonicalized.nodes(), check_canonicalized.nodes()

                ):

                    if str(n_mod) != str(n_check):

                        graph_diff_errors += "First diverging operator:\n"

                        node_diff = difflib.ndiff(

                            str(n_mod).splitlines(True), str(n_check).splitlines(True)

                        )

                        source_printout = (

                            "Node diff:\n" + indent("".join(node_diff)) + "\n"

                        )

                        mod_stack = n_mod.sourceRange()

                        if mod_stack:

                            source_printout += (

                                "Trace source location:\n" + indent(mod_stack) + "\n"

                            )

                        check_stack = n_check.sourceRange()

                        if check_stack:

                            source_printout += (

                                "Check source location:\n" + indent(check_stack) + "\n"

                            )

                        graph_diff_errors += source_printout



                        break                                                                 



            tensor_compare_errors = None

                                                

            for n_mod, n_check in zip(

                mod_canonicalized.nodes(), check_canonicalized.nodes()

            ):

                if n_mod.kind() != n_check.kind():

                    break                                



                if n_mod.kind() == "prim::Constant" and not (

                    n_mod.mustBeNone() or n_check.mustBeNone()

                ):

                    if not n_mod.hasAttribute("value"):

                        continue

                    if n_mod.kindOf("value") != "t" or n_check.kindOf("value") != "t":

                        continue



                    mod_tensor_val = n_mod.t("value")

                    check_tensor_val = n_check.t("value")



                    try:

                        torch.testing.assert_close(

                            mod_tensor_val, check_tensor_val, equal_nan=True

                        )

                    except (RuntimeError, AssertionError) as e:

                        if tensor_compare_errors is None:

                            tensor_compare_errors = ""

                        tensor_compare_errors += "Node:\n" + indent(str(n_mod)) + "\n"

                        compare_stack = n_mod.sourceRange()

                        if compare_stack:

                            tensor_compare_errors += (

                                "Source Location:\n" + indent(compare_stack) + "\n"

                            )

                        tensor_compare_errors += "Comparison exception: " + indent(

                            str(e)

                        )



                        break                                                



            return graph_diff_errors, tensor_compare_errors



        def wrap_retval(x):

            return x if isinstance(x, tuple) else (x,)



        def run_mod_and_filter_tensor_outputs(mod, inputs, running_what):

            try:

                if isinstance(inputs, dict) and example_inputs_is_kwarg:

                    outs = wrap_retval(mod(**inputs))

                else:

                    outs = wrap_retval(mod(*_clone_inputs(inputs)))

                outs = [out for out in outs if isinstance(out, torch.Tensor)]

                return outs

            except Exception as e:

                graph_diff_errors, tensor_compare_errors = graph_diagnostic_info()

                msg = f"encountered an exception while running the {running_what} with test inputs.\nException:\n{indent(str(e))}"

                raise TracingCheckError(

                    graph_diff_errors,

                    tensor_compare_errors,

                    extra_msg=msg,

                ) from e



        has_warned = [False]



        def maybe_warn_nondeterministic():

            if has_warned[0]:

                return

            has_warned[0] = True

            nondeterm_ops = [

                op for op in traced_func.graph.nodes() if op.isNondeterministic()

            ]

            if len(nondeterm_ops) > 0:

                nondeterministic_ops_warning = "Trace had nondeterministic nodes. "

                nondeterministic_ops_warning += (

                    "Did you forget call .eval() on your model? Nodes:\n"

                )

                nondeterministic_ops_warning += "\n".join(

                    [indent(str(op)) for op in nondeterm_ops][:20]

                )

                nondeterministic_ops_warning += (

                    "\nThis may cause errors in trace checking. To disable trace checking,"

                    " pass check_trace=False to torch.jit.trace()"

                )

                warnings.warn(

                    nondeterministic_ops_warning, category=TracerWarning, stacklevel=5

                )



        def compare_outputs(original, reference, match_what):

            all_ok = True

            for i, (orig, ref) in enumerate(zip(original, reference)):

                try:

                    if orig.is_quantized:

                        orig = orig.dequantize()

                    if ref.is_quantized:

                        ref = ref.dequantize()

                    if orig.is_mkldnn:

                        orig = orig.to_dense()

                    if ref.is_mkldnn:

                        ref = ref.to_dense()

                    if ref.is_complex() or orig.is_complex():

                        torch.testing.assert_close(

                            orig.to(torch.cdouble),

                            ref.to(torch.cdouble),

                            rtol=check_tolerance,

                            atol=default_tolerances(orig, ref)[1],

                            equal_nan=True,

                        )

                    else:

                        if orig.is_mps or ref.is_mps:

                            torch.testing.assert_close(

                                orig.float(),

                                ref.float(),

                                rtol=check_tolerance,

                                atol=default_tolerances(orig, ref)[1],

                                equal_nan=True,

                            )

                        elif getattr(orig, "is_nested", None) or getattr(

                            ref, "is_nested", None

                        ):

                            assert getattr(orig, "is_nested", None) == getattr(

                                ref, "is_nested", None

                            )

                            for t_orig, t_ref in zip(orig.unbind(), ref.unbind()):

                                torch.testing.assert_close(

                                    t_orig.double(),

                                    t_ref.double(),

                                    rtol=check_tolerance,

                                    atol=default_tolerances(t_orig, t_ref)[1],

                                    equal_nan=True,

                                )

                        else:

                            torch.testing.assert_close(

                                orig.double(),

                                ref.double(),

                                rtol=check_tolerance,

                                atol=default_tolerances(orig, ref)[1],

                                equal_nan=True,

                            )

                except AssertionError as e:

                    maybe_warn_nondeterministic()

                    warnings.warn(

                        "Output nr "

                        + str(i + 1)

                        + ". of the traced function does not match "

                        "the corresponding output of the "

                        + match_what

                        + ". Detailed error:\n"

                        + str(e),

                        category=TracerWarning,

                        stacklevel=4,

                    )

                    all_ok = False



            return all_ok



        traced_outs = run_mod_and_filter_tensor_outputs(traced_func, inputs, "trace")

        fn_outs = run_mod_and_filter_tensor_outputs(func, inputs, "Python function")

        if compare_outputs(traced_outs, fn_outs, "Python function"):

            check_outs = run_mod_and_filter_tensor_outputs(

                check_mod_func, inputs, "repeated trace"

            )

            compare_outputs(traced_outs, check_outs, "repeated trace")



        diag_info = graph_diagnostic_info()

        if any(info is not None for info in diag_info):

            raise TracingCheckError(*diag_info)





class TracerWarning(Warning):

    @staticmethod

    def ignore_lib_warnings():

                                                                                                              

        warnings.filterwarnings(

            "ignore", category=TracerWarning, module="torch.(?!jit)"

        )

        warnings.filterwarnings("ignore", "torch::jit::fuser::cuda")





                                                                                     

                                 

TracerWarning.ignore_lib_warnings()

torch._C._tracer_warn_use_python()





def make_tuple(example_inputs):

    if isinstance(example_inputs, (torch.Tensor, dict)):

        return (example_inputs,)

                                                                            

    if not isinstance(example_inputs, tuple):

        return tuple(example_inputs)

    return example_inputs





def make_module(mod, _module_class, _compilation_unit):

    if isinstance(mod, ScriptModule):

        return mod

    elif torch._jit_internal.module_has_exports(mod):

        infer_methods_stubs_fn = torch.jit._recursive.make_stubs_from_exported_methods

        return torch.jit._recursive.create_script_module(

            mod, infer_methods_stubs_fn, share_types=False, is_tracing=True

        )

    else:

        if _module_class is None:

            _module_class = TopLevelTracedModule

        return _module_class(mod, _compilation_unit=_compilation_unit)





def wrap_check_inputs(check_inputs):

    if check_inputs is None:

        return None



    return [{"forward": c} for c in check_inputs]





def analyze_ts_result_with_export_result(export, trace):

    import torch.utils._pytree as pytree



    flat_export = pytree.tree_leaves(export)

    flat_trace = pytree.tree_leaves(trace)



    for orig, loaded in zip(flat_export, flat_trace):

        if orig.layout != loaded.layout:

            return False

                                                    

        if orig.layout == torch._mkldnn:                              

            return True

        if type(orig) != type(loaded):

            return False



        if isinstance(orig, torch._subclasses.FakeTensor):

                                  

            return True

        elif isinstance(orig, torch.Tensor):

            if orig.dtype != loaded.dtype:

                return False

            if not torch.allclose(orig, loaded):

                return False

        else:

            if orig != loaded:

                return False

    return True





def _trace_impl(

    func,

    example_inputs=None,

    optimize=None,

    check_trace=True,

    check_inputs=None,

    check_tolerance=1e-5,

    strict=True,

    _force_outplace=False,

    _module_class=None,

    _compilation_unit=_python_cu,

    example_kwarg_inputs=None,

    _store_inputs=True,

):

    if isinstance(func, torch.jit.ScriptModule):

                                                                                                     

                                   

        warnings.warn(

            "The input to trace is already a ScriptModule, tracing it is a no-op. Returning the object as is."

        )

        return func



    if isinstance(func, torch.nn.Module):

        if example_inputs is None:

            if isinstance(example_kwarg_inputs, dict):

                example_inputs = example_kwarg_inputs

            else:

                raise RuntimeError("example_kwarg_inputs should be a dict")

        return trace_module(

            func,

            {"forward": example_inputs},

            None,

            check_trace,

            wrap_check_inputs(check_inputs),

            check_tolerance,

            strict,

            _force_outplace,

            _module_class,

            example_inputs_is_kwarg=isinstance(example_kwarg_inputs, dict),

            _store_inputs=_store_inputs,

        )

    if (

        hasattr(func, "__self__")

        and isinstance(func.__self__, torch.nn.Module)

        and func.__name__ == "forward"

    ):

        if example_inputs is None:

            if isinstance(example_kwarg_inputs, dict):

                example_inputs = example_kwarg_inputs

            else:

                raise RuntimeError("example_kwarg_inputs should be a dict")

        return trace_module(

            func.__self__,

            {"forward": example_inputs},

            None,

            check_trace,

            wrap_check_inputs(check_inputs),

            check_tolerance,

            strict,

            _force_outplace,

            _module_class,

            example_inputs_is_kwarg=isinstance(example_kwarg_inputs, dict),

            _store_inputs=_store_inputs,

        )



                                                             

    if (

        isinstance(example_inputs, (torch.Tensor, dict))

        and example_kwarg_inputs is None

    ):

        example_inputs = (example_inputs,)

                                                                            

    elif example_kwarg_inputs is None and not isinstance(example_inputs, tuple):

        example_inputs = tuple(example_inputs)



    var_lookup_fn = _create_interpreter_name_lookup_fn(0)



    if hasattr(func, "__self__") and isinstance(func.__self__, torch.nn.Module):

        raise AttributeError(

            "trace doesn't support compiling individual module's functions.\n"

            "Please use trace_module"

        )



    name = _qualified_name(func)

    if isinstance(example_kwarg_inputs, dict):

        example_inputs = example_kwarg_inputs

        traced = torch._C._create_function_from_trace_with_dict(

            name,

            func,

            example_kwarg_inputs,

            var_lookup_fn,

            strict,

            _force_outplace,

            get_callable_argument_names(func),

        )

    else:

        traced = torch._C._create_function_from_trace(

            name,

            func,

            example_inputs,

            var_lookup_fn,

            strict,

            _force_outplace,

            get_callable_argument_names(func),

        )



                                                                           

    if check_trace:

        if check_inputs is not None:

            _check_trace(

                check_inputs,

                func,

                traced,

                check_tolerance,

                strict,

                _force_outplace,

                False,

                _module_class,

                example_inputs_is_kwarg=isinstance(example_kwarg_inputs, dict),

            )

        else:

            _check_trace(

                [example_inputs],

                func,

                traced,

                check_tolerance,

                strict,

                _force_outplace,

                False,

                _module_class,

                example_inputs_is_kwarg=isinstance(example_kwarg_inputs, dict),

            )



                                     

    traced._torchdynamo_inline = func                              

    return traced





class _ExportType(str, Enum):

    DIRECT_EXPORT = "DIRECT_EXPORT"

    TRACE_AND_EXPORT = "TRACE_AND_EXPORT"

    SOURCE_TO_SOURCE = "SOURCE_TO_SOURCE"



    def __str__(self) -> str:

        return self.value





class _ExportOutcome(str, Enum):

    SUCCESS = "SUCCESS"

    FAILED_TO_EXPORT = "FAILED_TO_EXPORT"

    FAILED_TO_RUN = "FAILED_TO_RUN"

    ACCURACY_ERROR = "ACCURACY_ERROR"



    def __str__(self) -> str:

        return self.value





def trace(

    func,

    example_inputs=None,

    optimize=None,

    check_trace=True,

    check_inputs=None,

    check_tolerance=1e-5,

    strict=True,

    _force_outplace=False,

    _module_class=None,

    _compilation_unit=_python_cu,

    example_kwarg_inputs=None,

    _store_inputs=True,

):

    

    if not _enabled:

        return func

    if optimize is not None:

        warnings.warn(

            "`optimize` is deprecated and has no effect. "

            "Use `with torch.jit.optimized_execution()` instead",

            FutureWarning,

            stacklevel=2,

        )



    from torch._utils_internal import log_torchscript_usage



    traced_func = _trace_impl(

        func,

        example_inputs,

        optimize,

        check_trace,

        check_inputs,

        check_tolerance,

        strict,

        _force_outplace,

        _module_class,

        _compilation_unit,

        example_kwarg_inputs,

        _store_inputs,

    )

    log_torchscript_usage("trace", model_id=_get_model_id(traced_func))

    return traced_func





_trace_module_map: Optional[dict[Any, Any]] = None





def trace_module(

    mod,

    inputs,

    optimize=None,

    check_trace=True,

    check_inputs=None,

    check_tolerance=1e-5,

    strict=True,

    _force_outplace=False,

    _module_class=None,

    _compilation_unit=_python_cu,

    example_inputs_is_kwarg=False,

    _store_inputs=True,

):

    

    if not _enabled:

        return mod

    if optimize is not None:

        warnings.warn(

            "`optimize` is deprecated and has no effect. "

            "Use `with torch.jit.optimized_execution()` instead",

            FutureWarning,

            stacklevel=2,

        )



    var_lookup_fn = _create_interpreter_name_lookup_fn(0)



    if not isinstance(mod, torch.nn.Module):

        raise AttributeError("expected torch.nn.Module as the first argument")



    if not isinstance(inputs, dict):

        raise AttributeError("expected a dictionary of (method_name, input) pairs")



    old_module_map = torch.jit._trace._trace_module_map

    try:

        trace_module_map: dict[Any, Any] = {}



        def register_submods(mod, prefix):

            for name, child in mod.named_children():

                submod_qualname = prefix + "." + name

                trace_module_map[child] = submod_qualname

                register_submods(child, submod_qualname)



        trace_module_map["__module"] = mod

        torch.jit._trace._trace_module_map = trace_module_map

        register_submods(mod, "__module")



        module = make_module(mod, _module_class, _compilation_unit)



        for method_name, example_inputs in inputs.items():

            if method_name == "forward":

                                                                      

                                                                               

                                                                     

                func = mod

                forward_method = getattr(mod, method_name)

                argument_names = get_callable_argument_names(forward_method)

            else:

                func = getattr(mod, method_name)

                argument_names = get_callable_argument_names(func)



            if isinstance(example_inputs, dict) and example_inputs_is_kwarg:

                                                                                                                           

                for key in example_inputs:

                    if key not in argument_names:

                        valid_arguments = "[" + ",".join(argument_names) + "]"

                        raise NameError(

                            f"""'{key}' is not in forward() method's arguments,
                         valid arguments name are {valid_arguments}"""

                        )

                module._c._create_method_from_trace_with_dict(

                    method_name,

                    func,

                    example_inputs,

                    var_lookup_fn,

                    strict,

                    _force_outplace,

                    argument_names,

                    _store_inputs,

                )

            else:

                example_inputs = make_tuple(example_inputs)

                module._c._create_method_from_trace(

                    method_name,

                    func,

                    example_inputs,

                    var_lookup_fn,

                    strict,

                    _force_outplace,

                    argument_names,

                    _store_inputs,

                )



            check_trace_method = module._c._get_method(method_name)



                                                                                   

            if check_trace:

                if check_inputs is not None:

                    _check_trace(

                        check_inputs,

                        func,

                        check_trace_method,

                        check_tolerance,

                        strict,

                        _force_outplace,

                        True,

                        _module_class,

                        example_inputs_is_kwarg=example_inputs_is_kwarg,

                    )

                else:

                    _check_trace(

                        [inputs],

                        func,

                        check_trace_method,

                        check_tolerance,

                        strict,

                        _force_outplace,

                        True,

                        _module_class,

                        example_inputs_is_kwarg=example_inputs_is_kwarg,

                    )

    finally:

        torch.jit._trace._trace_module_map = old_module_map



    return module





def is_tracing():

    

    if is_scripting():

        return False

    return torch._C._is_tracing()





class TracedModule(ScriptModule):

    _disable_script_meta = True



    def __init__(self, orig, id_set=None, _compilation_unit=None):

                                                     

        super().__init__()

        assert isinstance(orig, torch.nn.Module)



                                                           

                                                                                            

        id_set = set()



                                                                                           

                                                                                                

                                                                                               

                                                  

        class QualnameWrapper(torch.nn.Module):

            pass



        QualnameWrapper._jit_override_qualname = torch._jit_internal._qualified_name(                              

            type(orig)

        )



        tmp_module = QualnameWrapper()



        def check_unique(param):

            if param in id_set:

                raise ValueError(

                    "TracedModules don't support parameter sharing between modules"

                )

            id_set.add(param)



        tmp_module.training = orig.training



        for name, param in orig._parameters.items():

            if param is not None:

                tmp_module._parameters[name] = param

                check_unique(param)

        for name, buf in orig._buffers.items():

            if buf is not None:

                tmp_module._buffers[name] = buf

                check_unique(buf)

        for name, val in orig.__dict__.items():

            if (

                torch._C._jit_is_script_object(val)

                and name not in orig._parameters

                and name not in orig._buffers

            ):

                setattr(tmp_module, name, val)



        if orig._backward_hooks:

            raise ValueError(

                "Modules that have backward hooks assigned can't be compiled: "

                + str(orig)

            )



        for name, submodule in orig._modules.items():

            if submodule is None:

                continue

            tmp_module._modules[name] = make_module(

                submodule, TracedModule, _compilation_unit=None

            )



        script_module = torch.jit._recursive.create_script_module(

            tmp_module, lambda module: (), share_types=False, is_tracing=True

        )



        self.__dict__["_name"] = type(orig).__name__

        self.__dict__["_actual_script_module"] = script_module

        for name in ("_parameters", "_buffers", "_modules", "training"):

            delattr(self, name)



    def forward(self, *args, **kwargs):

        raise RuntimeError("Trace submodules cannot be called.")



    def __getattr__(self, attr):

        if "_actual_script_module" not in self.__dict__:

            return super().__getattr__(attr)

        return getattr(self._actual_script_module, attr)



    def __setattr__(self, attr, value):

        if "_actual_script_module" not in self.__dict__:

            return super().__setattr__(attr, value)

        setattr(self._actual_script_module, attr, value)



    def _get_name(self):

        return self._name



    def extra_repr(self):

        return f"original_name={self._name}"





class TopLevelTracedModule(TracedModule):

    forward: Callable[..., Any] = _CachedForward()                            



    def _reconstruct(self, cpp_module):

        

        self.__dict__["_actual_script_module"]._reconstruct(cpp_module)





def _script_if_tracing(fn: Callable[P, R]) -> Callable[P, R]:

    @functools.wraps(fn)

    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:

        if not is_tracing():

                                            

            return fn(*args, **kwargs)



        compiled_fn: Callable[P, R] = script(wrapper.__original_fn)                              

        return compiled_fn(*args, **kwargs)



    wrapper.__original_fn = fn                              

    wrapper.__script_if_tracing_wrapper = True                              



    return wrapper





def _get_trace_graph(

    f,

    args=(),

    kwargs=None,

    strict=True,

    _force_outplace=False,

    return_inputs=False,

    _return_inputs_states=False,

):

    

    if kwargs is None:

        kwargs = {}

    if not isinstance(args, tuple):

        args = (args,)

    outs = ONNXTracedModule(

        f, strict, _force_outplace, return_inputs, _return_inputs_states

    )(*args, **kwargs)

    return outs

