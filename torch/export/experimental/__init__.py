import copy

import dataclasses

import functools

import os

import types

import typing

import typing_extensions

import zipfile

from pathlib import Path



import torch

from torch.export.experimental._utils import _get_main_cpp_file, _get_make_file

from torch.export.exported_program import _decompose_exported_program





_InputT = typing_extensions.ParamSpec("_InputT")

_RetT = typing.TypeVar("_RetT")





__all__ = []                               





def _copy_graph_module_and_signature(

    ep: torch.export.ExportedProgram,

) -> tuple[torch.fx.GraphModule, torch.export.graph_signature.ExportGraphSignature]:

                                                                                                     

                                                                    

                                                                                                             

                                                                          

    gm = copy.deepcopy(ep.graph_module)

    new_graph_signature = copy.deepcopy(ep.graph_signature)



                                        

    for old_gm, new_gm in zip(ep.graph_module.modules(), gm.modules()):                            

        old_phs = [node for node in old_gm.graph.nodes if node.op == "placeholder"]

        new_phs = [node for node in new_gm.graph.nodes if node.op == "placeholder"]

                                   

        assert len(old_phs) == len(new_phs)

        for old_node, new_node in zip(old_phs, new_phs):

            new_node.name = old_node.name



    return gm, new_graph_signature





def _remove_detach_pass(

    gm: torch.fx.GraphModule, sig: torch.export.graph_signature.ExportGraphSignature

) -> None:

    with gm._set_replace_hook(sig.get_replace_hook()):

        for node in list(reversed(gm.graph.nodes)):

            if node.op != "call_function":

                continue

            if (

                node.target == torch.ops.aten.detach.default

                and len(node.users) == 1

                and next(iter(node.users)).target == torch.ops.aten.detach.default

            ):

                next(iter(node.users)).replace_all_uses_with(node)



    gm.graph.eliminate_dead_code()

    gm.recompile()





def _export_forward_backward(

    ep: torch.export.ExportedProgram, joint_loss_index: int = 0

) -> torch.export.ExportedProgram:

    

    from torch._decomp import core_aten_decompositions



    ep = _decompose_exported_program(

        ep,

        cia_to_decomp={},

        python_decomp_table=core_aten_decompositions(),

        joint_loss_index=joint_loss_index,

                                                                                  

                                                                              

                                        

        decompose_custom_triton_ops=False,

    )

    gm, new_graph_signature = _copy_graph_module_and_signature(ep)

    _remove_detach_pass(gm, new_graph_signature)



    return ep._update(gm, new_graph_signature)





def _sticky_export(

    forward_func: typing.Callable[_InputT, _RetT],

    dynamic_shapes_callback: typing.Optional[

        typing.Callable[

            _InputT,

            typing.Union[

                list[typing.Any], dict[str, typing.Any], tuple[typing.Any, ...]

            ],

        ]

    ] = None,

) -> typing.Callable[_InputT, _RetT]:

    

    model = forward_func.__self__                              

    original_forward = forward_func.__func__                              



    @functools.wraps(forward_func)

    def wrapper(*args: _InputT.args, **kwargs: _InputT.kwargs) -> _RetT:

                                                          

        model.forward = types.MethodType(original_forward, model)



        dynamic_shapes_spec = None

        if dynamic_shapes_callback:

            dynamic_shapes_spec = dynamic_shapes_callback(*args, **kwargs)



        try:

            exported = torch.export.export(

                model,

                args,

                kwargs,

                dynamic_shapes=dynamic_shapes_spec,

            ).module()

            wrapper._exported_artifact = exported                              

        finally:

                                              

            model.forward = wrapper



        return exported(*args, **kwargs)



    return wrapper





@dataclasses.dataclass

class _ExportMethod:

    overloads: dict[str, torch.export.ExportedProgram]

    fallbacks: list[torch.export.ExportedProgram]





class _ExportPackage:

    



    def __init__(self) -> None:

        self.methods: dict[str, _ExportMethod] = {}



    def _exporter(

        self,

        method: str,

        fn: typing.Callable[_InputT, _RetT],

        *,

        fallback: str = "once",

    ) -> typing.Callable[_InputT, _RetT]:

        



        fallbacks: list[torch.export.ExportedProgram] = []

        specs: dict[str, typing.Callable[_InputT, typing.Any]] = {}

        overloads: dict[str, torch.export.ExportedProgram] = {}

        self.methods[method] = _ExportMethod(fallbacks=fallbacks, overloads=overloads)



        @functools.wraps(fn)

        def _exporter_context(*args, **kwargs):                                

            import torch.export._wrapper_utils



            model: torch.nn.Module

            if not isinstance(fn, torch.nn.Module):

                model = torch.export._wrapper_utils._WrapperModule(fn)

            else:

                model = fn



            for k, v in specs.items():

                try:

                    if isinstance(fn, torch.nn.Module):

                        dynamic_shapes = v(fn, *args, **kwargs)                          

                    else:

                        dynamic_shapes = v(*args, **kwargs)

                except AssertionError:

                    continue

                if k not in overloads:

                    ep = torch.export.export(

                        model, args, kwargs, dynamic_shapes=dynamic_shapes

                    )

                    overloads[k] = ep

                ep = overloads[k]

                return ep.module()(*args, **kwargs)



            if fallback == "error":

                raise RuntimeError(

                    f"Exporter: Cannot export fallback {fn} when fallback policy is set to 'error',"

                    + "please specify an overload or adjust the fallback policy."

                )

            elif fallback == "once":

                if len(fallbacks) > 0:

                    raise RuntimeError(

                        f"Exporter: Cannot export {fn} more than once, "

                        + "please specify an overload or adjust the fallback policy."

                    )

            else:

                raise RuntimeError(f"Unknown fallback policy: {fallback}")

            ep = torch.export.export(model, args, kwargs)



            fallbacks.append(ep)

            return ep.module()(*args, **kwargs)



        if isinstance(fn, torch.nn.Module):

            _exporter_context = torch._dynamo.eval_frame.OptimizedModule(                                         

                fn,

                lambda _: _exporter_context,                          

            )



        def _define_overload(

            overload: str, spec: typing.Callable[_InputT, typing.Any]

        ) -> typing.Any:

            assert overload not in specs

            assert callable(spec)

            assert overload.isidentifier()

            specs[overload] = spec

            return _exporter_context



        assert not hasattr(fn, "_define_overload")

        _exporter_context._define_overload = _define_overload                              



        return _exporter_context



    @property

    def _method_overloads(

        self,

    ) -> typing.Iterator[tuple[str, torch.export.ExportedProgram]]:

        for method, method_data in self.methods.items():

            for overload, ep in method_data.overloads.items():

                yield f"{method}:{overload}", ep



    def _compiled_and_package(

        self,

        f: torch.types.FileLike,

        standalone: bool = False,

        package_example_inputs: bool = False,

    ) -> None:

        options: dict[str, typing.Any] = {

            "aot_inductor.package": True,

            "aot_inductor.package_cpp_only": True,

            "always_keep_tensor_constants": True,

                                                                                                

            "aot_inductor.package_constants_in_so": standalone,

            "aot_inductor.compile_standalone": standalone,

        }

        aoti_files_map = {}

        model_names = []

        for name, ep in self._method_overloads:

            name = name.replace(":", "__")

            model_names.append(name)

            options["aot_inductor.model_name_for_generated_files"] = name

            aoti_files = torch._inductor.aot_compile(

                ep.module(),                          

                ep.example_inputs[0],

                kwargs=ep.example_inputs[1],

                options=options,

            )

            aoti_files_map[name] = aoti_files



        from torch._inductor.package import package



        pt2_path = package.package_aoti(

            f,

            aoti_files_map,                          

        )



        if not standalone:

            return



        assert isinstance(pt2_path, str)

        base_directory = os.path.dirname(pt2_path)

        package_name = os.path.basename(pt2_path)[:-4]

        with (

            zipfile.ZipFile(pt2_path, "r") as zip_ref,

        ):

            zip_ref.extractall(base_directory)



        example_inputs_map: typing.Optional[dict[str, int]] = (

            {} if package_example_inputs else None

        )

        use_cuda = False

        for name, ep in self._method_overloads:

            name = name.replace(":", "__")

                                    

                                                                                                 

            if not ep.example_inputs:

                continue

            for inp in ep.example_inputs[0]:

                if isinstance(inp, torch.Tensor) and inp.device.type == "cuda":

                                                                    

                    use_cuda = True

            if package_example_inputs:

                assert example_inputs_map is not None

                example_inputs_map[name] = len(ep.example_inputs[0])

                for i, t in enumerate(ep.example_inputs[0]):

                    path = Path(base_directory) / f"{name}_input_{i}.pt"

                    torch.save(t, path)



        cmake_file_str = _get_make_file(package_name, model_names, use_cuda)



        with open(Path(base_directory) / "CMakeLists.txt", "w") as file:

            file.write(cmake_file_str)



        main_file_str = _get_main_cpp_file(

            package_name, model_names, use_cuda, example_inputs_map

        )

        with open(Path(base_directory) / "main.cpp", "w") as file:

            file.write(main_file_str)

