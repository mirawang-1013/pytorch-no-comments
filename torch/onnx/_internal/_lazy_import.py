



from __future__ import annotations



import importlib

from typing import Any, TYPE_CHECKING





class _LazyModule:

    



    def __init__(self, module_name: str) -> None:

        self._name = module_name

        self._module: Any = None



    def __repr__(self) -> str:

        return f"<lazy module '{self._name}'>"



    def __getattr__(self, attr: str) -> object:

        if self._module is None:

            self._module = importlib.import_module(".", self._name)

        return getattr(self._module, attr)





                                                                                         

                                                                                           

                        

                                         

if TYPE_CHECKING:

    import onnx

    import onnx_ir                                

    import onnxscript

    import onnxscript._framework_apis.torch_2_9 as onnxscript_apis



    onnxscript_ir = onnx_ir



else:

    onnx = _LazyModule("onnx")

    onnxscript = _LazyModule("onnxscript")

    onnxscript_ir = _LazyModule("onnx_ir")

    onnxscript_apis = _LazyModule("onnxscript._framework_apis.torch_2_9")

