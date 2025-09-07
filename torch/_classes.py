import types

from typing import Any



import torch._C





class _ClassNamespace(types.ModuleType):

    def __init__(self, name: str) -> None:

        super().__init__("torch.classes" + name)

        self.name = name



    def __getattr__(self, attr: str) -> Any:

        proxy = torch._C._get_custom_class_python_wrapper(self.name, attr)

        if proxy is None:

            raise RuntimeError(f"Class {self.name}.{attr} not registered!")

        return proxy





class _Classes(types.ModuleType):

    __file__ = "_classes.py"



    def __init__(self) -> None:

        super().__init__("torch.classes")



    def __getattr__(self, name: str) -> _ClassNamespace:

        namespace = _ClassNamespace(name)

        setattr(self, name, namespace)

        return namespace



    @property

    def loaded_libraries(self) -> Any:

        return torch.ops.loaded_libraries



    def load_library(self, path: str) -> None:

        

        torch.ops.load_library(path)





                         

classes = _Classes()

