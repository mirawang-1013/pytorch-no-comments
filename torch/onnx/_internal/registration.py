                          

"""Module for handling symbolic function registration."""



import warnings

from collections.abc import Collection, Sequence

from typing import Callable, Generic, Optional, TypeVar, Union

from typing_extensions import ParamSpec



from torch.onnx import _constants, errors





OpsetVersion = int





def _dispatch_opset_version(

    target: OpsetVersion, registered_opsets: Collection[OpsetVersion]

) -> Optional[OpsetVersion]:

    

    if not registered_opsets:

        return None



    descending_registered_versions = sorted(registered_opsets, reverse=True)

                                                                                  

                        



    if target >= _constants.ONNX_BASE_OPSET:

                                                                                          

                                                                                         

                                                     

        for version in descending_registered_versions:

            if version <= target:

                return version

        return None



                                                                                   

                                                      

    for version in reversed(descending_registered_versions):

                                                        

        if target <= version <= _constants.ONNX_BASE_OPSET:

            return version



    return None





_K = TypeVar("_K")

_V = TypeVar("_V")

_R = TypeVar("_R")

_P = ParamSpec("_P")





class OverrideDict(Collection[_K], Generic[_K, _V]):

    



    def __init__(self) -> None:

        self._base: dict[_K, _V] = {}

        self._overrides: dict[_K, _V] = {}

        self._merged: dict[_K, _V] = {}



    def set_base(self, key: _K, value: _V) -> None:

        self._base[key] = value

        if key not in self._overrides:

            self._merged[key] = value



    def in_base(self, key: _K) -> bool:

        

        return key in self._base



    def override(self, key: _K, value: _V) -> None:

        

        self._overrides[key] = value

        self._merged[key] = value



    def remove_override(self, key: _K) -> None:

        

        self._overrides.pop(key, None)                          

        self._merged.pop(key, None)                          

        if key in self._base:

            self._merged[key] = self._base[key]



    def overridden(self, key: _K) -> bool:

        

        return key in self._overrides



    def __getitem__(self, key: _K) -> _V:

        return self._merged[key]



    def get(self, key: _K, default: Optional[_V] = None):

        return self._merged.get(key, default)



    def __contains__(self, key: object) -> bool:

        return key in self._merged



    def __iter__(self):

        return iter(self._merged)



    def __len__(self) -> int:

        return len(self._merged)



    def __repr__(self) -> str:

        return f"OverrideDict(base={self._base}, overrides={self._overrides})"



    def __bool__(self) -> bool:

        return bool(self._merged)





class _SymbolicFunctionGroup:

    



    def __init__(self, name: str) -> None:

        self._name = name

                                                                

        self._functions: OverrideDict[OpsetVersion, Callable] = OverrideDict()



    def __repr__(self) -> str:

        return f"_SymbolicFunctionGroup({self._name}, registered={self._functions})"



    def __getitem__(self, key: OpsetVersion) -> Callable:

        result = self.get(key)

        if result is None:

            raise KeyError(key)

        return result



                                                                                      

                

    def get(self, opset: OpsetVersion) -> Optional[Callable]:

        

        version = _dispatch_opset_version(opset, self._functions)

        if version is None:

            return None



        return self._functions[version]



    def add(self, func: Callable, opset: OpsetVersion) -> None:

        

        if self._functions.in_base(opset):

            warnings.warn(

                f"Symbolic function '{self._name}' already registered for opset {opset}. "

                f"Replacing the existing function with new function. This is unexpected. "

                f"Please report it on {_constants.PYTORCH_GITHUB_ISSUES_URL}.",

                errors.OnnxExporterWarning,

            )

        self._functions.set_base(opset, func)



    def add_custom(self, func: Callable, opset: OpsetVersion) -> None:

        

        self._functions.override(opset, func)



    def remove_custom(self, opset: OpsetVersion) -> None:

        

        if not self._functions.overridden(opset):

            warnings.warn(

                f"No custom function registered for '{self._name}' opset {opset}"

            )

            return

        self._functions.remove_override(opset)



    def get_min_supported(self) -> OpsetVersion:

        

        return min(self._functions)





class SymbolicRegistry:

    



    def __init__(self) -> None:

        self._registry: dict[str, _SymbolicFunctionGroup] = {}



    def register(

        self, name: str, opset: OpsetVersion, func: Callable, custom: bool = False

    ) -> None:

        

        if "::" not in name:

            raise ValueError(

                f"The name must be in the form of 'domain::op', not '{name}'"

            )

        symbolic_functions = self._registry.setdefault(

            name, _SymbolicFunctionGroup(name)

        )

        if custom:

            symbolic_functions.add_custom(func, opset)

        else:

            symbolic_functions.add(func, opset)



    def unregister(self, name: str, opset: OpsetVersion) -> None:

        

        if name not in self._registry:

            return

        self._registry[name].remove_custom(opset)



    def get_function_group(self, name: str) -> Optional[_SymbolicFunctionGroup]:

        

        return self._registry.get(name)



    def is_registered_op(self, name: str, version: int) -> bool:

        

        functions = self.get_function_group(name)

        if functions is None:

            return False

        return functions.get(version) is not None



    def all_functions(self) -> set[str]:

        

        return set(self._registry)





def onnx_symbolic(

    name: str,

    opset: Union[OpsetVersion, Sequence[OpsetVersion]],

    decorate: Optional[Sequence[Callable]] = None,

    custom: bool = False,

) -> Callable:

    



    def wrapper(func: Callable[_P, _R]) -> Callable[_P, _R]:

        decorated = func

        if decorate is not None:

            for decorate_func in decorate:

                decorated = decorate_func(decorated)



        global registry

        nonlocal opset

        if isinstance(opset, OpsetVersion):

            opset = (opset,)

        for opset_version in opset:

            registry.register(name, opset_version, decorated, custom=custom)



                                                                                    

                                                    

        return func



    return wrapper





def custom_onnx_symbolic(

    name: str,

    opset: Union[OpsetVersion, Sequence[OpsetVersion]],

    decorate: Optional[Sequence[Callable]] = None,

) -> Callable:

    

    return onnx_symbolic(name, opset, decorate, custom=True)





                                          

registry = SymbolicRegistry()

