                          

from __future__ import annotations



import operator

from collections import abc as container_abcs, OrderedDict

from itertools import chain, islice

from typing import Any, Optional, overload, TYPE_CHECKING, TypeVar, Union

from typing_extensions import deprecated, Self



import torch

from torch._jit_internal import _copy_to_script_wrapper

from torch.nn.parameter import Parameter



from .module import Module





if TYPE_CHECKING:

    from collections.abc import Iterable, Iterator, Mapping





__all__ = [

    "Container",

    "Sequential",

    "ModuleList",

    "ModuleDict",

    "ParameterList",

    "ParameterDict",

]



T = TypeVar("T", bound=Module)

_V = TypeVar("_V")





                                                                                    

def _addindent(s_, numSpaces):

    s = s_.split("\n")

                                             

    if len(s) == 1:

        return s_

    first = s.pop(0)

    s = [(numSpaces * " ") + line for line in s]

    s = "\n".join(s)

    s = first + "\n" + s

    return s





@deprecated(

    "`nn.Container` is deprecated. "

    "All of it's functionality is now implemented in `nn.Module`. Subclass that instead.",

    category=FutureWarning,

)

class Container(Module):

    def __init__(self, **kwargs: Any) -> None:

        super().__init__()

        for key, value in kwargs.items():

            self.add_module(key, value)





class Sequential(Module):

    



    _modules: dict[str, Module]                            



    @overload

    def __init__(self, *args: Module) -> None: ...



    @overload

    def __init__(self, arg: OrderedDict[str, Module]) -> None: ...



    def __init__(self, *args):

        super().__init__()

        if len(args) == 1 and isinstance(args[0], OrderedDict):

            for key, module in args[0].items():

                self.add_module(key, module)

        else:

            for idx, module in enumerate(args):

                self.add_module(str(idx), module)



    def _get_item_by_idx(self, iterator: Iterable[_V], idx: int) -> _V:

        

        size = len(self)

        idx = operator.index(idx)

        if not -size <= idx < size:

            raise IndexError(f"index {idx} is out of range")

        idx %= size

        return next(islice(iterator, idx, None))



    @_copy_to_script_wrapper

    def __getitem__(self, idx: Union[slice, int]) -> Union[Sequential, Module]:

        if isinstance(idx, slice):

            return self.__class__(OrderedDict(list(self._modules.items())[idx]))

        else:

            return self._get_item_by_idx(self._modules.values(), idx)



    def __setitem__(self, idx: int, module: Module) -> None:

        key: str = self._get_item_by_idx(self._modules.keys(), idx)

        return setattr(self, key, module)



    def __delitem__(self, idx: Union[slice, int]) -> None:

        if isinstance(idx, slice):

            for key in list(self._modules.keys())[idx]:

                delattr(self, key)

        else:

            key = self._get_item_by_idx(self._modules.keys(), idx)

            delattr(self, key)

                               

        str_indices = [str(i) for i in range(len(self._modules))]

        self._modules = OrderedDict(list(zip(str_indices, self._modules.values())))



    @_copy_to_script_wrapper

    def __len__(self) -> int:

        return len(self._modules)



    def __add__(self, other) -> Sequential:

        if isinstance(other, Sequential):

            ret = Sequential()

            for layer in self:

                ret.append(layer)

            for layer in other:

                ret.append(layer)

            return ret

        else:

            raise ValueError(

                "add operator supports only objects "

                f"of Sequential class, but {str(type(other))} is given."

            )



    def pop(self, key: Union[int, slice]) -> Module:

        

        v = self[key]

        del self[key]

        return v



    def __iadd__(self, other) -> Self:

        if isinstance(other, Sequential):

            offset = len(self)

            for i, module in enumerate(other):

                self.add_module(str(i + offset), module)

            return self

        else:

            raise ValueError(

                "add operator supports only objects "

                f"of Sequential class, but {str(type(other))} is given."

            )



    def __mul__(self, other: int) -> Sequential:

        if not isinstance(other, int):

            raise TypeError(

                f"unsupported operand type(s) for *: {type(self)} and {type(other)}"

            )

        elif other <= 0:

            raise ValueError(

                f"Non-positive multiplication factor {other} for {type(self)}"

            )

        else:

            combined = Sequential()

            offset = 0

            for _ in range(other):

                for module in self:

                    combined.add_module(str(offset), module)

                    offset += 1

            return combined



    def __rmul__(self, other: int) -> Sequential:

        return self.__mul__(other)



    def __imul__(self, other: int) -> Self:

        if not isinstance(other, int):

            raise TypeError(

                f"unsupported operand type(s) for *: {type(self)} and {type(other)}"

            )

        elif other <= 0:

            raise ValueError(

                f"Non-positive multiplication factor {other} for {type(self)}"

            )

        else:

            len_original = len(self)

            offset = len(self)

            for _ in range(other - 1):

                for i in range(len_original):

                    self.add_module(str(i + offset), self._modules[str(i)])

                offset += len_original

            return self



    @_copy_to_script_wrapper

    def __dir__(self) -> list[str]:

        keys = super().__dir__()

        keys = [key for key in keys if not key.isdigit()]

        return keys



    @_copy_to_script_wrapper

    def __iter__(self) -> Iterator[Module]:

        return iter(self._modules.values())



                                                                       

                                             

                                                                      

                                                         

    def forward(self, input):

        

        for module in self:

            input = module(input)

        return input



    def append(self, module: Module) -> Self:

        

        self.add_module(str(len(self)), module)

        return self



    def insert(self, index: int, module: Module) -> Self:

        

        if not isinstance(module, Module):

            raise AssertionError(f"module should be of type: {Module}")

        n = len(self._modules)

        if not (-n <= index <= n):

            raise IndexError(f"Index out of range: {index}")

        if index < 0:

            index += n

        for i in range(n, index, -1):

            self._modules[str(i)] = self._modules[str(i - 1)]

        self._modules[str(index)] = module

        return self



    def extend(self, sequential: Iterable[Module]) -> Self:

        

        for layer in sequential:

            self.append(layer)

        return self





class ModuleList(Module):

    



    _modules: dict[str, Module]                            



    def __init__(self, modules: Optional[Iterable[Module]] = None) -> None:

        super().__init__()

        if modules is not None:

            self += modules



    def _get_abs_string_index(self, idx):

        

        idx = operator.index(idx)

        if not (-len(self) <= idx < len(self)):

            raise IndexError(f"index {idx} is out of range")

        if idx < 0:

            idx += len(self)

        return str(idx)



    @overload

    def __getitem__(self, idx: slice) -> ModuleList: ...



    @overload

    def __getitem__(self, idx: int) -> Module: ...



    @_copy_to_script_wrapper

    def __getitem__(self, idx: Union[int, slice]) -> Union[Module, ModuleList]:

        if isinstance(idx, slice):

            return self.__class__(list(self._modules.values())[idx])

        else:

            return self._modules[self._get_abs_string_index(idx)]



    def __setitem__(self, idx: int, module: Module) -> None:

        idx = self._get_abs_string_index(idx)

        return setattr(self, str(idx), module)



    def __delitem__(self, idx: Union[int, slice]) -> None:

        if isinstance(idx, slice):

            for k in range(len(self._modules))[idx]:

                delattr(self, str(k))

        else:

            delattr(self, self._get_abs_string_index(idx))

                                                                                                 

        str_indices = [str(i) for i in range(len(self._modules))]

        self._modules = OrderedDict(list(zip(str_indices, self._modules.values())))



    @_copy_to_script_wrapper

    def __len__(self) -> int:

        return len(self._modules)



    @_copy_to_script_wrapper

    def __iter__(self) -> Iterator[Module]:

        return iter(self._modules.values())



    def __iadd__(self, modules: Iterable[Module]) -> Self:

        return self.extend(modules)



    def __add__(self, other: Iterable[Module]) -> ModuleList:

        combined = ModuleList()

        for i, module in enumerate(chain(self, other)):

            combined.add_module(str(i), module)

        return combined



    def __repr__(self) -> str:

        

        list_of_reprs = [repr(item) for item in self]

        if len(list_of_reprs) == 0:

            return self._get_name() + "()"



        start_end_indices = [[0, 0]]

        repeated_blocks = [list_of_reprs[0]]

        for i, r in enumerate(list_of_reprs[1:], 1):

            if r == repeated_blocks[-1]:

                start_end_indices[-1][1] += 1

                continue



            start_end_indices.append([i, i])

            repeated_blocks.append(r)



        lines = []

        main_str = self._get_name() + "("

        for (start_id, end_id), b in zip(start_end_indices, repeated_blocks):

            local_repr = f"({start_id}): {b}"                



            if start_id != end_id:

                n = end_id - start_id + 1

                local_repr = f"({start_id}-{end_id}): {n} x {b}"



            local_repr = _addindent(local_repr, 2)

            lines.append(local_repr)



        main_str += "\n  " + "\n  ".join(lines) + "\n"

        main_str += ")"

        return main_str



    @_copy_to_script_wrapper

    def __dir__(self) -> list[str]:

        keys = super().__dir__()

        keys = [key for key in keys if not key.isdigit()]

        return keys



    def insert(self, index: int, module: Module) -> None:

        

        for i in range(len(self._modules), index, -1):

            self._modules[str(i)] = self._modules[str(i - 1)]

        self._modules[str(index)] = module



    def append(self, module: Module) -> Self:

        

        self.add_module(str(len(self)), module)

        return self



    def pop(self, key: Union[int, slice]) -> Module:

        v = self[key]

        del self[key]

        return v



    def extend(self, modules: Iterable[Module]) -> Self:

        

        if not isinstance(modules, container_abcs.Iterable):

            raise TypeError(

                "ModuleList.extend should be called with an "

                "iterable, but got " + type(modules).__name__

            )

        offset = len(self)

        for i, module in enumerate(modules):

            self.add_module(str(offset + i), module)

        return self



                                                                              





class ModuleDict(Module):

    



    _modules: dict[str, Module]                            



    def __init__(self, modules: Optional[Mapping[str, Module]] = None) -> None:

        super().__init__()

        if modules is not None:

            self.update(modules)



    @_copy_to_script_wrapper

    def __getitem__(self, key: str) -> Module:

        return self._modules[key]



    def __setitem__(self, key: str, module: Module) -> None:

        self.add_module(key, module)



    def __delitem__(self, key: str) -> None:

        del self._modules[key]



    @_copy_to_script_wrapper

    def __len__(self) -> int:

        return len(self._modules)



    @_copy_to_script_wrapper

    def __iter__(self) -> Iterator[str]:

        return iter(self._modules)



    @_copy_to_script_wrapper

    def __contains__(self, key: str) -> bool:

        return key in self._modules



    def clear(self) -> None:

        

        self._modules.clear()



    def pop(self, key: str) -> Module:

        

        v = self[key]

        del self[key]

        return v



    @_copy_to_script_wrapper

    def keys(self) -> container_abcs.KeysView[str]:

        

        return self._modules.keys()



    @_copy_to_script_wrapper

    def items(self) -> container_abcs.ItemsView[str, Module]:

        

        return self._modules.items()



    @_copy_to_script_wrapper

    def values(self) -> container_abcs.ValuesView[Module]:

        

        return self._modules.values()



    def update(self, modules: Mapping[str, Module]) -> None:

        

        if not isinstance(modules, container_abcs.Iterable):

            raise TypeError(

                "ModuleDict.update should be called with an "

                "iterable of key/value pairs, but got " + type(modules).__name__

            )



        if isinstance(modules, (OrderedDict, ModuleDict, container_abcs.Mapping)):

            for key, module in modules.items():

                self[key] = module

        else:

                                                       

            for j, m in enumerate(modules):

                if not isinstance(m, container_abcs.Iterable):

                    raise TypeError(

                        "ModuleDict update sequence element "

                        "#" + str(j) + " should be Iterable; is" + type(m).__name__

                    )

                if not len(m) == 2:

                    raise ValueError(

                        "ModuleDict update sequence element "

                        "#" + str(j) + " has length " + str(len(m)) + "; 2 is required"

                    )

                                                                                                              

                                                                                                  

                self[m[0]] = m[1]                            



                                                                              





class ParameterList(Module):

    



    def __init__(self, values: Optional[Iterable[Any]] = None) -> None:

        super().__init__()

        self._size = 0

        if values is not None:

            self += values



    def _get_abs_string_index(self, idx):

        

        idx = operator.index(idx)

        if not (-len(self) <= idx < len(self)):

            raise IndexError(f"index {idx} is out of range")

        if idx < 0:

            idx += len(self)

        return str(idx)



    @overload

    def __getitem__(self, idx: int) -> Any: ...



    @overload

    def __getitem__(self: T, idx: slice) -> T: ...



    def __getitem__(self, idx):

        if isinstance(idx, slice):

            start, stop, step = idx.indices(len(self))

            out = self.__class__()

            for i in range(start, stop, step):

                out.append(self[i])

            return out

        else:

            idx = self._get_abs_string_index(idx)

            return getattr(self, str(idx))



    def __setitem__(self, idx: int, param: Any) -> None:

                                                                            

                                                                                

                                                  

                                                                             

                                  

        idx = self._get_abs_string_index(idx)

        if isinstance(param, torch.Tensor) and not isinstance(param, Parameter):

            param = Parameter(param)

        return setattr(self, str(idx), param)



    def __len__(self) -> int:

        return self._size



    def __iter__(self) -> Iterator[Any]:

        return iter(self[i] for i in range(len(self)))



    def __iadd__(self, parameters: Iterable[Any]) -> Self:

        return self.extend(parameters)



    def __dir__(self) -> list[str]:

        keys = super().__dir__()

        keys = [key for key in keys if not key.isdigit()]

        return keys



    def append(self, value: Any) -> Self:

        

        new_idx = len(self)

        self._size += 1

        self[new_idx] = value

        return self



    def extend(self, values: Iterable[Any]) -> Self:

        

                                                                   

        if not isinstance(values, container_abcs.Iterable) or isinstance(

            values, torch.Tensor

        ):

            raise TypeError(

                "ParameterList.extend should be called with an "

                "iterable, but got " + type(values).__name__

            )

        for value in values:

            self.append(value)

        return self



    def extra_repr(self) -> str:

        

        child_lines = []

        for k, p in enumerate(self):

            if isinstance(p, torch.Tensor):

                size_str = "x".join(str(size) for size in p.size())

                if p.device.type in ["cuda", torch._C._get_privateuse1_backend_name()]:

                    device_str = f" ({p.device})"

                else:

                    device_str = ""

                parastr = "{} containing: [{} of size {}{}]".format(

                    "Parameter" if isinstance(p, Parameter) else "Tensor",

                    p.dtype,

                    size_str,

                    device_str,

                )

                child_lines.append("  (" + str(k) + "): " + parastr)

            else:

                child_lines.append(

                    "  (" + str(k) + "): Object of type: " + type(p).__name__

                )



        tmpstr = "\n".join(child_lines)

        return tmpstr



    def __call__(self, *args, **kwargs):

        raise RuntimeError("ParameterList should not be called.")





class ParameterDict(Module):

    



    def __init__(self, parameters: Any = None) -> None:

        super().__init__()

        self._keys: dict[str, None] = {}

        if parameters is not None:

            self.update(parameters)



    def _key_to_attr(self, key: str) -> str:

        if not isinstance(key, str):

            raise TypeError(

                "Index given to ParameterDict cannot be used as a key as it is "

                f"not a string (type is '{type(key).__name__}'). Open an issue on "

                "github if you need non-string keys."

            )

        else:

                                                                                     

            return key



    def __getitem__(self, key: str) -> Any:

        attr = self._key_to_attr(key)

        return getattr(self, attr)



    def __setitem__(self, key: str, value: Any) -> None:

                                                                                  

                                                                                

                                                  

                                                                                   

                                  

        self._keys[key] = None

        attr = self._key_to_attr(key)

        if isinstance(value, torch.Tensor) and not isinstance(value, Parameter):

            value = Parameter(value)

        setattr(self, attr, value)



    def __delitem__(self, key: str) -> None:

        del self._keys[key]

        attr = self._key_to_attr(key)

        delattr(self, attr)



    def __len__(self) -> int:

        return len(self._keys)



    def __iter__(self) -> Iterator[str]:

        return iter(self._keys)



    def __reversed__(self) -> Iterator[str]:

        return reversed(self._keys)



    def copy(self) -> ParameterDict:

        

                                                                             

                                                          

        return ParameterDict(OrderedDict((k, self[k]) for k in self._keys))



    def __contains__(self, key: str) -> bool:

        return key in self._keys



    def setdefault(self, key: str, default: Optional[Any] = None) -> Any:

        

        if key not in self:

            self[key] = default

        return self[key]



    def clear(self) -> None:

        

        for k in self._keys.copy():

            del self[k]



    def pop(self, key: str) -> Any:

        

        v = self[key]

        del self[key]

        return v



    def popitem(self) -> tuple[str, Any]:

        

        k, _ = self._keys.popitem()

                                                               

        self._keys[k] = None

        val = self[k]

        del self[k]

        return k, val



    def get(self, key: str, default: Optional[Any] = None) -> Any:

        

        return self[key] if key in self else default



    def fromkeys(

        self, keys: Iterable[str], default: Optional[Any] = None

    ) -> ParameterDict:

        

        return ParameterDict((k, default) for k in keys)



    def keys(self) -> container_abcs.KeysView[str]:

        

        return self._keys.keys()



    def items(self) -> Iterable[tuple[str, Any]]:

        

        return ((k, self[k]) for k in self._keys)



    def values(self) -> Iterable[Any]:

        

        return (self[k] for k in self._keys)



    def update(self, parameters: Union[Mapping[str, Any], ParameterDict]) -> None:

        

        if not isinstance(parameters, container_abcs.Iterable):

            raise TypeError(

                "ParametersDict.update should be called with an "

                "iterable of key/value pairs, but got " + type(parameters).__name__

            )



        if isinstance(parameters, (OrderedDict, ParameterDict)):

            for key, parameter in parameters.items():

                self[key] = parameter

        elif isinstance(parameters, container_abcs.Mapping):

            for key, parameter in sorted(parameters.items()):

                self[key] = parameter

        else:

            for j, p in enumerate(parameters):

                if not isinstance(p, container_abcs.Iterable):

                    raise TypeError(

                        "ParameterDict update sequence element "

                        "#" + str(j) + " should be Iterable; is" + type(p).__name__

                    )

                if not len(p) == 2:

                    raise ValueError(

                        "ParameterDict update sequence element "

                        "#" + str(j) + " has length " + str(len(p)) + "; 2 is required"

                    )

                                                                                                   

                self[p[0]] = p[1]                            



    def extra_repr(self) -> str:

        child_lines = []

        for k, p in self.items():

            if isinstance(p, torch.Tensor):

                size_str = "x".join(str(size) for size in p.size())

                if p.device.type in ["cuda", torch._C._get_privateuse1_backend_name()]:

                    device_str = f" ({p.device})"

                else:

                    device_str = ""

                parastr = "{} containing: [{} of size {}{}]".format(

                    "Parameter" if isinstance(p, Parameter) else "Tensor",

                    torch.typename(p),

                    size_str,

                    device_str,

                )

                child_lines.append("  (" + str(k) + "): " + parastr)

            else:

                child_lines.append(

                    "  (" + str(k) + "): Object of type: " + type(p).__name__

                )

        tmpstr = "\n".join(child_lines)

        return tmpstr



    def __call__(self, input):

        raise RuntimeError("ParameterDict should not be called.")



    def __or__(self, other: ParameterDict) -> ParameterDict:

        copy = self.copy()

        copy.update(other)

        return copy



    def __ror__(self, other: ParameterDict) -> ParameterDict:

        copy = other.copy()

        copy.update(self)

        return copy



    def __ior__(self, other: ParameterDict) -> Self:

        self.update(other)

        return self

