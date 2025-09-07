                          

import collections

import importlib.machinery

import io

import linecache

import os

import pickletools

import platform

import types

from collections import defaultdict, OrderedDict

from collections.abc import Sequence

from dataclasses import dataclass

from enum import Enum

from importlib.machinery import SourceFileLoader

from pathlib import Path

from typing import Any, Callable, cast, IO, Optional, Union



import torch

from torch.serialization import location_tag, normalize_storage_type

from torch.types import FileLike, Storage

from torch.utils.hooks import RemovableHandle



from ._digraph import DiGraph

from ._importlib import _normalize_path

from ._mangling import demangle, is_mangled

from ._package_pickler import create_pickler

from ._stdlib import is_stdlib_module

from .find_file_dependencies import find_files_source_depends_on

from .glob_group import GlobGroup, GlobPattern

from .importer import Importer, OrderedImporter, sys_importer





__all__ = [

    "PackagingErrorReason",

    "EmptyMatchError",

    "PackagingError",

    "PackageExporter",

]



_gate_torchscript_serialization = True



ActionHook = Callable[["PackageExporter", str], None]





class _ModuleProviderAction(Enum):

    



    INTERN = 1

    EXTERN = 2

    MOCK = 3

    DENY = 4

                                                                         

                                                                              

                                                                            

                                                     

    REPACKAGED_MOCK_MODULE = 5

                                                      

                                                                              

                     

    SKIP = 6





class PackagingErrorReason(Enum):

    



    def __repr__(self):

        return f"<{self.__class__.__name__}.{self.name}>"



    IS_EXTENSION_MODULE = (

        "Module is a C extension module. torch.package supports Python modules only."

    )

    NO_DUNDER_FILE = "Module had no __file__ defined."

    SOURCE_FILE_NOT_FOUND = (

        "Module had a __file__, but we could not find it in your filesystem."

    )

    DEPENDENCY_RESOLUTION_FAILED = "Dependency resolution failed."

    NO_ACTION = (

        "Module did not match against any action pattern. Extern, mock, or intern it."

    )

    DENIED = "Module was denied by a pattern."

    MOCKED_BUT_STILL_USED = (

        "Module was mocked out, but is still being used in the package. "

        "Please intern or extern the mocked modules if objects are supposed to be in "

        "the package."

    )





@dataclass

class _PatternInfo:

    



                                                                

    action: _ModuleProviderAction

                                                                           

    allow_empty: bool

                                                             

    was_matched: bool



    def __init__(self, action, allow_empty):

        self.action = action

        self.allow_empty = allow_empty

        self.was_matched = False





class EmptyMatchError(Exception):

    





class PackagingError(Exception):

    



    def __init__(self, dependency_graph: DiGraph, debug=False):

                                 

        broken: dict[PackagingErrorReason, list[str]] = defaultdict(list)

        for module_name, attrs in dependency_graph.nodes.items():

            error = attrs.get("error")

            if error is None:

                continue

            if error == PackagingErrorReason.NO_ACTION:

                assert "action" not in attrs

            broken[error].append(module_name)



        message = io.StringIO()

        message.write("\n")



        for reason, module_names in broken.items():

            message.write(f"* {reason.value}\n")

            for module_name in module_names:

                message.write(f"    {module_name}\n")



                                                            

                error_context = dependency_graph.nodes[module_name].get("error_context")

                if error_context is not None:

                    message.write(f"      Context: {error_context}\n")

                if module_name in _DISALLOWED_MODULES:

                    message.write(

                        "      Note: While we usually use modules in the python standard library "

                        f"from the local environment, `{module_name}` has a lot of system "

                        "level access and therefore can pose a security risk. We heavily "

                        f"recommend removing `{module_name}` from your packaged code. However, if that "

                        "is not possible, add it to the extern list by calling "

                        f'PackageExporter.extern("`{module_name}`")\n'

                    )

                if debug:

                    module_path = dependency_graph.first_path(module_name)

                    message.write(

                        f"      A path to {module_name}: {' -> '.join(module_path)}\n"

                    )

        if not debug:

            message.write("\n")

            message.write(

                "Set debug=True when invoking PackageExporter for a visualization of where "

                "broken modules are coming from!\n"

            )

                                                                  

        self.dependency_graph = dependency_graph

        super().__init__(message.getvalue())





class PackageExporter:

    



    """A importer that will be searched in order to find the modules referenced by other modules or by
    pickled objects. The default module environment just uses sys_importer, which searches the Python environment.
    """

    importer: Importer



    def __init__(

        self,

        f: FileLike,

        importer: Union[Importer, Sequence[Importer]] = sys_importer,

        debug: bool = False,

    ) -> None:

        

        torch._C._log_api_usage_once("torch.package.PackageExporter")

        self.debug = debug

        if isinstance(f, (str, os.PathLike)):

            f = os.fspath(f)

            self.buffer: Optional[IO[bytes]] = None

        else:                    

            self.buffer = f



        self.zip_file = torch._C.PyTorchFileWriter(f)

        self.zip_file.set_min_version(6)

        self._written_files: set[str] = set()



        self.serialized_reduces: dict[int, Any] = {}



                                                                           

                                                    

                                                                                         

                                                           

                                                                                           

        self.dependency_graph = DiGraph()

        self.script_module_serializer = torch._C.ScriptModuleSerializer(self.zip_file)

        self.storage_context = self.script_module_serializer.storage_context()



                                                                        

                                                                         

                                                                                             

        self._extern_hooks: OrderedDict = OrderedDict()

        self._mock_hooks: OrderedDict = OrderedDict()

        self._intern_hooks: OrderedDict = OrderedDict()



        if isinstance(importer, Importer):

            self.importer = importer

        else:

            if not isinstance(importer, collections.abc.Sequence):

                raise TypeError(

                    "importer arg should be an Importer or a sequence of Importers, "

                    f"got {type(importer)} instead."

                )

            self.importer = OrderedImporter(*importer)



        self.patterns: dict[GlobGroup, _PatternInfo] = {}

        self._unique_id = 0



    def save_source_file(

        self, module_name: str, file_or_directory: str, dependencies=True

    ):

        

        path = Path(file_or_directory)

        if path.is_dir():

            to_save = []                                                       

            module_path = module_name.replace(".", "/")

            for filename in path.glob("**/*.py"):

                relative_path = filename.relative_to(path).as_posix()

                archivename = module_path + "/" + relative_path

                submodule_name = None

                if filename.name == "__init__.py":

                    submodule_name = archivename[: -len("/__init__.py")].replace(

                        "/", "."

                    )

                    is_package = True

                else:

                    submodule_name = archivename[: -len(".py")].replace("/", ".")

                    is_package = False



                                                                                                

                                                                                                            

                                                                                                     

                                                    

                to_save.append(

                    (

                        submodule_name,

                        _read_file(str(filename)),

                        is_package,

                        dependencies,

                    )

                )



            for item in to_save:

                self.save_source_string(*item)

        else:

            is_package = path.name == "__init__.py"

            self.save_source_string(

                module_name,

                _read_file(file_or_directory),

                is_package,

                dependencies,

            )



    def get_unique_id(self) -> str:

        

        ret = str(self._unique_id)

        self._unique_id += 1

        return ret



    def _get_dependencies(

        self, src: str, module_name: str, is_package: bool

    ) -> list[str]:

        

        package_name = (

            module_name if is_package else module_name.rsplit(".", maxsplit=1)[0]

        )

        try:

            dep_pairs = find_files_source_depends_on(src, package_name)

        except Exception as e:

            self.dependency_graph.add_node(

                module_name,

                error=PackagingErrorReason.DEPENDENCY_RESOLUTION_FAILED,

                error_context=str(e),

            )

            return []



                                                                 

        dependencies = {}

        for dep_module_name, dep_module_obj in dep_pairs:

                                                                                     

                                                                                            

                                                                            

                                                                                                

                           

            if dep_module_obj is not None:

                possible_submodule = f"{dep_module_name}.{dep_module_obj}"

                if self._module_exists(possible_submodule):

                    dependencies[possible_submodule] = True

                                                  

                    continue

            if self._module_exists(dep_module_name):

                dependencies[dep_module_name] = True



        return list(dependencies.keys())



    def save_source_string(

        self,

        module_name: str,

        src: str,

        is_package: bool = False,

        dependencies: bool = True,

    ):

        

        self.dependency_graph.add_node(

            module_name,

            source=src,

            is_package=is_package,

            provided=True,

            action=_ModuleProviderAction.INTERN,

        )



        if dependencies:

            deps = self._get_dependencies(src, module_name, is_package)



            for dep in deps:

                self.dependency_graph.add_edge(module_name, dep)

                self.add_dependency(dep)



    def _write_source_string(

        self,

        module_name: str,

        src: str,

        is_package: bool = False,

    ):

        

        extension = "/__init__.py" if is_package else ".py"

        filename = module_name.replace(".", "/") + extension



        self._write(filename, src)



    def _import_module(self, module_name: str):

        try:

            return self.importer.import_module(module_name)

        except ModuleNotFoundError:

            if not is_mangled(module_name):

                raise

            msg = (

                f"Module not found: '{module_name}'. Make sure the PackageImporter that "

                "created this module is present in `self.importer`"

            )

            raise ModuleNotFoundError(msg) from None



    def _module_exists(self, module_name: str) -> bool:

        try:

            self._import_module(module_name)

            return True

        except Exception:

            return False



    def _get_source_of_module(self, module: types.ModuleType) -> Optional[str]:

        filename = None

        spec = getattr(module, "__spec__", None)

        if spec is not None:

            loader = getattr(spec, "loader", None)

            if loader is not None and isinstance(loader, SourceFileLoader):

                try:

                    filename = loader.get_filename(module.__name__)

                except ImportError:

                    pass

        if filename is None:

            filename = getattr(module, "__file__", None)

        if isinstance(filename, str) and filename.endswith(".py"):

            return "".join(linecache.getlines(filename, module.__dict__))

        return None



    def add_dependency(self, module_name: str, dependencies=True):

        

        if (

            module_name in self.dependency_graph

            and self.dependency_graph.nodes[module_name].get("provided") is True

        ):

            return



                                                                        

                                                                            

                                                                 

        if module_name == "torch_package_importer":

            self.dependency_graph.add_node(

                module_name,

                action=_ModuleProviderAction.SKIP,

                provided=True,

            )

            return



        if module_name == "_mock":

            self.dependency_graph.add_node(

                module_name,

                action=_ModuleProviderAction.REPACKAGED_MOCK_MODULE,

                provided=True,

            )

            return



        if self._can_implicitly_extern(module_name):

            self.dependency_graph.add_node(

                module_name, action=_ModuleProviderAction.EXTERN, provided=True

            )

            return



        for pattern, pattern_info in self.patterns.items():

            if pattern.matches(module_name):

                pattern_info.was_matched = True

                self.dependency_graph.add_node(

                    module_name, action=pattern_info.action, provided=True

                )



                if pattern_info.action == _ModuleProviderAction.DENY:

                                                                                

                    self.dependency_graph.add_node(

                        module_name, error=PackagingErrorReason.DENIED

                    )



                                                                          

                                                         

                if pattern_info.action == _ModuleProviderAction.INTERN:

                    self._intern_module(module_name, dependencies)

                return



                                                                    

        self.dependency_graph.add_node(

            module_name, error=PackagingErrorReason.NO_ACTION

        )



    def save_module(self, module_name: str, dependencies=True):

        

        if not isinstance(module_name, str):

            raise TypeError(

                "save_module() expects a string input, did you perhaps mean to pass `__name__`?"

            )



        self._intern_module(module_name, dependencies)



    def _intern_module(

        self,

        module_name: str,

        dependencies: bool,

    ):

        

        module_obj = self._import_module(module_name)

                                                        

                                                                                     

                                                                               

                                                    

                                                                           

                                                       

        module_name = demangle(module_name)



                                                                    

        is_package = hasattr(module_obj, "__path__")

        source = self._get_source_of_module(module_obj)

        if source is None:

                                                                               

                           

            filename = getattr(module_obj, "__file__", None)

            error_context = None

            if filename is None:

                packaging_error = PackagingErrorReason.NO_DUNDER_FILE

            elif filename.endswith(tuple(importlib.machinery.EXTENSION_SUFFIXES)):

                packaging_error = PackagingErrorReason.IS_EXTENSION_MODULE

            else:

                packaging_error = PackagingErrorReason.SOURCE_FILE_NOT_FOUND

                error_context = f"filename: {filename}"

            self.dependency_graph.add_node(

                module_name,

                action=_ModuleProviderAction.INTERN,

                is_package=is_package,

                error=packaging_error,

                error_context=error_context,

                provided=True,

            )

            return



        self.dependency_graph.add_node(

            module_name,

            action=_ModuleProviderAction.INTERN,

            is_package=is_package,

            source=source,

            provided=True,

        )



        if dependencies:

            deps = self._get_dependencies(source, module_name, is_package)

            for dep in deps:

                self.dependency_graph.add_edge(module_name, dep)

                self.add_dependency(dep)



    def save_pickle(

        self,

        package: str,

        resource: str,

        obj: Any,

        dependencies: bool = True,

        pickle_protocol: int = 3,

    ):

        



        assert (pickle_protocol == 4) or (pickle_protocol == 3), (

            "torch.package only supports pickle protocols 3 and 4"

        )



        filename = self._filename(package, resource)

                                         

        data_buf = io.BytesIO()

        pickler = create_pickler(data_buf, self.importer, protocol=pickle_protocol)

        pickler.persistent_id = self._persistent_id

        pickler.dump(obj)

        data_value = data_buf.getvalue()

        mocked_modules = defaultdict(list)

        name_in_dependency_graph = f"<{package}.{resource}>"

        self.dependency_graph.add_node(

            name_in_dependency_graph,

            action=_ModuleProviderAction.INTERN,

            provided=True,

            is_pickle=True,

        )



        def _check_mocked_error(module: Optional[str], field: Optional[str]):

            



            assert isinstance(module, str)

            assert isinstance(field, str)

            if self._can_implicitly_extern(module):

                return

            for pattern, pattern_info in self.patterns.items():

                if pattern.matches(module):

                    if pattern_info.action == _ModuleProviderAction.MOCK:

                        mocked_modules[module].append(field)

                    return



        if dependencies:

            all_dependencies = []

            module = None

            field = None

            memo: defaultdict[int, str] = defaultdict(None)

            memo_count = 0

                                         

            for opcode, arg, _pos in pickletools.genops(data_value):

                if pickle_protocol == 4:

                    if (

                        opcode.name == "SHORT_BINUNICODE"

                        or opcode.name == "BINUNICODE"

                        or opcode.name == "BINUNICODE8"

                    ):

                        assert isinstance(arg, str)

                        module = field

                        field = arg

                        memo[memo_count] = arg

                    elif (

                        opcode.name == "LONG_BINGET"

                        or opcode.name == "BINGET"

                        or opcode.name == "GET"

                    ):

                        assert isinstance(arg, int)

                        module = field

                        field = memo.get(arg, None)

                    elif opcode.name == "MEMOIZE":

                        memo_count += 1

                    elif opcode.name == "STACK_GLOBAL":

                        if module is None:

                                                                                                      

                            continue

                        assert isinstance(module, str)

                        if module not in all_dependencies:

                            all_dependencies.append(module)

                        _check_mocked_error(module, field)

                elif (

                    pickle_protocol == 3 and opcode.name == "GLOBAL"

                ):                      

                    assert isinstance(arg, str)

                    module, field = arg.split(" ")

                    if module not in all_dependencies:

                        all_dependencies.append(module)

                    _check_mocked_error(module, field)

            for module_name in all_dependencies:

                self.dependency_graph.add_edge(name_in_dependency_graph, module_name)



                """ If an object happens to come from a mocked module, then we collect these errors and spit them
                    out with the other errors found by package exporter.
                """

                if module_name in mocked_modules:

                    assert isinstance(module_name, str)

                    fields = mocked_modules[module_name]

                    self.dependency_graph.add_node(

                        module_name,

                        action=_ModuleProviderAction.MOCK,

                        error=PackagingErrorReason.MOCKED_BUT_STILL_USED,

                        error_context=f"Object(s) '{fields}' from module `{module_name}` was mocked out during packaging "

                        f"but is being used in resource - `{resource}` in package `{package}`. ",

                        provided=True,

                    )

                else:

                    self.add_dependency(module_name)



        self._write(filename, data_value)



    def save_text(self, package: str, resource: str, text: str):

        

        return self.save_binary(package, resource, text.encode("utf-8"))



    def save_binary(self, package, resource, binary: bytes):

        

        filename = self._filename(package, resource)

        self._write(filename, binary)



    def register_extern_hook(self, hook: ActionHook) -> RemovableHandle:

        

        handle = RemovableHandle(self._extern_hooks)

        self._extern_hooks[handle.id] = hook

        return handle



    def register_mock_hook(self, hook: ActionHook) -> RemovableHandle:

        

        handle = RemovableHandle(self._mock_hooks)

        self._mock_hooks[handle.id] = hook

        return handle



    def register_intern_hook(self, hook: ActionHook) -> RemovableHandle:

        

        handle = RemovableHandle(self._intern_hooks)

        self._intern_hooks[handle.id] = hook

        return handle



    def intern(

        self,

        include: "GlobPattern",

        *,

        exclude: "GlobPattern" = (),

        allow_empty: bool = True,

    ):

        

        self.patterns[GlobGroup(include, exclude=exclude)] = _PatternInfo(

            _ModuleProviderAction.INTERN, allow_empty

        )



    def mock(

        self,

        include: "GlobPattern",

        *,

        exclude: "GlobPattern" = (),

        allow_empty: bool = True,

    ):

        

        self.patterns[GlobGroup(include, exclude=exclude)] = _PatternInfo(

            _ModuleProviderAction.MOCK, allow_empty

        )



    def extern(

        self,

        include: "GlobPattern",

        *,

        exclude: "GlobPattern" = (),

        allow_empty: bool = True,

    ):

        

        self.patterns[GlobGroup(include, exclude=exclude)] = _PatternInfo(

            _ModuleProviderAction.EXTERN, allow_empty

        )



    def deny(self, include: "GlobPattern", *, exclude: "GlobPattern" = ()):

        

        self.patterns[GlobGroup(include, exclude=exclude)] = _PatternInfo(

            _ModuleProviderAction.DENY, allow_empty=True

        )



    def _persistent_id(self, obj):

        if torch.is_storage(obj) or isinstance(obj, torch.storage.TypedStorage):

            storage: Storage

            if isinstance(obj, torch.storage.TypedStorage):

                                                                        

                                  

                untyped_storage = obj._untyped_storage

                storage_type_str = obj.pickle_storage_type()

                storage_type = getattr(torch, storage_type_str)

                storage = cast(Storage, untyped_storage)

                storage_numel = obj.size()



            elif isinstance(obj, torch.UntypedStorage):

                untyped_storage = obj

                storage = cast(Storage, untyped_storage)

                storage_type = normalize_storage_type(type(storage))

                storage_numel = storage.nbytes()

            else:

                raise RuntimeError(f"storage type not recognized: {type(obj)}")



            location = location_tag(storage)



                                                      

            storage_present = self.storage_context.has_storage(storage)

            storage_id = self.storage_context.get_or_add_storage(storage)

            if not storage_present:

                if storage.device.type != "cpu":

                    storage = storage.cpu()

                num_bytes = storage.nbytes()

                self.zip_file.write_record(

                    f".data/{storage_id}.storage", storage, num_bytes

                )

            return ("storage", storage_type, storage_id, location, storage_numel)



        if hasattr(obj, "__reduce_package__"):

            if _gate_torchscript_serialization and isinstance(

                obj, torch.jit.RecursiveScriptModule

            ):

                raise Exception(                

                    "Serializing ScriptModules directly into a package is a beta feature. "

                    "To use, set global "

                    "`torch.package.package_exporter._gate_torchscript_serialization` to `False`."

                )

            if self.serialized_reduces.get(id(obj)) is None:

                self.serialized_reduces[id(obj)] = (

                    "reduce_package",

                    id(obj),

                    *obj.__reduce_package__(self),

                )



            return self.serialized_reduces[id(obj)]



        return None



    def __enter__(self):

        return self



    def __exit__(self, exc_type, exc_value, traceback):

                                                                           

                                                                              

                                                   

        if exc_type is not None:

                                                                            

            self._finalize_zip()

            return



        self.close()



    def _write(self, filename, str_or_bytes):

        if filename in self._written_files:

            raise AssertionError(

                f"Tried to write file '{filename}', but it already exists in this archive. "

                "Please file a bug."

            )

        self._written_files.add(filename)



        if is_mangled(filename):

            raise AssertionError(

                f"Tried to save a torch.package'd module as '{filename}'. "

                "Directly saving torch.package'd modules is not allowed."

            )

        if isinstance(str_or_bytes, str):

            str_or_bytes = str_or_bytes.encode("utf-8")

        self.zip_file.write_record(filename, str_or_bytes, len(str_or_bytes))



    def _validate_dependency_graph(self):

                                                                                

        for attrs in self.dependency_graph.nodes.values():

            if "error" in attrs:

                raise PackagingError(self.dependency_graph, debug=self.debug)



                                                                                                 

        for pattern, pattern_info in self.patterns.items():

            if not pattern_info.allow_empty and not pattern_info.was_matched:

                raise EmptyMatchError(

                    f"Exporter did not match any modules to {pattern}, which was marked as allow_empty=False"

                )



    def _write_mock_file(self):

        if "_mock.py" not in self._written_files:

            mock_file = str(Path(__file__).parent / "_mock.py")

            self._write_source_string("_mock", _read_file(mock_file), is_package=False)



    def _execute_dependency_graph(self):

        

        self._validate_dependency_graph()



        extern_modules = []

        for module_name, attrs in self.dependency_graph.nodes.items():

            action = attrs["action"]



            if action == _ModuleProviderAction.EXTERN:

                for hook in self._extern_hooks.values():

                    hook(self, module_name)



                extern_modules.append(module_name)



            elif action == _ModuleProviderAction.MOCK:

                for hook in self._mock_hooks.values():

                    hook(self, module_name)



                self._write_mock_file()



                is_package = hasattr(self._import_module(module_name), "__path__")

                self._write_source_string(module_name, _MOCK_IMPL, is_package)



            elif action == _ModuleProviderAction.INTERN:

                for hook in self._intern_hooks.values():

                    hook(self, module_name)



                                                                                  

                                           

                if "provided" not in attrs:

                    raise AssertionError(

                        f"Module was marked `intern` but not provided: {module_name}"

                    )



                if attrs.get("is_pickle") is True:

                                                                                                

                    continue



                is_package = attrs["is_package"]

                source = attrs["source"]

                self._write_source_string(module_name, source, is_package)



            elif action == _ModuleProviderAction.REPACKAGED_MOCK_MODULE:

                self._write_mock_file()

            elif action == _ModuleProviderAction.SKIP:

                continue

            else:

                raise AssertionError(

                    f"Invalid action: {module_name}, {action}. Please report a bug to PyTorch."

                )



        extern_file_contents = "\n".join(extern_modules) + "\n"

        self._write(".data/extern_modules", extern_file_contents)



    def _write_python_version(self):

        

        self._write(".data/python_version", platform.python_version())



    def close(self):

        

        self._execute_dependency_graph()

        self._write_python_version()



        self.script_module_serializer.write_files()

        self._finalize_zip()



    def _finalize_zip(self):

        

        del self.zip_file

        if self.buffer:

            self.buffer.flush()



    def _filename(self, package, resource):

        package_path = package.replace(".", "/")

        resource = _normalize_path(resource)

        return f"{package_path}/{resource}"



    def _can_implicitly_extern(self, module_name: str):

        top_level_package_name = module_name.partition(".")[0]

        return top_level_package_name == "torch" or (

            top_level_package_name not in _DISALLOWED_MODULES

            and is_stdlib_module(top_level_package_name)

        )



    def dependency_graph_string(self) -> str:

        

        return self.dependency_graph.to_dot()



    def _nodes_with_action_type(

        self, action: Optional[_ModuleProviderAction]

    ) -> list[str]:

        result = []

        for name, node_dict in self.dependency_graph.nodes.items():

            node_action = node_dict.get("action", None)

            if node_action == action and "is_pickle" not in node_dict:

                result.append(name)

        result.sort()

        return result



    def externed_modules(self) -> list[str]:

        

        return self._nodes_with_action_type(_ModuleProviderAction.EXTERN)



    def interned_modules(self) -> list[str]:

        

        return self._nodes_with_action_type(_ModuleProviderAction.INTERN)



    def mocked_modules(self) -> list[str]:

        

        return self._nodes_with_action_type(_ModuleProviderAction.MOCK)



    def denied_modules(self) -> list[str]:

        

        return self._nodes_with_action_type(_ModuleProviderAction.DENY)



    def get_rdeps(self, module_name: str) -> list[str]:

        

        if module_name in self.dependency_graph._pred.keys():

            return list(self.dependency_graph._pred[module_name].keys())

        else:

            return []



    def all_paths(self, src: str, dst: str) -> str:

        

        return self.dependency_graph.all_paths(src, dst)





                                                                           

                                                                      

_DISALLOWED_MODULES = ["sys", "io"]



_MOCK_IMPL = """\
from _mock import MockedObject
def __getattr__(attr: str):
    return MockedObject(__name__ + '.' + attr, _suppress_err=True)
"""





def _read_file(filename: str) -> str:

    with open(filename, "rb") as f:

        b = f.read()

        return b.decode("utf-8")

