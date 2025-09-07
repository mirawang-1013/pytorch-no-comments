                          

import copyreg

import difflib

import functools

import io

import os

import pickle

import re

import shutil

import struct

import sys

import tarfile

import tempfile

import threading

import warnings

from contextlib import closing, contextmanager

from enum import Enum

from typing import Any, Callable, cast, Generic, IO, Optional, TypeVar, Union

from typing_extensions import TypeAlias, TypeIs



import torch

import torch._weights_only_unpickler as _weights_only_unpickler

from torch._sources import get_source_lines_and_file

from torch._utils import _import_dotted_name

from torch.storage import _get_dtype_from_pickle_storage_type

from torch.types import FileLike, Storage





__all__ = [

    "SourceChangeWarning",

    "mkdtemp",

    "register_package",

    "check_module_version_greater_or_equal",

    "validate_cuda_device",

    "validate_hpu_device",

    "location_tag",

    "default_restore_location",

    "normalize_storage_type",

    "storage_to_tensor_type",

    "save",

    "load",

    "StorageType",

    "LoadEndianness",

    "get_crc32_options",

    "set_crc32_options",

    "get_default_load_endianness",

    "set_default_load_endianness",

    "get_default_mmap_options",

    "set_default_mmap_options",

    "clear_safe_globals",

    "get_safe_globals",

    "add_safe_globals",

    "safe_globals",

    "get_unsafe_globals_in_checkpoint",

    "skip_data",

]



DEFAULT_PROTOCOL = 2



LONG_SIZE = struct.Struct("=l").size

INT_SIZE = struct.Struct("=i").size

SHORT_SIZE = struct.Struct("=h").size



MAGIC_NUMBER = 0x1950A86A20F9469CFC6C

PROTOCOL_VERSION = 1001

STORAGE_KEY_SEPARATOR = ","



MAP_LOCATION: TypeAlias = Optional[

    Union[Callable[[Storage, str], Storage], torch.device, str, dict[str, str]]

]

STORAGE: TypeAlias = Union[Storage, torch.storage.TypedStorage, torch.UntypedStorage]



IS_WINDOWS = sys.platform == "win32"



UNSAFE_MESSAGE = (

    "In PyTorch 2.6, we changed the default value of the `weights_only` argument in `torch.load` "

    "from `False` to `True`. Re-running `torch.load` with `weights_only` set to `False` will likely succeed, "

    "but it can result in arbitrary code execution. Do it only if you got the file from a "

    "trusted source."

)



if not IS_WINDOWS:

    from mmap import MAP_PRIVATE, MAP_SHARED

else:

    MAP_SHARED, MAP_PRIVATE = None, None                            





def _default_to_weights_only(pickle_module):

    is_fbcode = not hasattr(torch.version, "git_version")

    return pickle_module is None and not is_fbcode





                                                                                  

                                                                           

                                                                                      

                                                                         

                                                                                        

class _SerializationLocal(threading.local):

    def __init__(self):

        super().__init__()

        self.map_location: Optional[MAP_LOCATION] = None

        self.skip_data: bool = False

        self.materialize_fake_tensors: bool = False





_serialization_tls = _SerializationLocal()





class SourceChangeWarning(Warning):

    pass





@contextmanager

def mkdtemp():

    path = tempfile.mkdtemp()

    try:

        yield path

    finally:

        shutil.rmtree(path)





_package_registry: list[

    tuple[

        int,

        Callable[[STORAGE], Optional[str]],

        Callable[[STORAGE, str], Optional[STORAGE]],

    ]

] = []





class LoadEndianness(Enum):

    NATIVE = 1

    LITTLE = 2

    BIG = 3





def get_default_load_endianness() -> Optional[LoadEndianness]:

    

    from torch.utils.serialization import config



    return config.load.endianness





def set_default_load_endianness(endianness):

    

    if not isinstance(endianness, LoadEndianness) and endianness is not None:

        raise TypeError("Invalid argument type in function set_default_load_endianness")

    from torch.utils.serialization import config



    config.load.endianness = endianness





def get_crc32_options() -> bool:

    

    from torch.utils.serialization import config



    return config.save.compute_crc32





def set_crc32_options(compute_crc32: bool):

    

    from torch.utils.serialization import config



    config.save.compute_crc32 = compute_crc32





def get_default_mmap_options() -> Optional[int]:

    

    from torch.utils.serialization import config



    return config.load.mmap_flags





def _get_storage_alignment() -> int:

    

    from torch.utils.serialization import config



    return config.save.storage_alignment





class set_default_mmap_options:

    



    def __init__(self, flags: int) -> None:

        if IS_WINDOWS:

            raise RuntimeError(

                "Changing the default mmap options is currently not supported for Windows"

            )

        if flags != MAP_PRIVATE and flags != MAP_SHARED:

            raise ValueError(

                "Invalid argument in function set_default_mmap_options, "

                f"expected mmap.MAP_PRIVATE or mmap.MAP_SHARED, but got {flags}"

            )

                       

        from torch.utils.serialization import config



        self.prev = config.load.mmap_flags

        config.load.mmap_flags = flags



    def __enter__(self) -> None:

        pass



    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:

        from torch.utils.serialization import config



        config.load.mmap_flags = self.prev





def clear_safe_globals() -> None:

    

    _weights_only_unpickler._clear_safe_globals()





def get_safe_globals() -> list[Union[Callable, tuple[Callable, str]]]:

    

    return _weights_only_unpickler._get_safe_globals()





def add_safe_globals(safe_globals: list[Union[Callable, tuple[Callable, str]]]) -> None:

    

    _weights_only_unpickler._add_safe_globals(safe_globals)





class safe_globals(_weights_only_unpickler._safe_globals):

    





def get_unsafe_globals_in_checkpoint(f: FileLike) -> list[str]:

    

    default_safe_globals_strings = set(

        _weights_only_unpickler._get_allowed_globals().keys()

    )

    user_safe_global_strings = set(

        _weights_only_unpickler._get_user_allowed_globals().keys()

    )

    safe_global_strings = default_safe_globals_strings.union(user_safe_global_strings)



    with _open_file_like(f, "rb") as opened_file:

        if not _is_zipfile(opened_file):

            raise ValueError("Expected input to be a checkpoint returned by torch.save")

        with _open_zipfile_reader(opened_file) as zip_file:

            if _is_torchscript_zip(zip_file):

                raise ValueError(

                    "Expected input to be a checkpoint returned by torch.save but got a torchscript checkpoint"

                )

            data_file = io.BytesIO(zip_file.get_record("data.pkl"))

            all_globals = _weights_only_unpickler.get_globals_in_pkl(data_file)

            return list(all_globals.difference(safe_global_strings))





class skip_data:

    



    def __init__(self, materialize_fake_tensors: bool = False):

        self.materialize_fake_tensors = materialize_fake_tensors



    def __enter__(self):

        global _serialization_tls

        self._old_skip_data = _serialization_tls.skip_data

        self._old_materialize_fake_tensors = _serialization_tls.materialize_fake_tensors

        _serialization_tls.skip_data = True

        _serialization_tls.materialize_fake_tensors = self.materialize_fake_tensors



    def __exit__(self, type, value, tb):

        global _serialization_tls

        _serialization_tls.skip_data = self._old_skip_data

        _serialization_tls.materialize_fake_tensors = self._old_materialize_fake_tensors





def _is_zipfile(f) -> bool:

                                                                  

                                                                              

                                                                             

                                                                       

                                                    

                                     



    start = f.tell()

                                                                       

    local_header_magic_number = b"PK\x03\x04"

    read_bytes = f.read(len(local_header_magic_number))

    f.seek(start)

    return read_bytes == local_header_magic_number





def register_package(

    priority: int,

    tagger: Callable[[STORAGE], Optional[str]],

    deserializer: Callable[[STORAGE, str], Optional[STORAGE]],

):

    

    queue_elem = (priority, tagger, deserializer)

    _package_registry.append(queue_elem)

    _package_registry.sort()





def check_module_version_greater_or_equal(

    module,

    req_version_tuple,

    error_if_malformed=True,

):

    

    try:

        version_strs = module.__version__.split(".")

                                                                               

        module_version = tuple(

            type(req_field)(version_strs[idx])

            for idx, req_field in enumerate(req_version_tuple)

        )

        requirement_is_met = module_version >= req_version_tuple



    except Exception as e:

        message = (

            f"'{module.__name__}' module version string is malformed '{module.__version__}' and cannot be compared"

            f" with tuple {str(req_version_tuple)}"

        )

        if error_if_malformed:

            raise RuntimeError(message) from e

        else:

            warnings.warn(message + ", but continuing assuming that requirement is met")

            requirement_is_met = True



    return requirement_is_met





def _cpu_tag(obj):

    if obj.device.type == "cpu":

        return "cpu"





def _mps_tag(obj):

    if obj.device.type == "mps":

        return "mps"





def _meta_tag(obj):

    if obj.device.type == "meta":

        return "meta"





def _backend_tag(backend_name, obj):

    if backend_name == "privateuse1":

        backend_name = torch._C._get_privateuse1_backend_name()

    if obj.device.type == backend_name:

        if obj.device.index is None:

            return backend_name

        else:

            return backend_name + ":" + str(obj.device.index)





def _cpu_deserialize(obj, location):

    if location == "cpu":

        return obj





def _mps_deserialize(obj, location):

    if location.startswith("mps"):

        return obj.mps()





def _meta_deserialize(obj, location):

    if location == "meta":

        return torch.UntypedStorage(obj.nbytes(), device="meta")





def _validate_device(location, backend_name):

    

    if not hasattr(torch, backend_name):

        raise RuntimeError(

            f"The {backend_name.upper()} device module is not registered. "

            "If you are running on a CPU-only machine, "

            "please use torch.load with map_location=torch.device('cpu') "

            "to map your storages to the CPU."

        )

    device_module = getattr(torch, backend_name)

    if hasattr(device_module, "_utils") and hasattr(

        device_module._utils, "_get_device_index"

    ):

        device_index = device_module._utils._get_device_index(location, True)

        device = torch.device(backend_name, device_index)

    else:

        device = torch.device(location)

        device_index = device.index if device.index else 0

    if hasattr(device_module, "is_available") and not device_module.is_available():

        raise RuntimeError(

            f"Attempting to deserialize object on a {backend_name.upper()} "

            f"device but torch.{backend_name}.is_available() is False. "

            "If you are running on a CPU-only machine, "

            "please use torch.load with map_location=torch.device('cpu') "

            "to map your storages to the CPU."

        )

    if hasattr(device_module, "device_count"):

        device_count = device_module.device_count()

        if device_index >= device_count:

            raise RuntimeError(

                f"Attempting to deserialize object on {backend_name.upper()} device "

                f"{device_index} but torch.{backend_name}.device_count() is {device_count}. "

                "Please use torch.load with map_location to map your storages "

                "to an existing device."

            )

    return device





def validate_cuda_device(location):

    return _validate_device(location, "cuda").index





def validate_hpu_device(location):

    return _validate_device(location, "hpu").index





def _deserialize(backend_name, obj, location):

    if backend_name == "privateuse1":

        backend_name = torch._C._get_privateuse1_backend_name()

    if location.startswith(backend_name):

        device = _validate_device(location, backend_name)

        return obj.to(device=device)





register_package(10, _cpu_tag, _cpu_deserialize)

register_package(

    20,

    functools.partial(_backend_tag, "cuda"),

    functools.partial(_deserialize, "cuda"),

)

register_package(21, _mps_tag, _mps_deserialize)

register_package(22, _meta_tag, _meta_deserialize)

register_package(

    23,

    functools.partial(_backend_tag, "privateuse1"),

    functools.partial(_deserialize, "privateuse1"),

)

register_package(

    24,

    functools.partial(_backend_tag, "hpu"),

    functools.partial(_deserialize, "hpu"),

)

register_package(

    25,

    functools.partial(_backend_tag, "xpu"),

    functools.partial(_deserialize, "xpu"),

)





def location_tag(

    storage: Union[Storage, torch.storage.TypedStorage, torch.UntypedStorage],

):

    for _, tagger, _ in _package_registry:

        location = tagger(storage)

        if location:

            return location

    raise RuntimeError(

        "don't know how to determine data location of " + torch.typename(storage)

    )





def default_restore_location(storage, location):

    

    for _, _, fn in _package_registry:

        result = fn(storage, location)

        if result is not None:

            return result

    raise RuntimeError(

        "don't know how to restore data location of "

        + torch.typename(storage)

        + " (tagged with "

        + location

        + ")"

    )





def normalize_storage_type(storage_type):

    return getattr(torch, storage_type.__name__)





def storage_to_tensor_type(storage):

    storage_type = type(storage)

    module = _import_dotted_name(storage_type.__module__)

    return getattr(module, storage_type.__name__.replace("Storage", "Tensor"))





def _is_path(name_or_buffer: object) -> TypeIs[Union[str, os.PathLike]]:

    return isinstance(name_or_buffer, (str, os.PathLike))





T = TypeVar("T")





class _opener(Generic[T]):

    def __init__(self, file_like: T) -> None:

        self.file_like: T = file_like



    def __enter__(self):

        return self.file_like



    def __exit__(self, *args):

        pass





class _open_file(_opener[IO[bytes]]):

    def __init__(self, name: Union[str, os.PathLike[str]], mode: str) -> None:

        super().__init__(open(name, mode))



    def __exit__(self, *args):

        self.file_like.close()





class _open_buffer_reader(_opener[IO[bytes]]):

    def __init__(self, buffer: IO[bytes]) -> None:

        super().__init__(buffer)

        _check_seekable(buffer)





class _open_buffer_writer(_opener[IO[bytes]]):

    def __exit__(self, *args):

        self.file_like.flush()





def _open_file_like(name_or_buffer: FileLike, mode: str) -> _opener[IO[bytes]]:

    if _is_path(name_or_buffer):

        return _open_file(name_or_buffer, mode)

    else:

        if "w" in mode:

            return _open_buffer_writer(name_or_buffer)

        elif "r" in mode:

            return _open_buffer_reader(name_or_buffer)

        else:

            raise RuntimeError(f"Expected 'r' or 'w' in mode but got {mode}")





class _open_zipfile_reader(_opener[torch._C.PyTorchFileReader]):

    def __init__(self, name_or_buffer: Union[str, IO[bytes]]) -> None:

        super().__init__(torch._C.PyTorchFileReader(name_or_buffer))





class _open_zipfile_writer_file(_opener[torch._C.PyTorchFileWriter]):

    def __init__(self, name: str) -> None:

        self.file_stream = None

        self.name = name

        try:

            self.name.encode("ascii")

        except UnicodeEncodeError:

                                                             

                                                                        

                                       

            self.file_stream = io.FileIO(self.name, mode="w")

            super().__init__(

                torch._C.PyTorchFileWriter(

                    self.file_stream, get_crc32_options(), _get_storage_alignment()

                )

            )

        else:

            super().__init__(

                torch._C.PyTorchFileWriter(

                    self.name, get_crc32_options(), _get_storage_alignment()

                )

            )



    def __exit__(self, *args) -> None:

        self.file_like.write_end_of_file()

        if self.file_stream is not None:

            self.file_stream.close()





class _open_zipfile_writer_buffer(_opener[torch._C.PyTorchFileWriter]):

    def __init__(self, buffer: IO[bytes]) -> None:

        if not callable(getattr(buffer, "write", None)):

            msg = f"Buffer of {str(type(buffer)).strip('<>')} has no callable attribute 'write'"

            if not hasattr(buffer, "write"):

                raise AttributeError(msg)

            raise TypeError(msg)

        self.buffer = buffer

        super().__init__(

            torch._C.PyTorchFileWriter(

                buffer, get_crc32_options(), _get_storage_alignment()

            )

        )



    def __exit__(self, *args) -> None:

        self.file_like.write_end_of_file()

        self.buffer.flush()





def _open_zipfile_writer(name_or_buffer: Union[str, IO[bytes]]) -> _opener:

    container: type[_opener]

    if _is_path(name_or_buffer):

        container = _open_zipfile_writer_file

    else:

        container = _open_zipfile_writer_buffer

    return container(name_or_buffer)                          





def _is_compressed_file(f) -> bool:

    compress_modules = ["gzip"]

    try:

        return f.__module__ in compress_modules

    except AttributeError:

        return False





def _should_read_directly(f):

    

    if _is_compressed_file(f):

        return False

    try:

        return f.fileno() >= 0

    except io.UnsupportedOperation:

        return False

    except AttributeError:

        return False





def _check_seekable(f) -> bool:

    def raise_err_msg(patterns, e):

        for p in patterns:

            if p in str(e):

                msg = (

                    str(e)

                    + ". You can only torch.load from a file that is seekable."

                    + " Please pre-load the data into a buffer like io.BytesIO and"

                    + " try to load from it instead."

                )

                raise type(e)(msg)

        raise e



    try:

        f.seek(f.tell())

        return True

    except (io.UnsupportedOperation, AttributeError) as e:

        raise_err_msg(["seek", "tell"], e)

    return False





def _check_dill_version(pickle_module) -> None:

    

    if pickle_module is not None and pickle_module.__name__ == "dill":

        required_dill_version = (0, 3, 1)

        if not check_module_version_greater_or_equal(

            pickle_module, required_dill_version, False

        ):

            raise ValueError(

                (

                    "'torch' supports dill >= {}, but you have dill {}."

                    " Please upgrade dill or switch to 'pickle'"

                ).format(

                    ".".join([str(num) for num in required_dill_version]),

                    pickle_module.__version__,

                )

            )





def _check_save_filelike(f):

    if not _is_path(f) and not hasattr(f, "write"):

        raise AttributeError(

            "expected 'f' to be string, path, or a file-like object with "

            "a 'write' attribute"

        )





def save(

    obj: object,

    f: FileLike,

    pickle_module: Any = pickle,

    pickle_protocol: int = DEFAULT_PROTOCOL,

    _use_new_zipfile_serialization: bool = True,

    _disable_byteorder_record: bool = False,

) -> None:

                                                                

                                                                                 

                                                                               

                                                                         



    

    torch._C._log_api_usage_once("torch.save")

    _check_dill_version(pickle_module)

    _check_save_filelike(f)



    if isinstance(f, (str, os.PathLike)):

        f = os.fspath(f)



    if _use_new_zipfile_serialization:

        with _open_zipfile_writer(f) as opened_zipfile:

            _save(

                obj,

                opened_zipfile,

                pickle_module,

                pickle_protocol,

                _disable_byteorder_record,

            )

            return

    else:

        global _serialization_tls

        if _serialization_tls.skip_data:

            raise RuntimeError(

                "Cannot use skip_data=True with _use_new_zipfile_serialization=False"

            )

        with _open_file_like(f, "wb") as opened_file:

            _legacy_save(obj, opened_file, pickle_module, pickle_protocol)





def _legacy_save(obj, f, pickle_module, pickle_protocol) -> None:

    import torch.nn as nn



    serialized_container_types = {}

    serialized_storages: dict[str, tuple[torch.UntypedStorage, torch.dtype]] = {}



                                                                             

                                                                            

                                                                         

                                                     

    storage_dtypes: dict[int, torch.dtype] = {}



    def persistent_id(obj: Any) -> Optional[tuple]:

                                                                            

                                                                                

             

                                                                                                

                                                                               

        if isinstance(obj, type) and issubclass(obj, nn.Module):

            if obj in serialized_container_types:

                return None

            serialized_container_types[obj] = True

            source_file = source = None

            try:

                source_lines, _, source_file = get_source_lines_and_file(obj)

                source = "".join(source_lines)

            except (

                Exception

            ):                                                              

                warnings.warn(

                    "Couldn't retrieve source code for container of "

                    "type " + obj.__name__ + ". It won't be checked "

                    "for correctness upon loading."

                )

            return ("module", obj, source_file, source)



        if isinstance(obj, torch.storage.TypedStorage) or torch.is_storage(obj):

            storage: torch.UntypedStorage



            if isinstance(obj, torch.storage.TypedStorage):

                                                                           

                                

                storage = obj._untyped_storage

                storage_dtype = obj.dtype

                storage_type_str = obj._pickle_storage_type()

                storage_type = getattr(torch, storage_type_str)

                dtype = obj.dtype

                storage_numel = obj._size()



            elif isinstance(obj, torch.UntypedStorage):

                storage = obj

                storage_dtype = torch.uint8

                storage_type = normalize_storage_type(type(obj))

                dtype = torch.uint8

                storage_numel = storage.nbytes()

            else:

                raise TypeError(f"type not recognized: {type(obj)}")



                                                                           

                                                                              

                                                     

            if storage.data_ptr() != 0:

                if storage.data_ptr() in storage_dtypes:

                    if storage_dtype != storage_dtypes[storage.data_ptr()]:

                        raise RuntimeError(

                            "Cannot save multiple tensors or storages that "

                            "view the same data as different types"

                        )

                else:

                    storage_dtypes[storage.data_ptr()] = storage_dtype



            view_metadata: Optional[tuple[str, int, int]]



                                                                            

                                                                               

            offset = 0

            storage_key = str(storage._cdata)

            location = location_tag(storage)



                                                                            

                                                                             

                                                                              

                                                                          

                                                                             

                                                                             

                                                                               

                                                                             

                                                                               

                                                                          

                                                                             

                                                                             

                                                                                

                                                                               

                                                                          

                                                                            

                                                                    

                                                                           

                                                                           

                                                                             

                                                                      

                                                                          

                                                                      

                                                                               

                                                                               

                                                                             

                                                                            

                                      



            if storage_key not in serialized_storages:

                serialized_storages[storage_key] = (storage, dtype)

            is_view = storage._cdata != storage._cdata

            if is_view:

                view_metadata = (str(storage._cdata), offset, storage.nbytes())

            else:

                view_metadata = None



            res = (

                "storage",

                storage_type,

                storage_key,

                location,

                storage_numel,

                view_metadata,

            )

            return res

        return None



    sys_info = {

        "protocol_version": PROTOCOL_VERSION,

        "little_endian": sys.byteorder == "little",

        "type_sizes": {

            "short": SHORT_SIZE,

            "int": INT_SIZE,

            "long": LONG_SIZE,

        },

    }



    pickle_module.dump(MAGIC_NUMBER, f, protocol=pickle_protocol)

    pickle_module.dump(PROTOCOL_VERSION, f, protocol=pickle_protocol)

    pickle_module.dump(sys_info, f, protocol=pickle_protocol)



    class PyTorchLegacyPickler(pickle_module.Pickler):

        def persistent_id(self, obj):

            return persistent_id(obj)



    pickler = PyTorchLegacyPickler(f, protocol=pickle_protocol)

    pickler.dump(obj)



    serialized_storage_keys = sorted(serialized_storages.keys())

    pickle_module.dump(serialized_storage_keys, f, protocol=pickle_protocol)

    f.flush()

    for key in serialized_storage_keys:

        storage, dtype = serialized_storages[key]

        storage._write_file(

            f, _should_read_directly(f), True, torch._utils._element_size(dtype)

        )





def _save(

    obj,

    zip_file,

    pickle_module,

    pickle_protocol,

    _disable_byteorder_record,

):

    serialized_storages: dict[str, torch.storage.UntypedStorage] = {}

    id_map: dict[int, str] = {}



                                                                             

                                                                            

                                                                         

                                                     

    storage_dtypes: dict[int, torch.dtype] = {}



    def persistent_id(obj):

                                                                            

                                                                                

             

                                                                                                

                                                                               

        if isinstance(obj, torch.storage.TypedStorage) or torch.is_storage(obj):

            if isinstance(obj, torch.storage.TypedStorage):

                                                                           

                                

                storage = obj._untyped_storage

                storage_dtype = obj.dtype

                storage_type_str = obj._pickle_storage_type()

                storage_type = getattr(torch, storage_type_str)

                storage_numel = obj._size()



            else:

                storage = obj

                storage_dtype = torch.uint8

                storage_type = normalize_storage_type(type(obj))

                storage_numel = storage.nbytes()



                                                                           

                                                                              

                                                     

            if str(storage.device) != "meta" and storage.data_ptr() != 0:

                if storage.data_ptr() in storage_dtypes:

                    if storage_dtype != storage_dtypes[storage.data_ptr()]:

                        raise RuntimeError(

                            "Cannot save multiple tensors or storages that "

                            "view the same data as different types"

                        )

                else:

                    storage_dtypes[storage.data_ptr()] = storage_dtype



            storage_key = id_map.setdefault(storage._cdata, str(len(id_map)))

            if hasattr(obj, "_fake_device") and obj._fake_device is not None:

                location = str(obj._fake_device)

            else:

                location = location_tag(storage)

            serialized_storages[storage_key] = storage



            return ("storage", storage_type, storage_key, location, storage_numel)



        return None



                                     

    data_buf = io.BytesIO()



    class PyTorchPickler(pickle_module.Pickler):                              

        def persistent_id(self, obj):

            return persistent_id(obj)



    pickler = PyTorchPickler(data_buf, protocol=pickle_protocol)

    pickler.dump(obj)

    data_value = data_buf.getvalue()

    zip_file.write_record("data.pkl", data_value, len(data_value))

                                      

                                                                          

                                                                               

                                                                         

                               

    zip_file.write_record(".format_version", "1", len("1"))

    storage_alignment = str(_get_storage_alignment())

    zip_file.write_record(

        ".storage_alignment", storage_alignment, len(storage_alignment)

    )



                             

    if not _disable_byteorder_record:

        if sys.byteorder not in ["little", "big"]:

            raise ValueError("Unknown endianness type: " + sys.byteorder)



        zip_file.write_record("byteorder", sys.byteorder, len(sys.byteorder))



                                                                                

    for key in serialized_storages.keys():

        name = f"data/{key}"

        storage = serialized_storages[key]

        num_bytes = storage.nbytes()

        global _serialization_tls

        if _serialization_tls.skip_data:

            zip_file.write_record_metadata(name, num_bytes)

        else:

                                                                                 

                                                                                 

                                              

            if storage.device.type != "cpu":

                from torch.utils.serialization import config



                if (

                    config.save.use_pinned_memory_for_d2h

                    and (

                        acc := torch.accelerator.current_accelerator(

                            check_available=True

                        )

                    )

                    is not None

                    and acc.type == storage.device.type

                ):

                    new_storage = torch.empty(

                        num_bytes, dtype=torch.uint8, device="cpu", pin_memory=True

                    ).untyped_storage()

                    new_storage.copy_(storage)

                    torch.accelerator.current_stream(storage.device.index).synchronize()

                    storage = new_storage

                else:

                    storage = storage.cpu()

                                                                                 

            zip_file.write_record(name, storage, num_bytes)





def load(

    f: FileLike,

    map_location: MAP_LOCATION = None,

    pickle_module: Any = None,

    *,

    weights_only: Optional[bool] = None,

    mmap: Optional[bool] = None,

    **pickle_load_args: Any,

) -> Any:

                                                                

                                                                                 

                                                                               

                                                                         



    

    torch._C._log_api_usage_once("torch.load")

    DOCS_MESSAGE = (

        "\n\nCheck the documentation of torch.load to learn more about types accepted by default with "

        "weights_only https://pytorch.org/docs/stable/generated/torch.load.html."

    )



    def _get_wo_message(message: str) -> str:

        unsafe_global_pattern = r"GLOBAL (\S+) was not an allowed global by default."

        has_unsafe_global = re.search(unsafe_global_pattern, message) is not None

        blocklist_pattern = r"whose module (\S+) is blocked"

        has_blocklist = re.search(blocklist_pattern, message) is not None

        import_pattern = r"(\S+) must be (\S+) to load"

        has_import = re.search(import_pattern, message) is not None

        if has_unsafe_global:

            updated_message = (

                "Weights only load failed. This file can still be loaded, to do so you have two options, "

                "\033[1mdo those steps only if you trust the source of the checkpoint\033[0m. "

                f"\n\t(1) {UNSAFE_MESSAGE}\n\t(2) Alternatively, to load with `weights_only=True` please check "

                "the recommended steps in the following error message.\n\tWeightsUnpickler error: "

                + message

            )

        else:

            if has_import:

                return f"Weights only load failed. {message}\n {UNSAFE_MESSAGE}\n"

            else:

                updated_message = f"Weights only load failed. {UNSAFE_MESSAGE}\n"

                if not has_blocklist:

                    updated_message += (

                        "Please file an issue with the following so that we can make "

                        "`weights_only=True` compatible with your use case: WeightsUnpickler error: "

                    )

            updated_message += "\n\n" + message

        return updated_message + DOCS_MESSAGE



    weights_only_not_set = weights_only is None



    if weights_only_not_set:

        weights_only = _default_to_weights_only(pickle_module)



    true_values = ["1", "y", "yes", "true"]

                                                                                       

    force_weights_only_load = (

        os.getenv("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "0") in true_values

    )

    force_no_weights_only_load = (

        os.getenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "0") in true_values

    )



    if force_weights_only_load and force_no_weights_only_load:

        raise RuntimeError(

            "Only one of `TORCH_FORCE_WEIGHTS_ONLY_LOAD` or `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` "

            "should be set, but both were set."

        )

    elif force_weights_only_load:

        weights_only = True

    elif force_no_weights_only_load:

                                                                                                            

        if weights_only_not_set:

            warnings.warn(

                "Environment variable TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD detected, since the"

                "`weights_only` argument was not explicitly passed to `torch.load`, forcing weights_only=False.",

                UserWarning,

                stacklevel=2,

            )

            weights_only = False



    if weights_only:

        if pickle_module is not None:

            raise RuntimeError(

                "Can not safely load weights when explicit pickle_module is specified"

            )

    else:

        if pickle_module is None:

            pickle_module = pickle



                                         

    if mmap is None:

        from torch.utils.serialization import config



        mmap = config.load.mmap



    _check_dill_version(pickle_module)



    if "encoding" not in pickle_load_args.keys():

        pickle_load_args["encoding"] = "utf-8"



    with _open_file_like(f, "rb") as opened_file:

        if _is_zipfile(opened_file):

                                                                               

                                                                            

                                                  

            orig_position = opened_file.tell()

            overall_storage = None

            with _open_zipfile_reader(opened_file) as opened_zipfile:

                if _is_torchscript_zip(opened_zipfile):

                    warnings.warn(

                        "'torch.load' received a zip file that looks like a TorchScript archive"

                        " dispatching to 'torch.jit.load' (call 'torch.jit.load' directly to"

                        " silence this warning)",

                        UserWarning,

                    )

                    if weights_only:

                        raise RuntimeError(

                            "Cannot use ``weights_only=True`` with TorchScript archives passed to "

                            "``torch.load``. " + UNSAFE_MESSAGE

                        )

                    opened_file.seek(orig_position)

                    return torch.jit.load(opened_file, map_location=map_location)

                if mmap:

                    if not _is_path(f):

                        raise ValueError(

                            "f must be a file path in order to use the mmap argument"

                        )

                    size = os.path.getsize(f)

                    if not IS_WINDOWS:

                        shared = get_default_mmap_options() == MAP_SHARED

                    else:

                        shared = False

                    overall_storage = torch.UntypedStorage.from_file(

                        os.fspath(f), shared, size

                    )

                if weights_only:

                    try:

                        return _load(

                            opened_zipfile,

                            map_location,

                            _weights_only_unpickler,

                            overall_storage=overall_storage,

                            **pickle_load_args,

                        )

                    except pickle.UnpicklingError as e:

                        raise pickle.UnpicklingError(_get_wo_message(str(e))) from None

                return _load(

                    opened_zipfile,

                    map_location,

                    pickle_module,

                    overall_storage=overall_storage,

                    **pickle_load_args,

                )

        if mmap:

            f_name = "" if not isinstance(f, str) else f"{f}, "

            raise RuntimeError(

                "mmap can only be used with files saved with "

                f"`torch.save({f_name}_use_new_zipfile_serialization=True), "

                "please torch.save your checkpoint with this option in order to use mmap."

            )

        if weights_only:

            try:

                return _legacy_load(

                    opened_file,

                    map_location,

                    _weights_only_unpickler,

                    **pickle_load_args,

                )

            except pickle.UnpicklingError as e:

                raise pickle.UnpicklingError(_get_wo_message(str(e))) from None

        return _legacy_load(

            opened_file, map_location, pickle_module, **pickle_load_args

        )





                                                        

                       

def _get_layout(name):

    

    cache = _get_layout.cache                              

    if not cache:

        for v in torch.__dict__.values():

            if isinstance(v, torch.layout):

                cache[str(v)] = v

    return cache[name]





                                                                                                            

_get_layout.cache = {}                              

copyreg.pickle(torch.layout, lambda obj: (_get_layout, (str(obj),)))





def _legacy_load(f, map_location, pickle_module, **pickle_load_args):

    deserialized_objects: dict[int, Any] = {}



    restore_location = _get_restore_location(map_location)



    class UnpicklerWrapper(pickle_module.Unpickler):                              

        def find_class(self, mod_name, name):

            if type(name) is str and "Storage" in name:

                try:

                    return StorageType(name)

                except KeyError:

                    pass

            return super().find_class(mod_name, name)



    def _check_container_source(container_type, source_file, original_source):

        try:

            current_source = "".join(get_source_lines_and_file(container_type)[0])

        except Exception:                                                              

            warnings.warn(

                "Couldn't retrieve source code for container of "

                "type " + container_type.__name__ + ". It won't be checked "

                "for correctness upon loading."

            )

            return

        if original_source != current_source:

            if container_type.dump_patches:

                file_name = container_type.__name__ + ".patch"

                diff = difflib.unified_diff(

                    current_source.split("\n"),

                    original_source.split("\n"),

                    source_file,

                    source_file,

                    lineterm="",

                )

                lines = "\n".join(diff)

                try:

                    with open(file_name, "a+") as f:

                        file_size = f.seek(0, 2)

                        f.seek(0)

                        if file_size == 0:

                            f.write(lines)

                        elif file_size != len(lines) or f.read() != lines:

                            raise OSError

                    msg = (

                        "Saved a reverse patch to " + file_name + ". "

                        "Run `patch -p0 < " + file_name + "` to revert your "

                        "changes."

                    )

                except OSError:

                    msg = (

                        "Tried to save a patch, but couldn't create a "

                        "writable file " + file_name + ". Make sure it "

                        "doesn't exist and your working directory is "

                        "writable."

                    )

            else:

                msg = (

                    "you can retrieve the original source code by "

                    "accessing the object's source attribute or set "

                    "`torch.nn.Module.dump_patches = True` and use the "

                    "patch tool to revert the changes."

                )

            msg = f"source code of class '{torch.typename(container_type)}' has changed. {msg}"

            warnings.warn(msg, SourceChangeWarning)



    def legacy_load(f):

        deserialized_objects: dict[int, Any] = {}



        def persistent_load(saved_id):

            if isinstance(saved_id, tuple):

                                                                     

                if all(saved_id[1:]):

                    _check_container_source(*saved_id)

                return saved_id[0]

            return deserialized_objects[int(saved_id)]



        with (

            closing(

                tarfile.open(fileobj=f, mode="r:", format=tarfile.PAX_FORMAT)

            ) as tar,

            mkdtemp() as tmpdir,

        ):

            if pickle_module is _weights_only_unpickler:

                raise RuntimeError(

                    "Cannot use ``weights_only=True`` with files saved in the "

                    "legacy .tar format. " + UNSAFE_MESSAGE

                )

            tar.extract("storages", path=tmpdir)

            with open(os.path.join(tmpdir, "storages"), "rb", 0) as f:

                num_storages = pickle_module.load(f, **pickle_load_args)

                for _ in range(num_storages):

                    args = pickle_module.load(f, **pickle_load_args)

                    key, location, storage_type = args

                    dtype = storage_type._dtype

                    obj = cast(Storage, torch.UntypedStorage)._new_with_file(

                        f, torch._utils._element_size(dtype)

                    )

                    obj = restore_location(obj, location)

                                                                            

                                                     

                    deserialized_objects[key] = torch.storage.TypedStorage(

                        wrap_storage=obj, dtype=dtype, _internal=True

                    )



                storage_views = pickle_module.load(f, **pickle_load_args)

                for target_cdata, root_cdata, offset, numel in storage_views:

                    root = deserialized_objects[root_cdata]

                    element_size = torch._utils._element_size(root.dtype)

                    offset_bytes = offset * element_size

                                                                            

                                                     

                    deserialized_objects[target_cdata] = torch.storage.TypedStorage(

                        wrap_storage=root._untyped_storage[

                            offset_bytes : offset_bytes + numel * element_size

                        ],

                        dtype=root.dtype,

                        _internal=True,

                    )



            tar.extract("tensors", path=tmpdir)

            with open(os.path.join(tmpdir, "tensors"), "rb", 0) as f:

                num_tensors = pickle_module.load(f, **pickle_load_args)

                for _ in range(num_tensors):

                    args = pickle_module.load(f, **pickle_load_args)

                    key, storage_id, _original_tensor_type = args

                    storage = deserialized_objects[storage_id]

                    (ndim,) = struct.unpack("<i", f.read(4))

                                                                                

                    f.read(4)

                    numel = struct.unpack(f"<{ndim}q", f.read(8 * ndim))

                    stride = struct.unpack(f"<{ndim}q", f.read(8 * ndim))

                    (storage_offset,) = struct.unpack("<q", f.read(8))

                    tensor = torch.empty((0,), dtype=storage.dtype).set_(

                        storage._untyped_storage, storage_offset, numel, stride

                    )

                    deserialized_objects[key] = tensor



            pickle_file = tar.extractfile("pickle")

            unpickler = UnpicklerWrapper(pickle_file, **pickle_load_args)

            unpickler.persistent_load = persistent_load

            result = unpickler.load()

            return result



    deserialized_objects = {}



    def persistent_load(saved_id):

        assert isinstance(saved_id, tuple)

        typename = _maybe_decode_ascii(saved_id[0])

        data = saved_id[1:]



        if typename == "module":

                                                                 

            if all(data[1:]):

                _check_container_source(*data)

            return data[0]

        elif typename == "storage":

            storage_type, root_key, location, numel, view_metadata = data

            location = _maybe_decode_ascii(location)

            dtype = storage_type.dtype



            nbytes = numel * torch._utils._element_size(dtype)



            if root_key not in deserialized_objects:

                if torch._guards.active_fake_mode() is not None:

                    obj = cast(Storage, torch.UntypedStorage(nbytes, device="meta"))

                elif _serialization_tls.skip_data:

                    obj = cast(Storage, torch.UntypedStorage(nbytes))

                    obj = restore_location(obj, location)

                else:

                    obj = cast(Storage, torch.UntypedStorage(nbytes))

                    obj._torch_load_uninitialized = True

                    obj = restore_location(obj, location)

                                                                        

                                                 

                typed_storage = torch.storage.TypedStorage(

                    wrap_storage=obj, dtype=dtype, _internal=True

                )

                deserialized_objects[root_key] = typed_storage

            else:

                typed_storage = deserialized_objects[root_key]

                if typed_storage._data_ptr() == 0:

                    typed_storage = torch.storage.TypedStorage(

                        device=typed_storage._untyped_storage.device,

                        dtype=dtype,

                        _internal=True,

                    )



            if view_metadata is not None:

                view_key, offset, view_size = view_metadata

                offset_bytes = offset * torch._utils._element_size(dtype)

                view_size_bytes = view_size * torch._utils._element_size(dtype)

                if view_key not in deserialized_objects:

                                                                            

                                                     

                    deserialized_objects[view_key] = torch.storage.TypedStorage(

                        wrap_storage=typed_storage._untyped_storage[

                            offset_bytes : offset_bytes + view_size_bytes

                        ],

                        dtype=dtype,

                        _internal=True,

                    )

                res = deserialized_objects[view_key]



            else:

                res = typed_storage

            return res

        else:

            raise RuntimeError(f"Unknown saved id type: {saved_id[0]}")



    _check_seekable(f)

    f_should_read_directly = _should_read_directly(f)



    if f_should_read_directly and f.tell() == 0:

                                                  

                                                                          

        try:

            return legacy_load(f)

        except tarfile.TarError:

            if _is_zipfile(f):

                                                                                          

                raise RuntimeError(

                    f"{f.name} is a zip archive (did you mean to use torch.jit.load()?)"

                ) from None

                                                             

            f.seek(0)



    magic_number = pickle_module.load(f, **pickle_load_args)

    if magic_number != MAGIC_NUMBER:

        raise RuntimeError("Invalid magic number; corrupt file?")

    protocol_version = pickle_module.load(f, **pickle_load_args)

    if protocol_version != PROTOCOL_VERSION:

        raise RuntimeError(f"Invalid protocol version: {protocol_version}")



    _sys_info = pickle_module.load(f, **pickle_load_args)

    unpickler = UnpicklerWrapper(f, **pickle_load_args)

    unpickler.persistent_load = persistent_load

    result = unpickler.load()



    deserialized_storage_keys = pickle_module.load(f, **pickle_load_args)



    if torch._guards.active_fake_mode() is None and not _serialization_tls.skip_data:

        offset = f.tell() if f_should_read_directly else None

        for key in deserialized_storage_keys:

            assert key in deserialized_objects

            typed_storage = deserialized_objects[key]

            typed_storage._untyped_storage._set_from_file(

                f,

                offset,

                f_should_read_directly,

                torch._utils._element_size(typed_storage.dtype),

            )

            if offset is not None:

                offset = f.tell()



    torch._utils._validate_loaded_sparse_tensors()



    return result





def _maybe_decode_ascii(bytes_str: Union[bytes, str]) -> str:

                                                                          

                                                                         

                                                   

     

                                                                           

                                                  

    if isinstance(bytes_str, bytes):

        return bytes_str.decode("ascii")

    return bytes_str





def _get_restore_location(map_location):

    if map_location is None:

        restore_location = default_restore_location

    elif isinstance(map_location, dict):



        def restore_location(storage, location):

            location = map_location.get(location, location)

            return default_restore_location(storage, location)



    elif isinstance(map_location, (str, bytes)):



        def restore_location(storage, location):

            return default_restore_location(storage, map_location)



    elif isinstance(map_location, torch.device):



        def restore_location(storage, location):

            return default_restore_location(storage, str(map_location))



    else:



        def restore_location(storage, location):

            result = map_location(storage, location)

            if result is None:

                result = default_restore_location(storage, location)

            return result



    return restore_location





class StorageType:

    def __init__(self, name):

        self._dtype = _get_dtype_from_pickle_storage_type(name)



    @property

    def dtype(self):

        return self._dtype



    def __str__(self):

        return f"StorageType(dtype={self.dtype})"





def _load(

    zip_file,

    map_location,

    pickle_module,

    pickle_file="data.pkl",

    overall_storage=None,

    **pickle_load_args,

):

    restore_location = _get_restore_location(map_location)



    loaded_storages = {}



    can_calculate_storage_offsets = False

    if zip_file.has_record(".format_version"):

        version = zip_file.get_record(".format_version")

        can_calculate_storage_offsets = version >= b"1"



                                     

    byteordername = "byteorder"

    byteorderdata = None

    if zip_file.has_record(byteordername):

        byteorderdata = zip_file.get_record(byteordername)

        if byteorderdata not in [b"little", b"big"]:

            raise ValueError("Unknown endianness type: " + byteorderdata.decode())

    elif (

        get_default_load_endianness() == LoadEndianness.LITTLE

        or get_default_load_endianness() is None

    ):

        byteorderdata = b"little"

    elif get_default_load_endianness() == LoadEndianness.BIG:

        byteorderdata = b"big"

    elif get_default_load_endianness() == LoadEndianness.NATIVE:

        pass

    else:

        raise ValueError("Invalid load endianness type")



    storage_alignment = 64

    if zip_file.has_record(".storage_alignment"):

        storage_alignment = int(zip_file.get_record(".storage_alignment"))



    if (

        not zip_file.has_record(byteordername)

        and get_default_load_endianness() is None

        and sys.byteorder == "big"

    ):

                                       

                                                              

        warnings.warn(

            "The default load endianness for checkpoints without a byteorder mark "

            "on big endian machines was changed from 'native' to 'little' endian, "

            "to avoid this behavior please use "

            "torch.serialization.set_default_load_endianness to set "

            "the desired default load endianness",

            UserWarning,

        )



    from torch.utils.serialization import config



    calculate_storage_offsets = config.load.calculate_storage_offsets

    run_debug_asserts = os.environ.get("TORCH_SERIALIZATION_DEBUG", "0") == "1"

    current_offset = None

                                    

    data_descripter_size64 = 24

    data_descripter_size32 = 16

    mz_uint32_max = 0xFFFFFFFF

    offsets: dict[str, int] = dict()



    def _get_offset(key, name, numel):

        

        nonlocal current_offset, offsets

        if name in offsets:

            storage_offset = offsets[name]

            return storage_offset



        if current_offset is None:

            assert key == "0"

            current_offset = zip_file.get_record_offset(name)

            local_header_offset = zip_file.get_record_header_offset(name)

            storage_offset = current_offset

        else:

            storage_offset = zip_file.get_record_offset_no_read(

                current_offset, name, numel, storage_alignment

            )

            local_header_offset = current_offset



                                                                                            

                                                                                       

                          

        offsets[name] = storage_offset



                                                                             

        current_offset = storage_offset + numel

                                                   

        if numel > 0:

            if local_header_offset >= mz_uint32_max or numel >= mz_uint32_max:

                current_offset += data_descripter_size64

            else:

                current_offset += data_descripter_size32



        return storage_offset



    def load_tensor(dtype, numel, key, location):

        name = f"data/{key}"

        if torch._guards.detect_fake_mode(None) is not None:

            nbytes = numel * torch._utils._element_size(dtype)

            storage = torch.UntypedStorage(nbytes, device="meta")

            if can_calculate_storage_offsets:

                storage._checkpoint_offset = _get_offset(key, name, numel)

            else:

                storage._checkpoint_offset = zip_file.get_record_offset(name)

        elif _serialization_tls.skip_data:

            nbytes = numel * torch._utils._element_size(dtype)

            storage = torch.UntypedStorage(nbytes)

        elif overall_storage is not None:

            if can_calculate_storage_offsets and calculate_storage_offsets:

                storage_offset = _get_offset(key, name, numel)

                if run_debug_asserts:

                    if storage_offset != zip_file.get_record_offset(name):

                        raise RuntimeError(

                            "This is a debug assert that was run as the `TORCH_SERIALIZATION_DEBUG` environment "

                            f"variable was set: Incorrect offset for {name}, got {storage_offset} expected "

                            f"{zip_file.get_record_offset(name)}"

                        )

            else:

                storage_offset = zip_file.get_record_offset(name)

            storage = overall_storage[storage_offset : storage_offset + numel]

        else:

            if can_calculate_storage_offsets and run_debug_asserts:

                                                                        

                                                                                               

                storage_offset = _get_offset(key, name, numel)

                if storage_offset != zip_file.get_record_offset(name):

                    raise RuntimeError(

                        "This is a debug assert that was run as the `TORCH_SERIALIZATION_DEBUG` environment "

                        f"variable was set: Incorrect offset for {name}, got {storage_offset} expected "

                        f"{zip_file.get_record_offset(name)}"

                    )

            storage = (

                zip_file.get_storage_from_record(name, numel, torch.UntypedStorage)

                ._typed_storage()

                ._untyped_storage

            )

                                             

        if byteorderdata is not None:

            if byteorderdata.decode() != sys.byteorder:

                storage.byteswap(dtype)



                                                                

                                         



        if torch._guards.detect_fake_mode(None) is None:

            wrap_storage = restore_location(storage, location)

        else:

            storage._fake_device = location

            wrap_storage = storage



        typed_storage = torch.storage.TypedStorage(

            wrap_storage=wrap_storage,

            dtype=dtype,

            _internal=True,

        )



        if typed_storage._data_ptr() != 0:

            loaded_storages[key] = typed_storage



        return typed_storage



    def persistent_load(saved_id):

        assert isinstance(saved_id, tuple)

        typename = _maybe_decode_ascii(saved_id[0])

        data = saved_id[1:]



        assert typename == "storage", (

            f"Unknown typename for persistent_load, expected 'storage' but got '{typename}'"

        )

        storage_type, key, location, numel = data

        if storage_type is torch.UntypedStorage:

            dtype = torch.uint8

        else:

            dtype = storage_type.dtype



        if key in loaded_storages:

            typed_storage = loaded_storages[key]

        else:

            nbytes = numel * torch._utils._element_size(dtype)

            typed_storage = load_tensor(

                dtype, nbytes, key, _maybe_decode_ascii(location)

            )



        return typed_storage



    load_module_mapping: dict[str, str] = {

                                                           

        "torch.tensor": "torch._tensor"

    }



                                                                                          

                                             

                                                                                         

    class UnpicklerWrapper(pickle_module.Unpickler):                              

                                                                                                                         

                                                                                  

                                                                                                           

        def find_class(self, mod_name, name):

            if type(name) is str and "Storage" in name:

                try:

                    return StorageType(name)

                except KeyError:

                    pass

            mod_name = load_module_mapping.get(mod_name, mod_name)

            return super().find_class(mod_name, name)



                                                                             

    data_file = io.BytesIO(zip_file.get_record(pickle_file))



    unpickler = UnpicklerWrapper(data_file, **pickle_load_args)

    unpickler.persistent_load = persistent_load

                                                                           

                                                                        

    global _serialization_tls

    _serialization_tls.map_location = map_location

    result = unpickler.load()

    _serialization_tls.map_location = None



    torch._utils._validate_loaded_sparse_tensors()

    torch._C._log_api_usage_metadata(

        "torch.load.metadata", {"serialization_id": zip_file.serialization_id()}

    )

    return result





def _is_torchscript_zip(zip_file):

    return "constants.pkl" in zip_file.get_all_records()

