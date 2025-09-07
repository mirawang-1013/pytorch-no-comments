



                          



import builtins

import ctypes

import functools

import glob

import importlib

import inspect

import math

import os

import platform

import sys

import textwrap

import threading

from typing import (

    Any as _Any,

    Callable as _Callable,

    get_origin as _get_origin,

    Optional as _Optional,

    overload as _overload,

    TYPE_CHECKING,

    TypeVar as _TypeVar,

    Union as _Union,

)

from typing_extensions import ParamSpec as _ParamSpec, TypeIs as _TypeIs





if TYPE_CHECKING:

    from .types import Device, IntLikeType





                                                               

                                                                      

                        

def _running_with_deploy() -> builtins.bool:

    return False





from torch._utils import (

    _functionalize_sync as _sync,

    _import_dotted_name,

    classproperty,

)

from torch._utils_internal import (

    get_file_path,

    prepare_multiprocessing_environment,

    profiler_allow_cudagraph_cupti_lazy_reinit_cuda12,

    USE_GLOBAL_DEPS,

    USE_RTLD_GLOBAL_WITH_LIBTORCH,

)

from torch.torch_version import __version__ as __version__





__all__ = [

    "BoolStorage",

    "BoolTensor",

    "ByteStorage",

    "ByteTensor",

    "CharStorage",

    "CharTensor",

    "DoubleStorage",

    "DoubleTensor",

    "FloatStorage",

    "FloatTensor",

    "GradScaler",

    "IntStorage",

    "IntTensor",

    "LongStorage",

    "LongTensor",

    "ShortStorage",

    "ShortTensor",

    "SymBool",

    "SymFloat",

    "SymInt",

    "Tensor",

    "TypedStorage",

    "UntypedStorage",

    "are_deterministic_algorithms_enabled",

    "autocast",

    "chunk",

    "compile",

    "cond",

    "enable_grad",

    "export",

    "get_default_device",

    "get_deterministic_debug_mode",

    "get_device_module",

    "get_float32_matmul_precision",

    "get_rng_state",

    "inference_mode",

    "initial_seed",

    "is_deterministic_algorithms_warn_only_enabled",

    "is_storage",

    "is_tensor",

    "is_warn_always_enabled",

    "load",

    "lobpcg",

    "manual_seed",

    "matmul",

    "no_grad",

    "rand",

    "randn",

    "save",

    "seed",

    "set_default_device",

    "set_default_tensor_type",

    "set_deterministic_debug_mode",

    "set_float32_matmul_precision",

    "set_printoptions",

    "set_rng_state",

    "set_warn_always",

    "split",

    "stack",

    "sym_float",

    "sym_fresh_size",

    "sym_int",

    "sym_ite",

    "sym_max",

    "sym_min",

    "sym_not",

    "sym_sum",

    "typename",

    "unravel_index",

    "use_deterministic_algorithms",

    "vmap",

]



                              

assert __all__ == sorted(__all__)



                                                                                

                           

                                                                                



                                                                          

                                                                           

                                                                         

                                                                              

                                                                       

                                           

try:

    from . import _rocm_init                              

except ImportError:

    pass

else:

    _rocm_init.initialize()

    del _rocm_init





if sys.platform == "win32":



    def _load_dll_libraries() -> None:

        import sysconfig



        from torch.version import cuda as cuda_version



        pfiles_path = os.getenv("ProgramFiles", r"C:\Program Files")

        py_dll_path = os.path.join(sys.exec_prefix, "Library", "bin")

        th_dll_path = os.path.join(os.path.dirname(__file__), "lib")

        usebase_path = os.path.join(

            sysconfig.get_config_var("userbase"), "Library", "bin"

        )

        py_root_bin_path = os.path.join(sys.exec_prefix, "bin")



                                                                            

                                                                      

                                                                         

                                        

        if sys.exec_prefix != sys.base_exec_prefix:

            base_py_dll_path = os.path.join(sys.base_exec_prefix, "Library", "bin")

        else:

            base_py_dll_path = ""



        dll_paths = [

            p

            for p in (

                th_dll_path,

                py_dll_path,

                base_py_dll_path,

                usebase_path,

                py_root_bin_path,

            )

            if os.path.exists(p)

        ]



        if not builtins.any(

            os.path.exists(os.path.join(p, "nvToolsExt64_1.dll")) for p in dll_paths

        ):

            nvtoolsext_dll_path = os.path.join(

                os.getenv(

                    "NVTOOLSEXT_PATH",

                    os.path.join(pfiles_path, "NVIDIA Corporation", "NvToolsExt"),

                ),

                "bin",

                "x64",

            )

        else:

            nvtoolsext_dll_path = ""



        if cuda_version and builtins.all(

            not glob.glob(os.path.join(p, "cudart64*.dll")) for p in dll_paths

        ):

            cuda_version_1 = cuda_version.replace(".", "_")

            cuda_path_var = "CUDA_PATH_V" + cuda_version_1

            default_path = os.path.join(

                pfiles_path, "NVIDIA GPU Computing Toolkit", "CUDA", f"v{cuda_version}"

            )

            cuda_path = os.path.join(os.getenv(cuda_path_var, default_path), "bin")

        else:

            cuda_path = ""



        dll_paths.extend(

            p for p in (nvtoolsext_dll_path, cuda_path) if os.path.exists(p)

        )



        kernel32 = ctypes.WinDLL("kernel32.dll", use_last_error=True)

        with_load_library_flags = hasattr(kernel32, "AddDllDirectory")

        prev_error_mode = kernel32.SetErrorMode(0x0001)



        kernel32.LoadLibraryW.restype = ctypes.c_void_p

        if with_load_library_flags:

            kernel32.LoadLibraryExW.restype = ctypes.c_void_p



        for dll_path in dll_paths:

            os.add_dll_directory(dll_path)



        try:

            ctypes.CDLL("vcruntime140.dll")

            ctypes.CDLL("msvcp140.dll")

            if platform.machine() != "ARM64":

                ctypes.CDLL("vcruntime140_1.dll")

        except OSError:

            print(

                textwrap.dedent(

                    """
                    Microsoft Visual C++ Redistributable is not installed, this may lead to the DLL load failure.
                    It can be downloaded at https://aka.ms/vs/16/release/vc_redist.x64.exe
                    """

                ).strip()

            )



        dlls = glob.glob(os.path.join(th_dll_path, "*.dll"))

        path_patched = False

        for dll in dlls:

            is_loaded = False

            if with_load_library_flags:

                res = kernel32.LoadLibraryExW(dll, None, 0x00001100)

                last_error = ctypes.get_last_error()

                if res is None and last_error != 126:

                    err = ctypes.WinError(last_error)

                    err.strerror += (

                        f' Error loading "{dll}" or one of its dependencies.'

                    )

                    raise err

                elif res is not None:

                    is_loaded = True

            if not is_loaded:

                if not path_patched:

                    os.environ["PATH"] = ";".join(dll_paths + [os.environ["PATH"]])

                    path_patched = True

                res = kernel32.LoadLibraryW(dll)

                if res is None:

                    err = ctypes.WinError(ctypes.get_last_error())

                    err.strerror += (

                        f' Error loading "{dll}" or one of its dependencies.'

                    )

                    raise err



        kernel32.SetErrorMode(prev_error_mode)



    _load_dll_libraries()

    del _load_dll_libraries





def _get_cuda_dep_paths(path: str, lib_folder: str, lib_name: str) -> list[str]:

                                                                                  

    nvidia_lib_paths = glob.glob(

        os.path.join(path, "nvidia", lib_folder, "lib", lib_name)

    )

    lib_paths = glob.glob(os.path.join(path, lib_folder, "lib", lib_name))



    return nvidia_lib_paths + lib_paths





def _preload_cuda_deps(lib_folder: str, lib_name: str) -> None:

    

                                                                           

    assert platform.system() == "Linux", "Should only be called on Linux"



    lib_path = None

    for path in sys.path:

        candidate_lib_paths = _get_cuda_dep_paths(path, lib_folder, lib_name)

        if candidate_lib_paths:

            lib_path = candidate_lib_paths[0]

            break

    if not lib_path:

        raise ValueError(f"{lib_name} not found in the system path {sys.path}")

    ctypes.CDLL(lib_path)





                                

def _load_global_deps() -> None:

    if platform.system() == "Windows":

        return



                                                        

    lib_ext = ".dylib" if platform.system() == "Darwin" else ".so"

    lib_name = f"libtorch_global_deps{lib_ext}"

    here = os.path.abspath(__file__)

    global_deps_lib_path = os.path.join(os.path.dirname(here), "lib", lib_name)



    try:

        ctypes.CDLL(global_deps_lib_path, mode=ctypes.RTLD_GLOBAL)

                                                                                                  

                                                                                              

                                                                                                

                                                                                               

                                                                                                  

                                                              

        try:

            with open("/proc/self/maps") as f:

                _maps = f.read()

                                                                                                

            if "nvidia/cuda_runtime/lib/libcudart.so" not in _maps:

                return

                                                                                    

                                                                                                    

            _preload_cuda_deps("cuda_nvrtc", "libnvrtc.so.*[0-9]")

            _preload_cuda_deps("nvjitlink", "libnvJitLink.so.*[0-9]")

        except Exception:

            pass



    except OSError as err:

                                                               

                                                         

        from torch.version import cuda as cuda_version



        cuda_libs: dict[str, str] = {

            "cublas": "libcublas.so.*[0-9]",

            "cudnn": "libcudnn.so.*[0-9]",

            "cuda_nvrtc": "libnvrtc.so.*[0-9]",

            "cuda_runtime": "libcudart.so.*[0-9]",

            "cuda_cupti": "libcupti.so.*[0-9]",

            "cufft": "libcufft.so.*[0-9]",

            "curand": "libcurand.so.*[0-9]",

            "nvjitlink": "libnvJitLink.so.*[0-9]",

            "cusparse": "libcusparse.so.*[0-9]",

            "cusparselt": "libcusparseLt.so.*[0-9]",

            "cusolver": "libcusolver.so.*[0-9]",

            "nccl": "libnccl.so.*[0-9]",

            "nvtx": "libnvToolsExt.so.*[0-9]",

            "nvshmem": "libnvshmem_host.so.*[0-9]",

            "cufile": "libcufile.so.*[0-9]",

        }



        is_cuda_lib_err = [

            lib for lib in cuda_libs.values() if lib.split(".")[0] in err.args[0]

        ]

        if not is_cuda_lib_err:

            raise err

        for lib_folder, lib_name in cuda_libs.items():

            _preload_cuda_deps(lib_folder, lib_name)

        ctypes.CDLL(global_deps_lib_path, mode=ctypes.RTLD_GLOBAL)





if (USE_RTLD_GLOBAL_WITH_LIBTORCH or os.getenv("TORCH_USE_RTLD_GLOBAL")) and (

    platform.system() != "Windows"

):

                                                                                

                        

     

                                                             

                                                                    

                                                                 

                    

     

                                                                

                                                                 

                                    

     

                                                                          

                                                                   

                           

     

    old_flags = sys.getdlopenflags()

    sys.setdlopenflags(os.RTLD_GLOBAL | os.RTLD_LAZY)



    from torch._C import *              



    sys.setdlopenflags(old_flags)

    del old_flags



else:

                                                                        

                                                                 

                                                 

     

                                                                              

                                                                              

                                                                            

     

                                    

    if USE_GLOBAL_DEPS:

        _load_global_deps()

    from torch._C import *              





class SymInt:

    



    def __init__(self, node):

                                                                           

                                                          

        self.node = node



    def __bool__(self):

        return builtins.bool(self != 0)



    def __int__(self):

        return self.node.int_()



    def __index__(self):

        return self.node.int_()



                                                               



    def __round__(self, ndigits=None):

        return self



    def __truediv__(self, other):

        if isinstance(other, (builtins.float, SymFloat)):

            return sym_float(self).__float_truediv__(other)

        if not isinstance(other, (builtins.int, SymInt)):

            return NotImplemented

        return self.__int_truediv__(other)



    def __rtruediv__(self, other):

        if isinstance(other, (builtins.float, SymFloat)):

            return sym_float(self).__rfloat_truediv__(other)

        if not isinstance(other, (builtins.int, SymInt)):

            return NotImplemented

        return self.__rint_truediv__(other)



    def __floordiv__(self, other):

        if isinstance(other, (builtins.float, SymFloat)):

            return sym_float(math.floor(sym_float(self) / other))

        if not isinstance(other, (builtins.int, SymInt)):

            return NotImplemented

        return self.__int_floordiv__(other)



    def __rfloordiv__(self, other):

        if isinstance(other, (builtins.float, SymFloat)):

            return sym_float(math.floor(other / sym_float(self)))

        if not isinstance(other, (builtins.int, SymInt)):

            return NotImplemented

        return self.__rint_floordiv__(other)



                                                             

                                                                    

                                                                     

                   

    def __pow__(self, other):

        if isinstance(other, (builtins.float, SymFloat)):

            return sym_float(self).__pow__(other)

        if not isinstance(other, (builtins.int, SymInt)):

            return NotImplemented

                                                                        

                                                     

        if other >= 0:

            return self.__pow_by_natural__(other)

        else:

                                                                             

                                              

             

                                                  

                                                                      

                                                                      

                                                                         

                                                  

                                 

                                 

                                                                        

                 

            return sym_float(self).__pow__(sym_float(other))



    def __rpow__(self, other):

        if isinstance(other, (builtins.float, SymFloat)):

            return sym_float(self).__rpow__(other)

        if not isinstance(other, (builtins.int, SymInt)):

            return NotImplemented

        if self >= 0:                    

            return self.__rpow_by_natural__(other)

        else:

            return sym_float(self).__rpow__(sym_float(other))



    def __eq__(self, other: object) -> builtins.bool:

        raise TypeError("type stub not overridden")



    def __lt__(self, other) -> builtins.bool:

        raise TypeError("type stub not overridden")



    def __gt__(self, other) -> builtins.bool:

        raise TypeError("type stub not overridden")



    def __le__(self, other) -> builtins.bool:

        raise TypeError("type stub not overridden")



    def __ge__(self, other) -> builtins.bool:

        raise TypeError("type stub not overridden")



    def __add__(self, other) -> "SymInt":

        raise TypeError("type stub not overridden")



    def __radd__(self, other) -> "SymInt":

        raise TypeError("type stub not overridden")



    def __rmul__(self, other) -> "SymInt":

        raise TypeError("type stub not overridden")



    def __mod__(self, other: "IntLikeType") -> "SymInt":

        raise TypeError("type stub not overridden")



    def __mul__(self, other) -> "SymInt":

        raise TypeError("type stub not overridden")



    def __pow_by_natural__(self, other) -> "SymInt":

        raise TypeError("type stub not overridden")



    def __rpow_by_natural__(self, other) -> "SymInt":

        raise TypeError("type stub not overridden")



    def __int_truediv__(self, other) -> "SymFloat":

        raise TypeError("type stub not overridden")



    def __rint_truediv__(self, other) -> "SymFloat":

        raise TypeError("type stub not overridden")



    def __int_floordiv__(self, other) -> "SymFloat":

        raise TypeError("type stub not overridden")



    def __rint_floordiv__(self, other) -> "SymFloat":

        raise TypeError("type stub not overridden")



    def __sym_max__(self, other):

        raise TypeError("type stub not overridden")



    def __sym_min__(self, other):

        raise TypeError("type stub not overridden")



    def __sym_float__(self):

        raise TypeError("type stub not overridden")



    def __neg__(self):

        raise TypeError("type stub not overridden")



    def __sub__(self, other: "IntLikeType") -> "SymInt":

        raise TypeError("type stub not overridden")



    def __rsub__(self, other: "IntLikeType") -> "SymInt":

        raise TypeError("type stub not overridden")



    def __and__(self, other) -> "SymInt":

        raise TypeError("type stub not overridden")



    def __or__(self, other) -> "SymInt":

        raise TypeError("type stub not overridden")



    def __repr__(self):

        return self.node._graph_repr()



    def _sympy_(self):

        return self.node.expr



    def __hash__(self) -> builtins.int:

        if self.node.is_nested_int():

            return hash(self.node.nested_int())

        else:

                                                                                 

            raise TypeError("unhashable type: non-nested SymInt")

                                        

                                                                           

                        

                                                                                                                        

                                             



    def as_integer_ratio(self) -> tuple["SymInt", builtins.int]:

        

        return self, 1



    def bit_length(self) -> builtins.int:

                                                                         

                                                                         

                                                                       

                                                                

        return builtins.int(self).bit_length()



    def conjugate(self) -> "SymInt":

        return self





class SymFloat:

    



    def __init__(self, node):

                                                                           

                                                          

        self.node = node



    def __truediv__(self, other):

        if not isinstance(other, (builtins.int, builtins.float, SymInt, SymFloat)):

            return NotImplemented

        return self.__float_truediv__(sym_float(other))



    def __rtruediv__(self, other):

        if not isinstance(other, (builtins.int, builtins.float, SymInt, SymFloat)):

            return NotImplemented

        return self.__rfloat_truediv__(sym_float(other))



    def __floordiv__(self, other):

        if not isinstance(other, (builtins.int, builtins.float, SymInt, SymFloat)):

            return NotImplemented

        return sym_float(math.floor(self / sym_float(other)))



    def __rfloordiv__(self, other):

        if not isinstance(other, (builtins.int, builtins.float, SymInt, SymFloat)):

            return NotImplemented

        return sym_float(math.floor(sym_float(other) / self))



    def __bool__(self):

        return self.node.bool_()



    def __float__(self):

        return self.node.guard_float("", 0)



                                                                       

                               

    def __pow__(self, other):

        if not isinstance(other, (builtins.int, builtins.float, SymInt, SymFloat)):

            return NotImplemented

        torch._check(self >= 0)

        return self.__float_pow__(other)



    def __rpow__(self, other):

        if not isinstance(other, (builtins.int, builtins.float, SymInt, SymFloat)):

            return NotImplemented

        torch._check(other >= 0)

        return self.__rfloat_pow__(other)



                                                               



    def __eq__(self, other: object) -> builtins.bool:

        raise TypeError("type stub not overridden")



    def __lt__(self, other) -> builtins.bool:

        raise TypeError("type stub not overridden")



    def __gt__(self, other) -> builtins.bool:

        raise TypeError("type stub not overridden")



    def __le__(self, other) -> builtins.bool:

        raise TypeError("type stub not overridden")



    def __ge__(self, other) -> builtins.bool:

        raise TypeError("type stub not overridden")



    def __float_pow__(self, other) -> "SymFloat":

        raise TypeError("type stub not overridden")



    def __rfloat_pow__(self, other) -> "SymFloat":

        raise TypeError("type stub not overridden")



    def __float_truediv__(self, other) -> "SymFloat":

        raise TypeError("type stub not overridden")



    def __rfloat_truediv__(self, other) -> "SymFloat":

        raise TypeError("type stub not overridden")



    def __trunc__(self):

        raise TypeError("type stub not overridden")



    def __sym_max__(self, other):

        raise TypeError("type stub not overridden")



    def __sym_min__(self, other):

        raise TypeError("type stub not overridden")



    def __sym_int__(self):

        raise TypeError("type stub not overridden")



    def is_integer(self):

        

        raise TypeError("type stub not overridden")



    def as_integer_ratio(self) -> tuple[builtins.int, builtins.int]:

        

        return builtins.float(self).as_integer_ratio()



    def __repr__(self):

        return self.node._graph_repr()



    def _sympy_(self):

        return self.node.expr



    def __hash__(self):

        return hash(builtins.float(self))



    def conjugate(self) -> "SymFloat":

        

        return self



    def hex(self) -> str:

        

        return self.node.guard_float("", 0).hex()





class SymBool:

    



    def __init__(self, node):

                                                                           

                                                          

        self.node = node



    def __bool__(self):

        return self.node.bool_()



    def __int__(self):

        return builtins.int(self.node.bool_())



                                                               

    def __and__(self, other) -> "SymBool":

        raise TypeError("type stub not overridden")



    def __or__(self, other) -> "SymBool":

        raise TypeError("type stub not overridden")



                                                                     

                             

     

                                                                     

                                                                       

                                                                             

                                                                             

                                                                          

     

                                                                     

                                                                            

                                                                         

                                                                       

                                                                        

                                                                         

                                                                       

     

    def __sym_not__(self) -> "SymBool":

        raise TypeError("type stub not overridden")



    def __sym_ite__(self, then_val, else_val):

        raise TypeError("type stub not overridden")



    def __eq__(self, other) -> builtins.bool:

        raise TypeError("type stub not overridden")



    def __repr__(self):

        return self.node._graph_repr()



    def _sympy_(self):

        return self.node.expr



    def __hash__(self):

        if self.node.is_constant():

            return hash(self.node.bool_())

        else:

                                  

            return hash(builtins.bool(self))





def sym_not(a):

    

    import sympy



    if overrides.has_torch_function_unary(a):

        return overrides.handle_torch_function(sym_not, (a,), a)

    if hasattr(a, "__sym_not__"):

        return a.__sym_not__()

    if isinstance(a, sympy.Basic):

        return ~a                          

    return not a





def sym_float(a):

    

    if overrides.has_torch_function_unary(a):

        return overrides.handle_torch_function(sym_float, (a,), a)

    if isinstance(a, SymFloat):

        return a

    elif hasattr(a, "__sym_float__"):

        return a.__sym_float__()

    return builtins.float(a)                          





def sym_int(a):

    

    if overrides.has_torch_function_unary(a):

        return overrides.handle_torch_function(sym_int, (a,), a)

    if isinstance(a, SymInt):

        return a

    elif isinstance(a, SymFloat):

        return math.trunc(a)

    return builtins.int(a)                          





def sym_max(a, b):

    

    if overrides.has_torch_function((a, b)):

        return overrides.handle_torch_function(sym_max, (a, b), a, b)

    if isinstance(a, (SymInt, SymFloat)):

        return a.__sym_max__(b)

    elif isinstance(b, (SymInt, SymFloat)):

                                                                      

                                             

        return b.__sym_max__(a)

                                                      



    all_types, float_types = __all_and_float_types()



    assert isinstance(a, all_types), type(a)

    assert isinstance(b, all_types), type(b)

    if isinstance(a, float_types) or isinstance(b, float_types):

        return builtins.float(builtins.max(a, b))                               

    else:

        return builtins.max(a, b)                               





def __all_and_float_types() -> tuple[tuple[type, ...], tuple[type, ...]]:

    try:

        import numpy as np



        all_types: tuple[type, ...] = (

            np.integer,

            np.floating,

            builtins.int,

            builtins.float,

        )

        float_types: tuple[type, ...] = (np.floating, builtins.float)

    except ModuleNotFoundError:

        all_types = (builtins.int, builtins.float)

        float_types = (builtins.float,)



    return all_types, float_types





def sym_min(a, b):

    

    if overrides.has_torch_function((a, b)):

        return overrides.handle_torch_function(sym_min, (a, b), a, b)

    if isinstance(a, (SymInt, SymFloat)):

        return a.__sym_min__(b)

    elif isinstance(b, (SymInt, SymFloat)):

        return b.__sym_min__(a)



    all_types, float_types = __all_and_float_types()



    assert isinstance(a, all_types), type(a)

    assert isinstance(b, all_types), type(b)

    if isinstance(a, float_types) or isinstance(b, float_types):

        return builtins.float(builtins.min(a, b))                               

    else:

        return builtins.min(a, b)                               





def sym_sum(args):

    

    if overrides.has_torch_function(args):

        return overrides.handle_torch_function(sym_sum, args, args)



    found = None

    for a in args:

        if not isinstance(a, (SymInt, builtins.int)):

            return builtins.sum(args)

        if isinstance(a, SymInt):

            found = a.node

    if found is None:

        return builtins.sum(args)



    from torch.fx.experimental.sym_node import to_node, wrap_node



    return wrap_node(found.sym_sum(tuple(to_node(found, a) for a in args)))





                                                           

def _get_sym_math_fn(name):

    def fn(a):

        if overrides.has_torch_function_unary(a):

            return overrides.handle_torch_function(fn, (a,), a)

        if isinstance(a, SymInt):

            a = torch.sym_float(a)

        if hasattr(a, f"__sym_{name}__"):

            return getattr(a, f"__sym_{name}__")()

        return getattr(math, name)(a)



    return fn





__fn, __name, __sym_name = None, "", ""

for __name in (

    "sqrt",

    "cos",

    "cosh",

    "sin",

    "sinh",

    "tan",

    "tanh",

    "asin",

    "acos",

    "atan",

    "log2",

):

    __sym_name = f"_sym_{__name}"

    __fn = _get_sym_math_fn(__name)

    __fn.__qualname__ = __fn.__name__ = __sym_name

    globals()[__sym_name] = __fn





del __fn, __name, __sym_name, _get_sym_math_fn



                           

sym_sqrt = globals()["_sym_sqrt"]

__all__.append("sym_sqrt")





def sym_ite(b, t, f):

    

    if overrides.has_torch_function((b, t, f)):

        return overrides.handle_torch_function(sym_ite, (b, t, f), b, t, f)

    assert isinstance(b, (SymBool, builtins.bool)) and type(t) == type(f)

    if isinstance(b, SymBool):

        return b.__sym_ite__(t, f)

    return t if b else f





                                                                          

def sym_fresh_size(expr):

    return torch.tensor(expr).item()





                                                                            

                               

try:

                                                           

    from torch._C import _initExtension

except ImportError:

    import torch._C as _C_for_compiled_check



                                                             

    if _C_for_compiled_check.__file__ is None:

        raise ImportError(

            textwrap.dedent(

                """
                Failed to load PyTorch C extensions:
                    It appears that PyTorch has loaded the `torch/_C` folder
                    of the PyTorch repository rather than the C extensions which
                    are expected in the `torch._C` namespace. This can occur when
                    using the `install` workflow. e.g.
                        $ python -m pip install --no-build-isolation -v . && python -c "import torch"

                    This error can generally be solved using the `develop` workflow
                        $ python -m pip install --no-build-isolation -v -e . && python -c "import torch"  # This should succeed
                    or by running Python from a different directory.
                """

            ).strip()

        ) from None

    raise                                                                   



                                                                             

                                                                   

from torch import _C as _C





__name, __obj = "", None

for __name in dir(_C):

    if __name[0] != "_" and not __name.endswith("Base"):

        __all__.append(__name)

        __obj = getattr(_C, __name)

        if callable(__obj) or inspect.isclass(__obj):

            if __obj.__module__ != __name__:           

                                                      

                if __name not in {

                    "DisableTorchFunctionSubclass",

                    "DisableTorchFunction",

                    "Generator",

                }:

                    __obj.__module__ = __name__           

    elif __name == "TensorBase":

                                                                                    

        delattr(sys.modules[__name__], __name)



del __name, __obj



if not TYPE_CHECKING:

                                                                         

                                                                              

                                                                          

                                           

    def _import_extension_to_sys_modules(module, memo=None):

        if memo is None:

            memo = set()

        if module in memo:

            return

        memo.add(module)

        module_name = module.__name__

        for name in dir(module):

            member = getattr(module, name)

            member_name = getattr(member, "__name__", "")

            if inspect.ismodule(member) and member_name.startswith(module_name):

                sys.modules.setdefault(member_name, member)

                                                                        

                _import_extension_to_sys_modules(member, memo)



    _import_extension_to_sys_modules(_C)

    del _import_extension_to_sys_modules



                                                                                

                        

                                                                                





def typename(obj: _Any, /) -> str:

    

    if isinstance(obj, torch.Tensor):

        return obj.type()



    module = getattr(obj, "__module__", "") or ""

    qualname = ""



    if hasattr(obj, "__qualname__"):

        qualname = obj.__qualname__

    elif hasattr(obj, "__name__"):

        qualname = obj.__name__

    else:

        module = obj.__class__.__module__ or ""

        qualname = obj.__class__.__qualname__



    if module in {"", "builtins"}:

        return qualname

    return f"{module}.{qualname}"





def is_tensor(obj: _Any, /) -> _TypeIs["torch.Tensor"]:

    

    return isinstance(obj, torch.Tensor)





def is_storage(obj: _Any, /) -> _TypeIs[_Union["TypedStorage", "UntypedStorage"]]:

    

    return type(obj) in _storage_classes





_GLOBAL_DEVICE_CONTEXT = threading.local()





def get_default_device() -> "torch.device":

    

    global _GLOBAL_DEVICE_CONTEXT



    from torch.overrides import _get_current_function_mode_stack

    from torch.utils._device import DeviceContext



    def _get_device_with_index(device):

        if device.index is not None:

            return device

        else:

                                                                        

                              

            return torch.tensor([]).device



                                               

    device_mode = next(

        filter(

            lambda mode: isinstance(mode, DeviceContext),

            reversed(_get_current_function_mode_stack()),

        ),

        None,

    )

    if device_mode:

        device = device_mode.device

        return _get_device_with_index(device)



    if hasattr(_GLOBAL_DEVICE_CONTEXT, "device_context"):

        device = _GLOBAL_DEVICE_CONTEXT.device_context.device

        return _get_device_with_index(device)

    else:

        return torch.device("cpu")





def set_default_device(device: "Device") -> None:

    

    global _GLOBAL_DEVICE_CONTEXT

    if hasattr(_GLOBAL_DEVICE_CONTEXT, "device_context"):

        device_context = _GLOBAL_DEVICE_CONTEXT.device_context

        if device_context is not None:

            device_context.__exit__(None, None, None)



    if device is None:

        device_context = None

    else:

        from torch.utils._device import DeviceContext



        device_context = DeviceContext(device)

        device_context.__enter__()

    _GLOBAL_DEVICE_CONTEXT.device_context = device_context





def set_default_tensor_type(t: _Union[type["torch.Tensor"], str], /) -> None:

    

    if isinstance(t, str):

        t = _import_dotted_name(t)

    _C._set_default_tensor_type(t)





def set_default_dtype(d: "torch.dtype", /) -> None:

    

    _C._set_default_dtype(d)





def use_deterministic_algorithms(

    mode: builtins.bool,

    *,

    warn_only: builtins.bool = False,

) -> None:

    

    _C._set_deterministic_algorithms(mode, warn_only=warn_only)





def are_deterministic_algorithms_enabled() -> builtins.bool:

    

    return _C._get_deterministic_algorithms()





def is_deterministic_algorithms_warn_only_enabled() -> builtins.bool:

    

    return _C._get_deterministic_algorithms_warn_only()





def set_deterministic_debug_mode(debug_mode: _Union[builtins.int, str]) -> None:

    



                                                                        

                  

    if not isinstance(debug_mode, (builtins.int, str)):

        raise TypeError(f"debug_mode must be str or int, but got {type(debug_mode)}")



    if isinstance(debug_mode, str):

        if debug_mode == "default":

            debug_mode = 0

        elif debug_mode == "warn":

            debug_mode = 1

        elif debug_mode == "error":

            debug_mode = 2

        else:

            raise RuntimeError(

                "invalid value of debug_mode, expected one of `default`, "

                f"`warn`, `error`, but got {debug_mode}"

            )



    if debug_mode == 0:

        _C._set_deterministic_algorithms(False)

    elif debug_mode == 1:

        _C._set_deterministic_algorithms(True, warn_only=True)

    elif debug_mode == 2:

        _C._set_deterministic_algorithms(True)

    else:

        raise RuntimeError(

            f"invalid value of debug_mode, expected 0, 1, or 2, but got {debug_mode}"

        )





def get_deterministic_debug_mode() -> builtins.int:

    



    if _C._get_deterministic_algorithms():

        if _C._get_deterministic_algorithms_warn_only():

            return 1

        else:

            return 2

    else:

        return 0





def get_float32_matmul_precision() -> str:

    

    return _C._get_float32_matmul_precision()





def set_float32_matmul_precision(precision: str) -> None:

    

    _C._set_float32_matmul_precision(precision)





def set_warn_always(b: builtins.bool, /) -> None:

    

    _C._set_warnAlways(b)





def is_warn_always_enabled() -> builtins.bool:

    

    return _C._get_warnAlways()





                                                                                

                                 

                                                                                



                                                                       

                                                                    





def _check_with(

    error_type,

    cond: _Union[builtins.bool, SymBool],

    message: _Callable[[], str],

):              

    if not isinstance(cond, (builtins.bool, SymBool)):

        raise TypeError(f"cond must be a bool, but got {type(cond)}")



    from torch.fx.experimental.symbolic_shapes import expect_true



    if expect_true(cond):

        return



                                                                            

    assert issubclass(error_type, Exception) and not issubclass(error_type, Warning)



    if message is None:

        message_evaluated = (

            "Expected cond to be True, but got False. (Could this error "

            "message be improved? If so, please report an enhancement request "

            "to PyTorch.)"

        )



    else:

        if not callable(message):

            raise TypeError("message must be a callable")



        message_evaluated = str(message())



    raise error_type(message_evaluated)





def _check(cond, message=None):              

    

    _check_with(RuntimeError, cond, message)





def _check_is_size(i, message=None, *, max=None):

    

                                             

    _check(i >= 0, message)

    from torch.fx.experimental.symbolic_shapes import _advise_is_size



    _advise_is_size(i)



    if max is not None:

        _check(i <= max, message)



        from torch.fx.experimental.symbolic_shapes import _advise_is_bounded



        _advise_is_bounded(i, max)





def _check_index(cond, message=None):              

    

    _check_with(IndexError, cond, message)





def _check_value(cond, message=None):              

    

    _check_with(ValueError, cond, message)





def _check_type(cond, message=None):              

    

    _check_with(TypeError, cond, message)





def _check_not_implemented(cond, message=None):              

    

    _check_with(NotImplementedError, cond, message)





def _check_tensor_all_with(error_type, cond, message=None):              

    if not is_tensor(cond):

        raise TypeError(f"cond must be a tensor, but got {type(cond)}")



    if not cond.dtype == torch.bool:

        raise TypeError(f"cond tensor must have dtype torch.bool, but got {cond.dtype}")



    _check_with(error_type, cond._is_all_true().item(), message)                          





                                          

def _check_tensor_all(cond, message=None):              

    

    _check_tensor_all_with(RuntimeError, cond, message)





                                                                                

                          

                                                                                



                                                                                                    

                                                                        

from math import e, inf, nan, pi





newaxis: None = None



__all__.extend(["e", "pi", "nan", "inf", "newaxis"])



                                                                                

                                   

                                                                                



from torch._tensor import Tensor               



                                                                          

from torch import storage as storage               

from torch.storage import (

    _LegacyStorage,

    _StorageBase,

    _warn_typed_storage_removal,

    TypedStorage,

    UntypedStorage,

)





                                                                          

                                                 

class ByteStorage(_LegacyStorage):

    @classproperty

    def dtype(self):

        _warn_typed_storage_removal(stacklevel=3)

        return self._dtype



    @classproperty

    def _dtype(self):

        return torch.uint8





class DoubleStorage(_LegacyStorage):

    @classproperty

    def dtype(self):

        _warn_typed_storage_removal(stacklevel=3)

        return self._dtype



    @classproperty

    def _dtype(self):

        return torch.double





class FloatStorage(_LegacyStorage):

    @classproperty

    def dtype(self):

        _warn_typed_storage_removal(stacklevel=3)

        return self._dtype



    @classproperty

    def _dtype(self):

        return torch.float





class HalfStorage(_LegacyStorage):

    @classproperty

    def dtype(self):

        _warn_typed_storage_removal(stacklevel=3)

        return self._dtype



    @classproperty

    def _dtype(self):

        return torch.half





class LongStorage(_LegacyStorage):

    @classproperty

    def dtype(self):

        _warn_typed_storage_removal(stacklevel=3)

        return self._dtype



    @classproperty

    def _dtype(self):

        return torch.long





class IntStorage(_LegacyStorage):

    @classproperty

    def dtype(self):

        _warn_typed_storage_removal(stacklevel=3)

        return self._dtype



    @classproperty

    def _dtype(self):

        return torch.int





class ShortStorage(_LegacyStorage):

    @classproperty

    def dtype(self):

        _warn_typed_storage_removal(stacklevel=3)

        return self._dtype



    @classproperty

    def _dtype(self):

        return torch.short





class CharStorage(_LegacyStorage):

    @classproperty

    def dtype(self):

        _warn_typed_storage_removal(stacklevel=3)

        return self._dtype



    @classproperty

    def _dtype(self):

        return torch.int8





class BoolStorage(_LegacyStorage):

    @classproperty

    def dtype(self):

        _warn_typed_storage_removal(stacklevel=3)

        return self._dtype



    @classproperty

    def _dtype(self):

        return torch.bool





class BFloat16Storage(_LegacyStorage):

    @classproperty

    def dtype(self):

        _warn_typed_storage_removal(stacklevel=3)

        return self._dtype



    @classproperty

    def _dtype(self):

        return torch.bfloat16





class ComplexDoubleStorage(_LegacyStorage):

    @classproperty

    def dtype(self):

        _warn_typed_storage_removal(stacklevel=3)

        return self._dtype



    @classproperty

    def _dtype(self):

        return torch.cdouble





class ComplexFloatStorage(_LegacyStorage):

    @classproperty

    def dtype(self):

        _warn_typed_storage_removal(stacklevel=3)

        return self._dtype



    @classproperty

    def _dtype(self):

        return torch.cfloat





class QUInt8Storage(_LegacyStorage):

    @classproperty

    def dtype(self):

        _warn_typed_storage_removal(stacklevel=3)

        return self._dtype



    @classproperty

    def _dtype(self):

        return torch.quint8





class QInt8Storage(_LegacyStorage):

    @classproperty

    def dtype(self):

        _warn_typed_storage_removal(stacklevel=3)

        return self._dtype



    @classproperty

    def _dtype(self):

        return torch.qint8





class QInt32Storage(_LegacyStorage):

    @classproperty

    def dtype(self):

        _warn_typed_storage_removal(stacklevel=3)

        return self._dtype



    @classproperty

    def _dtype(self):

        return torch.qint32





class QUInt4x2Storage(_LegacyStorage):

    @classproperty

    def dtype(self):

        _warn_typed_storage_removal(stacklevel=3)

        return self._dtype



    @classproperty

    def _dtype(self):

        return torch.quint4x2





class QUInt2x4Storage(_LegacyStorage):

    @classproperty

    def dtype(self):

        _warn_typed_storage_removal(stacklevel=3)

        return self._dtype



    @classproperty

    def _dtype(self):

        return torch.quint2x4





_storage_classes: set[type[_Union[TypedStorage, UntypedStorage]]] = {

    UntypedStorage,

    DoubleStorage,

    FloatStorage,

    LongStorage,

    IntStorage,

    ShortStorage,

    CharStorage,

    ByteStorage,

    HalfStorage,

    BoolStorage,

    QUInt8Storage,

    QInt8Storage,

    QInt32Storage,

    BFloat16Storage,

    ComplexFloatStorage,

    ComplexDoubleStorage,

    QUInt4x2Storage,

    QUInt2x4Storage,

    TypedStorage,

}



                                                                                   

_tensor_classes: set[type["torch.Tensor"]] = set()



                                                                       

from torch import amp as amp, random as random, serialization as serialization

from torch._tensor_str import set_printoptions

from torch.amp import autocast, GradScaler

from torch.random import get_rng_state, initial_seed, manual_seed, seed, set_rng_state

from torch.serialization import load, save





                                                                                

                      

                                                                                





                                                                              

def _manager_path():

    if platform.system() == "Windows":

        return b""

    path = get_file_path("torch", "bin", "torch_shm_manager")

    prepare_multiprocessing_environment(get_file_path("torch"))

    if not os.path.exists(path):

        raise RuntimeError("Unable to find torch_shm_manager at " + path)

    return path.encode("utf-8")





_C._initExtension(_manager_path())



del _manager_path



                                                                           

                                                                             

                                                                                    

                                    

if TYPE_CHECKING:

                                                                            

                                                                         

                            

    from torch._C._VariableFunctions import *                                               



                                     

    _segment_reduce = segment_reduce

    del segment_reduce              



                                             

                    

PRIVATE_OPS = ("unique_dim",)



__name, __obj = "", None

for __name in dir(_C._VariableFunctions):

    if __name.startswith("__") or __name in PRIVATE_OPS:

        continue

    __obj = getattr(_C._VariableFunctions, __name)

    __obj.__module__ = __name__           

                                              

    if __name == "segment_reduce":

                                                                                

        globals()[__name] = __obj

        __name = "_" + __name

    globals()[__name] = __obj

    if not __name.startswith("_"):

        __all__.append(__name)



del __name, __obj



                                                                                

                                             

                                                                                



import torch





__all__.extend(

    name for name in dir(torch) if isinstance(getattr(torch, name), torch.dtype)

)



                                                                                

                                                               

                                                                                



                                                                                  

from torch._compile import _disable_dynamo               



                                                                                

                                              

                                                                                



                                                                                

from torch import _VF as _VF, functional as functional               

from torch.functional import *                            



                                                                                

                            

                                                                                



del _StorageBase

del _LegacyStorage



                                                                                

                

                                                                                





                                                                         

def _assert(condition, message):

    

    if type(condition) is not torch.Tensor and overrides.has_torch_function(

        (condition,)

    ):

        return overrides.handle_torch_function(

            _assert, (condition,), condition, message

        )

    assert condition, message





                                                                                

                                

                                                                                



                                                                            

                                                                             

                                                                         



                                                                         

from torch.autograd import (               

    enable_grad as enable_grad,

    inference_mode as inference_mode,

    no_grad as no_grad,

    set_grad_enabled as set_grad_enabled,

)



from torch import (

    __config__ as __config__,

    __future__ as __future__,

    _awaits as _awaits,

    accelerator as accelerator,

    autograd as autograd,

    backends as backends,

    cpu as cpu,

    cuda as cuda,

    distributed as distributed,

    distributions as distributions,

    fft as fft,

    futures as futures,

    hub as hub,

    jit as jit,

    linalg as linalg,

    mps as mps,

    mtia as mtia,

    multiprocessing as multiprocessing,

    nested as nested,

    nn as nn,

    optim as optim,

    overrides as overrides,

    profiler as profiler,

    sparse as sparse,

    special as special,

    testing as testing,

    types as types,

    utils as utils,

    xpu as xpu,

)

from torch.signal import windows as windows





                                                                        

                                

from torch import ao as ao               



                                                      

import torch.nn.intrinsic

import torch.nn.qat

import torch.nn.quantizable

import torch.nn.quantized





_C._init_names(list(_storage_classes))



                                                 

from torch import _size_docs, _storage_docs, _tensor_docs, _torch_docs





del _torch_docs, _tensor_docs, _storage_docs, _size_docs





def compiled_with_cxx11_abi() -> builtins.bool:

    

    return True





from torch import _library as _library, _ops as _ops





                                        

from torch._ops import ops as ops               

from torch._classes import classes as classes               



sys.modules.setdefault(f"{__name__}.ops", ops)

sys.modules.setdefault(f"{__name__}.classes", classes)



                                                

                     

from torch import quantization as quantization               



                                 

from torch import quasirandom as quasirandom               



                                                                         

                                                                          

                         

legacy_contiguous_format = contiguous_format                                  



                                                                              

from torch.multiprocessing._atfork import register_after_fork





register_after_fork(torch.get_num_threads)

del register_after_fork



                                                              

                                                 

from torch._lobpcg import lobpcg as lobpcg





                                                                            

                                                                           

                                                                          

quantized_lstm = ops.aten.quantized_lstm

quantized_gru = ops.aten.quantized_gru



                                                    

                                                              

              

from torch import masked as masked



                                                     

from torch._linalg_utils import (                      

    _symeig as symeig,

    eig,

    lstsq,

    matrix_rank,

    solve,

)

from torch.utils.dlpack import from_dlpack, to_dlpack





class _TorchCompileInductorWrapper:

    compiler_name = "inductor"



    def __init__(self, mode, options, dynamic):

        from torch._inductor.compiler_bisector import CompilerBisector



        self.config: dict[str, _Any] = {}

        self.dynamic = dynamic

        self.apply_mode(mode)

        self.apply_options(options)

        self.apply_options(CompilerBisector.get_config_change("inductor"))



        cuda_version = None

        if hasattr(torch, "version"):

            from torch.torch_version import TorchVersion



            cuda_version = TorchVersion(getattr(torch.version, "cuda", "0.0"))



        if self.config.get("triton.cudagraphs", False) and (

            (cuda_version and cuda_version < "12.6")

            or not profiler_allow_cudagraph_cupti_lazy_reinit_cuda12()

        ):

            os.environ["DISABLE_CUPTI_LAZY_REINIT"] = "1"

                                                                       

                                                                             

                                                                                 

                                                                         

            os.environ["TEARDOWN_CUPTI"] = "0"



    def __eq__(self, other):

        return (

            isinstance(other, _TorchCompileInductorWrapper)

            and self.config == other.config

            and self.dynamic == other.dynamic

        )



    def apply_mode(self, mode: _Optional[str]):

        if mode and mode != "default":

            from torch._inductor import list_mode_options



            self.apply_options(list_mode_options(mode, self.dynamic))



    def apply_options(self, options: _Optional[dict[str, _Any]]):

        if not options:

            return



        from torch._inductor import config



        current_config: dict[str, _Any] = config.get_config_copy()



        for key, val in options.items():

            attr_name = key.replace("-", "_")

            if attr_name not in current_config:

                raise RuntimeError(

                    f"Unexpected optimization option {key}, known options are {list(current_config.keys())}"

                )

            attr_type = config.get_type(attr_name)                              

                                                                                   

                                                                                       

                                  

            if _get_origin(attr_type) is None:

                if not isinstance(val, attr_type):

                    val_type_str = type(val).__name__

                    expected_type_str = type(current_config[attr_name]).__name__

                    raise RuntimeError(

                        f"Unexpected type of attr {key}, got {val_type_str} should be {expected_type_str}"

                    )

            self.config[attr_name] = val



    def __call__(self, model_, inputs_):

        from torch._inductor.compile_fx import compile_fx



        return compile_fx(model_, inputs_, config_patches=self.config)



    def get_compiler_config(self):

        from torch._inductor.compile_fx import get_patched_config_dict



        return get_patched_config_dict(config_patches=self.config)



    def reset(self):

        from torch._inductor import config



        if "triton.cudagraphs" in self.config or config.triton.cudagraphs:

            if self.config.get("triton.cudagraphs", True):

                from torch._inductor.cudagraph_trees import reset_cudagraph_trees



                reset_cudagraph_trees()





class _TorchCompileWrapper:

    def __init__(self, backend, mode, options, dynamic):

        from torch._dynamo.backends.registry import lookup_backend



        if isinstance(backend, str):

            self.compiler_name = backend

        elif hasattr(backend, "__name__"):

            self.compiler_name = backend.__name__

        else:

            self.compiler_name = str(backend)

        self.dynamic = dynamic

        self.compiler_fn = lookup_backend(backend)

        self.kwargs = {}

                                              

        if mode and mode != "default":

            self.kwargs["mode"] = mode

        if options:

            self.kwargs["options"] = options



    def __eq__(self, other):

        return (

            isinstance(other, _TorchCompileWrapper)

            and self.compiler_fn == other.compiler_fn

            and self.kwargs == other.kwargs

            and self.dynamic == other.dynamic

        )



    def __call__(self, model_, inputs_):

        return self.compiler_fn(model_, inputs_, **self.kwargs)



    def reset(self):

        if hasattr(self.compiler_fn, "reset"):

            self.compiler_fn.reset()





_InputT = _ParamSpec("_InputT")

_RetT = _TypeVar("_RetT")





@_overload

def compile(

    model: _Callable[_InputT, _RetT],

    *,

    fullgraph: builtins.bool = False,

    dynamic: _Optional[builtins.bool] = None,

    backend: _Union[str, _Callable] = "inductor",

    mode: _Union[str, None] = None,

    options: _Optional[

        dict[str, _Union[str, builtins.int, builtins.bool, _Callable]]

    ] = None,

    disable: builtins.bool = False,

) -> _Callable[_InputT, _RetT]: ...





@_overload

def compile(

    model: None = None,

    *,

    fullgraph: builtins.bool = False,

    dynamic: _Optional[builtins.bool] = None,

    backend: _Union[str, _Callable] = "inductor",

    mode: _Union[str, None] = None,

    options: _Optional[

        dict[str, _Union[str, builtins.int, builtins.bool, _Callable]]

    ] = None,

    disable: builtins.bool = False,

) -> _Callable[[_Callable[_InputT, _RetT]], _Callable[_InputT, _RetT]]: ...





def compile(

    model: _Optional[_Callable[_InputT, _RetT]] = None,

    *,

    fullgraph: builtins.bool = False,

    dynamic: _Optional[builtins.bool] = None,

    backend: _Union[str, _Callable] = "inductor",

    mode: _Union[str, None] = None,

    options: _Optional[

        dict[str, _Union[str, builtins.int, builtins.bool, _Callable]]

    ] = None,

    disable: builtins.bool = False,

) -> _Union[

    _Callable[[_Callable[_InputT, _RetT]], _Callable[_InputT, _RetT]],

    _Callable[_InputT, _RetT],

]:

    

    import sysconfig



    _C._log_api_usage_once("torch.compile")

    if sys.version_info >= (3, 14):

        raise RuntimeError("torch.compile is not supported on Python 3.14+")

    elif sysconfig.get_config_var("Py_GIL_DISABLED") == 1 and sys.version_info < (

        3,

        13,

        3,

    ):

        raise RuntimeError(

            "torch.compile is not supported on Python < 3.13.3 built with GIL disabled. "

            "Please use Python 3.13.3+."

        )



                    

    if model is None:



        def fn(model: _Callable[_InputT, _RetT]) -> _Callable[_InputT, _RetT]:

            if model is None:

                raise RuntimeError("Model can't be None")

            return compile(

                model,

                fullgraph=fullgraph,

                dynamic=dynamic,

                backend=backend,

                mode=mode,

                options=options,

                disable=disable,

            )



        return fn



    if mode is not None and options is not None:

        raise RuntimeError(

            "Either mode or options can be specified, but both can't be specified at the same time."

        )

    if mode is None and options is None:

        mode = "default"



    from torch._inductor.compiler_bisector import CompilerBisector



    if bisect_backend := CompilerBisector.get_backend():

        backend = bisect_backend



    guard_filter_fn = None

    if options and isinstance(options, dict):

        guard_filter_fn = options.pop("guard_filter_fn", None)



    if backend == "inductor":

        backend = _TorchCompileInductorWrapper(mode, options, dynamic)

    else:

        backend = _TorchCompileWrapper(backend, mode, options, dynamic)



    return torch._dynamo.optimize(

        backend=backend,

        nopython=fullgraph,

        dynamic=dynamic,

        disable=disable,

        guard_filter_fn=guard_filter_fn,

    )(model)                              





def _register_device_module(device_type, module):

    

                                                                            

    device_type = torch.device(device_type).type

    m = sys.modules[__name__]

    if hasattr(m, device_type):

        raise RuntimeError(

            f"The runtime module of '{device_type}' has already "

            f"been registered with '{getattr(m, device_type)}'"

        )

    setattr(m, device_type, module)

    torch_module_name = ".".join([__name__, device_type])

    sys.modules[torch_module_name] = module





from torch import (

    export as export,

    func as func,

    library as library,

    return_types as return_types,

)

from torch._higher_order_ops import cond as cond, while_loop as while_loop

from torch.func import vmap as vmap





if not TYPE_CHECKING:

    from torch import _meta_registrations



                       

if "TORCH_CUDA_SANITIZER" in os.environ:

    import torch.cuda._sanitizer as csan



    csan.enable_cuda_sanitizer()



                                               

import torch.fx.experimental.sym_node

from torch import fx as fx





                               

torch.backends.mps._init()



from torch import compiler as compiler





class _TritonLibrary:

    lib = torch.library.Library("triton", "DEF")

    ops_table: dict[tuple[str, str], _Callable] = {}



    @classmethod

    def registerOp(cls, op_key, full_schema, op_impl, dispatch_key):

        if (op_key, dispatch_key) not in cls.ops_table:

            cls.lib.define(full_schema)

            cls.lib.impl("triton::" + op_key, op_impl, dispatch_key)

            cls.ops_table[(op_key, dispatch_key)] = op_impl



        return cls.ops_table[(op_key, dispatch_key)]





                       

_deprecated_attrs = {

    "has_mps": torch.backends.mps.is_built,

    "has_cuda": torch.backends.cuda.is_built,

    "has_cudnn": torch.backends.cudnn.is_available,

    "has_mkldnn": torch.backends.mkldnn.is_available,

}



if TYPE_CHECKING:

                                                                                             

                                                                                               

                            

    from torch import (

        _dynamo as _dynamo,

        _inductor as _inductor,

        _subclasses as _subclasses,

        onnx as onnx,

    )



else:

    _lazy_modules = {

        "_dynamo",

        "_inductor",

        "_export",

                                                                                  

        "onnx",

    }



    def __getattr__(name):

                          

        replacement = _deprecated_attrs.get(name)

        if replacement is not None:

            import warnings



            warnings.warn(

                f"'{name}' is deprecated, please use '{replacement.__module__}.{replacement.__name__}()'",

                stacklevel=2,

            )

            return replacement()



                      

        if name in _lazy_modules:

            return importlib.import_module(f".{name}", __name__)



        raise AttributeError(f"module '{__name__}' has no attribute '{name}'")





@functools.cache

def get_device_module(device: _Optional[_Union[torch.device, str]] = None):

    

    if isinstance(device, torch.device):

        device_module_name = device.type

    elif isinstance(device, str):

        device_module_name = torch.device(device).type

    elif device is None:

                                                                                                              

        device_module_name = torch._C._get_accelerator().type

    else:

        raise RuntimeError(

            f"Invalid value of device '{device}', expect torch.device, str, or None"

        )

    device_module = getattr(torch, device_module_name, None)

    if device_module is None:

        raise RuntimeError(

            f"Device '{device_module_name}' does not have a corresponding module registered as 'torch.{device_module_name}'."

        )

    return device_module





def _constrain_as_size(

    symbol,

    min: _Optional[builtins.int] = None,

    max: _Optional[builtins.int] = None,

):

    

    torch.sym_constrain_range_for_size(symbol, min=min, max=max)





from torch import _logging





_logging._init_logs()





def _import_device_backends():

    

    from importlib.metadata import entry_points



    group_name = "torch.backends"

    if sys.version_info < (3, 10):

        backend_extensions = entry_points().get(group_name, ())

    else:

        backend_extensions = entry_points(group=group_name)



    for backend_extension in backend_extensions:

        try:

                                

            entrypoint = backend_extension.load()

                                 

            entrypoint()

        except Exception as err:

            raise RuntimeError(

                f"Failed to load the backend extension: {backend_extension.name}. "

                f"You can disable extension auto-loading with TORCH_DEVICE_BACKEND_AUTOLOAD=0."

            ) from err





def _is_device_backend_autoload_enabled() -> builtins.bool:

    

                        

    return os.getenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "1") == "1"





def _as_tensor_fullprec(t):

    

    ty = type(t)

    if ty is builtins.float:

        return torch.as_tensor(t, dtype=torch.float64)

    elif ty is builtins.int:

        return torch.as_tensor(t, dtype=torch.int64)

    else:

        return torch.as_tensor(t)





                                                               

                                                                

                                   

if _is_device_backend_autoload_enabled():

    _import_device_backends()

