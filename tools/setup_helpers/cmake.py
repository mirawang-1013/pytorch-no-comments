



from __future__ import annotations



import functools

import json

import multiprocessing

import os

import platform

import shutil

import sys

import sysconfig

from pathlib import Path

from subprocess import CalledProcessError, check_call, check_output, DEVNULL

from typing import cast



from .cmake_utils import CMakeValue, get_cmake_cache_variables_from_file

from .env import (

    BUILD_DIR,

    check_negative_env_flag,

    CMAKE_MINIMUM_VERSION_STRING,

    IS_64BIT,

    IS_DARWIN,

    IS_WINDOWS,

)





try:

    from packaging.version import Version

except ImportError:

    try:

        from setuptools.dist import Version                                       

    except ImportError:

        from distutils.version import (                                     

            LooseVersion as Version,

        )





def _mkdir_p(d: str) -> None:

    try:

        os.makedirs(d, exist_ok=True)

    except OSError as e:

        raise RuntimeError(

            f"Failed to create folder {os.path.abspath(d)}: {e.strerror}"

        ) from e





                 

eprint = functools.partial(print, file=sys.stderr, flush=True)





       

                                                                          

                                                                               

USE_NINJA = bool(not check_negative_env_flag("USE_NINJA") and shutil.which("ninja"))

if "CMAKE_GENERATOR" in os.environ:

    USE_NINJA = os.environ["CMAKE_GENERATOR"].lower() == "ninja"





CMAKE_MINIMUM_VERSION = Version(CMAKE_MINIMUM_VERSION_STRING)





class CMake:

    



    def __init__(self, build_dir: str = BUILD_DIR) -> None:

        self._cmake_command = CMake._get_cmake_command()

        self.build_dir = build_dir



    @property

    def _cmake_cache_file(self) -> str:

        

        return os.path.join(self.build_dir, "CMakeCache.txt")



    @property

    def _ninja_build_file(self) -> str:

        

        return os.path.join(self.build_dir, "build.ninja")



    @staticmethod

    def _get_cmake_command() -> str:

        



        if IS_WINDOWS:

            return "cmake"



        cmake_versions: list[str] = []

        valid_cmake_versions: dict[str, Version] = {}

        for cmd in ("cmake", "cmake3"):

            command = shutil.which(cmd)

            ver = CMake._get_version(command)

            if ver is not None:

                eprint(f"Found {cmd} ({command}) version: {ver}", end="")

                cmake_versions.append(f"{cmd}=={ver}")

                if ver >= CMAKE_MINIMUM_VERSION:

                    eprint(f" (>={CMAKE_MINIMUM_VERSION})")

                    valid_cmake_versions[cmd] = ver

                else:

                    eprint(f" (<{CMAKE_MINIMUM_VERSION})")



        if not valid_cmake_versions:

            raise RuntimeError(

                f"no cmake or cmake3 with version >= {CMAKE_MINIMUM_VERSION}, "

                f"found: {cmake_versions}"

            )

        return max(valid_cmake_versions, key=valid_cmake_versions.get)                          



    @staticmethod

    def _get_version(cmd: str | None) -> Version | None:

        



        if cmd is None:

            return None



        try:

            cmake_capabilities = json.loads(

                check_output(

                    [cmd, "-E", "capabilities"],

                    stderr=DEVNULL,

                    text=True,

                ),

            )

        except (OSError, CalledProcessError, json.JSONDecodeError):

            cmake_capabilities = {}

        cmake_version = cmake_capabilities.get("version", {}).get("string")

        if cmake_version is not None:

            return Version(cmake_version)

        raise RuntimeError(f"Failed to get CMake version from command: {cmd}")



    def run(self, args: list[str], env: dict[str, str]) -> None:

        



        command = [self._cmake_command] + args

        eprint(" ".join(command))

        try:

            check_call(command, cwd=self.build_dir, env=env)

        except (CalledProcessError, KeyboardInterrupt):

                                                                           

                                                                              

                                            

            sys.exit(1)



    @staticmethod

    def defines(args: list[str], **kwargs: CMakeValue) -> None:

        

        for key, value in sorted(kwargs.items()):

            if value is not None:

                args.append(f"-D{key}={value}")



    def get_cmake_cache_variables(self) -> dict[str, CMakeValue]:

        

        with open(self._cmake_cache_file) as f:

            return get_cmake_cache_variables_from_file(f)



    def generate(

        self,

        version: str | None,

        cmake_python_library: str | None,

        build_python: bool,

        build_test: bool,

        my_env: dict[str, str],

        rerun: bool,

    ) -> None:

        



        if rerun and os.path.isfile(self._cmake_cache_file):

            os.remove(self._cmake_cache_file)



        cmake_cache_file_available = os.path.exists(self._cmake_cache_file)

        if cmake_cache_file_available:

            cmake_cache_variables = self.get_cmake_cache_variables()

            make_program: str | None = cmake_cache_variables.get("CMAKE_MAKE_PROGRAM")                            

            if make_program and not shutil.which(make_program):

                                                                                     

                                                                        

                                                                                             

                                                                                                  

                                                                                                  

                eprint(

                    "!!!WARNING!!!: CMakeCache.txt exists, "

                    f"but CMAKE_MAKE_PROGRAM ({make_program!r}) does not exist. "

                    "Clearing CMake cache."

                )

                self.clear_cache()

                cmake_cache_file_available = False



        if cmake_cache_file_available and (

            not USE_NINJA or os.path.exists(self._ninja_build_file)

        ):

                                                  

            return



        args = []

        if USE_NINJA:

                                                               

            os.environ["CMAKE_GENERATOR"] = "Ninja"

            args.append("-GNinja")

        elif IS_WINDOWS:

            generator = os.getenv("CMAKE_GENERATOR", "Visual Studio 16 2019")

            supported = ["Visual Studio 16 2019", "Visual Studio 17 2022"]

            if generator not in supported:

                eprint("Unsupported `CMAKE_GENERATOR`: " + generator)

                eprint("Please set it to one of the following values: ")

                eprint("\n".join(supported))

                sys.exit(1)

            args.append("-G" + generator)

            toolset_dict = {}

            toolset_version = os.getenv("CMAKE_GENERATOR_TOOLSET_VERSION")

            if toolset_version is not None:

                toolset_dict["version"] = toolset_version

                curr_toolset = os.getenv("VCToolsVersion")

                if curr_toolset is None:

                    eprint(

                        "When you specify `CMAKE_GENERATOR_TOOLSET_VERSION`, you must also "

                        "activate the vs environment of this version. Please read the notes "

                        "in the build steps carefully."

                    )

                    sys.exit(1)

            if IS_64BIT:

                if platform.machine() == "ARM64":

                    args.append("-A ARM64")

                else:

                    args.append("-Ax64")

                    toolset_dict["host"] = "x64"

            if toolset_dict:

                toolset_expr = ",".join([f"{k}={v}" for k, v in toolset_dict.items()])

                args.append("-T" + toolset_expr)



        base_dir = str(Path(__file__).absolute().parents[2])

        install_dir = os.path.join(base_dir, "torch")



        _mkdir_p(install_dir)

        _mkdir_p(self.build_dir)



                                                                               

        build_options: dict[str, CMakeValue] = {}



                                                                                                                     

                                                                                                     

        additional_options = {

                                                                                                                  

                                                                                                                       

                                 

            "CUDNN_LIB_DIR": "CUDNN_LIBRARY",

            "USE_CUDA_STATIC_LINK": "CAFFE2_STATIC_LINK_CUDA",

        }

        additional_options.update(

            {

                                                                                                                          

                                                                                                                        

                                 

                var: var

                for var in (

                    "UBSAN_FLAGS",

                    "BLAS",

                    "WITH_BLAS",

                    "CUDA_HOST_COMPILER",

                    "CUDA_NVCC_EXECUTABLE",

                    "CUDA_SEPARABLE_COMPILATION",

                    "CUDNN_LIBRARY",

                    "CUDNN_INCLUDE_DIR",

                    "CUDNN_ROOT",

                    "EXPERIMENTAL_SINGLE_THREAD_POOL",

                    "INSTALL_TEST",

                    "JAVA_HOME",

                    "INTEL_MKL_DIR",

                    "INTEL_OMP_DIR",

                    "MKL_THREADING",

                    "MKLDNN_CPU_RUNTIME",

                    "MSVC_Z7_OVERRIDE",

                    "CAFFE2_USE_MSVC_STATIC_RUNTIME",

                    "Numa_INCLUDE_DIR",

                    "Numa_LIBRARIES",

                    "ONNX_ML",

                    "ONNX_NAMESPACE",

                    "ATEN_THREADING",

                    "WERROR",

                    "OPENSSL_ROOT_DIR",

                    "STATIC_DISPATCH_BACKEND",

                    "SELECTED_OP_LIST",

                    "TORCH_CUDA_ARCH_LIST",

                    "TORCH_XPU_ARCH_LIST",

                    "TRACING_BASED",

                    "PYTHON_LIB_REL_PATH",

                )

            }

        )



                                                                      

        low_priority_aliases = {

            "CUDA_HOST_COMPILER": "CMAKE_CUDA_HOST_COMPILER",

            "CUDAHOSTCXX": "CUDA_HOST_COMPILER",

            "CMAKE_CUDA_HOST_COMPILER": "CUDA_HOST_COMPILER",

            "CMAKE_CUDA_COMPILER": "CUDA_NVCC_EXECUTABLE",

            "CUDACXX": "CUDA_NVCC_EXECUTABLE",

        }

        for var, val in my_env.items():

                                                                                                                      

                                                                                                                 

                                                                                                                     

                                                                                                                        

                                                       

            true_var = additional_options.get(var)

            if true_var is not None:

                build_options[true_var] = val

            elif var.startswith(("BUILD_", "USE_", "CMAKE_")) or var.endswith(

                ("EXITCODE", "EXITCODE__TRYRUN_OUTPUT")

            ):

                build_options[var] = val



            if var in low_priority_aliases:

                key = low_priority_aliases[var]

                if key not in build_options:

                    build_options[key] = val



                                                                                        

        py_lib_path = sysconfig.get_path("purelib")

        cmake_prefix_path = build_options.get("CMAKE_PREFIX_PATH", None)

        if cmake_prefix_path:

            build_options["CMAKE_PREFIX_PATH"] = (

                py_lib_path + ";" + cast(str, cmake_prefix_path)

            )

        else:

            build_options["CMAKE_PREFIX_PATH"] = py_lib_path



                                                                                                                  

                                                                                                                        

                                                                                                                       

                                                          

        use_numpy = not check_negative_env_flag("USE_NUMPY")

        build_options.update(

            {

                                                                                                                         

                                                                                                                           

                                                                                                               

                "BUILD_PYTHON": build_python,

                "BUILD_TEST": build_test,

                                                                                                                          

                                                          

                "USE_NUMPY": use_numpy,

            }

        )



                                                                                           

                 

        nvshmem_py_dir = py_lib_path + "/nvidia/nvshmem"

        if os.path.exists(nvshmem_py_dir):

            build_options["NVSHMEM_PY_DIR"] = nvshmem_py_dir



                                      

        cmake__options = {

            "CMAKE_INSTALL_PREFIX": install_dir,

        }



                                                                                                                        

                                                                              

        specified_cmake__options = set(build_options).intersection(cmake__options)

        if len(specified_cmake__options) > 0:

            eprint(

                ", ".join(specified_cmake__options)

                + " should not be specified in the environment variable. They are directly set by PyTorch build script."

            )

            sys.exit(1)

        build_options.update(cmake__options)



        if use_numpy:

            try:

                                                                               

                                                                          

                import numpy



                Python_NumPy_INCLUDE_DIR = numpy.get_include()

                build_options.update(

                    dict(Python_NumPy_INCLUDE_DIR=Python_NumPy_INCLUDE_DIR)

                )

            except ImportError:

                                                                           

                pass



        CMake.defines(

            args,

            Python_EXECUTABLE=sys.executable,

            TORCH_BUILD_VERSION=version,

            **build_options,

        )



        expected_wrapper = "/usr/local/opt/ccache/libexec"

        if IS_DARWIN and os.path.exists(expected_wrapper):

            if "CMAKE_C_COMPILER" not in build_options and "CC" not in os.environ:

                CMake.defines(args, CMAKE_C_COMPILER=f"{expected_wrapper}/gcc")

            if "CMAKE_CXX_COMPILER" not in build_options and "CXX" not in os.environ:

                CMake.defines(args, CMAKE_CXX_COMPILER=f"{expected_wrapper}/g++")



        for env_var_name in my_env:

            if env_var_name.startswith("gh"):

                                                                           

                                                

                try:

                    my_env[env_var_name] = str(my_env[env_var_name].encode("utf-8"))

                except UnicodeDecodeError as e:

                    shex = ":".join(f"{ord(c):02x}" for c in my_env[env_var_name])

                    eprint(f"Invalid ENV[{env_var_name}] = {shex}")

                    eprint(e)

                                                                            

                                                                           

                                      

                    

                                                                             

                                                 

        args.append(base_dir)

        self.run(args, env=my_env)



    def build(self, my_env: dict[str, str]) -> None:

        



        from .env import build_type



        build_args = [

            "--build",

            ".",

            "--target",

            "install",

            "--config",

            build_type.build_type_string,

        ]



                                                              

                     

                                          

                                                                      

                                                              



                                                                 

                                     

        max_jobs = os.getenv("MAX_JOBS")



        if max_jobs is not None or not USE_NINJA:

                                                                     

                                                                 

                    



                                                                  

                                                                

                                                             

                                                                   

                                                                   

            max_jobs = max_jobs or str(multiprocessing.cpu_count())



                                                

            build_args += ["-j", max_jobs]

        self.run(build_args, my_env)



    def clear_cache(self) -> None:

        

        if os.path.isfile(self._cmake_cache_file):

            os.remove(self._cmake_cache_file)

        if os.path.isfile(self._ninja_build_file):

            os.remove(self._ninja_build_file)

