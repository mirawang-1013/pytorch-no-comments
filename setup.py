                                  

                                                       

 

         

                                           

 

                     

                                                     

 

                                                            

                                                    

 

            

                                                                       

 

              

                         

 

          

                                                                                

                                                                            

                                                                            

                                                           

 

                                         

                                     

                                                          

                                               

 

      

                               

 

                 

                                                                              

 

                

                                                  

 

                                            

 

                

                                                                       

                                                                   

                                                                            

 

               

                              

 

                    

                                   

 

               

                              

 

                

                               

 

                

                               

 

                      

                                               

 

                

                                                       

 

               

                              

 

                

                             

 

                

                            

 

                  

                                                               

                                            

 

                      

                                                  

 

                  

                                                    

             

                                                                

 

                

                           

 

                     

                                                        

 

                    

                                                   

 

              

                                             

 

             

                                            

 

                     

                                                                  

                               

 

                

                                                

 

                         

                                                                        

 

                           

                                                                                  

 

                

                                            

 

                        

                                                                            

                                                                          

                                                                           

                                                     

 

                         

                        

                                                                        

                                                                      

 

                        

                                                    

                                         

                                                             

                                                            

 

                       

                                                   

                                               

 

                     

                                                 

                                            

 

                  

                                                                        

                                                                              

 

        

                                                                                         

                                                                            

                                                                    

 

                 

                                                   

 

                            

                                           

 

                      

                                                      

 

                      

                                                      

 

                                                                   

                                                               

 

                          

                       

                                                                 

                         

               

                                                                         

                             

 

                        

                                                                             

 

                 

                     

                 

                                      

 

                  

                      

                  

                                       

 

             

                

                    

                                     

 

                

                                                

 

                

                   

                                                 

 

                  

                                                                      

                      

                                                                           

                                                                          

 

                                      

                                                                       

                                                                             

                              

                            

                           

                                  

                                    

                           

                                  

                            

                            

                                

                           

                              

                               

                           

                           

 

                

                                                                                 

                                                 

 

                               

                                                                   

 

                      

                                                         

 

                     

                                                                        

 

                       

                                                                              

                                                                                 

                                                   



from __future__ import annotations



import os

import sys





if sys.platform == "win32" and sys.maxsize.bit_length() == 31:

    print(

        "32-bit Windows Python runtime is not supported. "

        "Please switch to 64-bit Python.",

        file=sys.stderr,

    )

    sys.exit(-1)



import platform





                                                                            

python_min_version = (3, 9, 0)

python_min_version_str = ".".join(map(str, python_min_version))

if sys.version_info < python_min_version:

    print(

        f"You are using Python {platform.python_version()}. "

        f"Python >={python_min_version_str} is required.",

        file=sys.stderr,

    )

    sys.exit(-1)



import filecmp

import glob

import importlib

import itertools

import json

import shutil

import subprocess

import sysconfig

import tempfile

import textwrap

import time

import zipfile

from collections import defaultdict

from pathlib import Path

from typing import Any, ClassVar, IO



import setuptools.command.bdist_wheel

import setuptools.command.build_ext

import setuptools.command.sdist

import setuptools.errors

from setuptools import Command, Extension, find_packages, setup

from setuptools.dist import Distribution





CWD = Path(__file__).absolute().parent



                                                                             

                                                                                 

 

                                                                  

 

                                                                                

                                                                               

                                  

 

sys.path.insert(0, str(CWD))                                         

                                                                                       

os.environ["PYTHONPATH"] = os.pathsep.join(

    [

        str(CWD),

        os.getenv("PYTHONPATH", ""),

    ]

).rstrip(os.pathsep)



from tools.build_pytorch_libs import build_pytorch

from tools.generate_torch_version import get_torch_version

from tools.setup_helpers.cmake import CMake, CMakeValue

from tools.setup_helpers.env import (

    BUILD_DIR,

    build_type,

    IS_DARWIN,

    IS_LINUX,

    IS_WINDOWS,

)

from tools.setup_helpers.generate_linker_script import gen_linker_script





def str2bool(value: str | None) -> bool:

    

    if not value:

        return False

    if not isinstance(value, str):

        raise ValueError(

            f"Expected a string value for boolean conversion, got {type(value)}"

        )

    value = value.strip().lower()

    if value in (

        "1",

        "true",

        "t",

        "yes",

        "y",

        "on",

        "enable",

        "enabled",

        "found",

    ):

        return True

    if value in (

        "0",

        "false",

        "f",

        "no",

        "n",

        "off",

        "disable",

        "disabled",

        "notfound",

        "none",

        "null",

        "nil",

        "undefined",

        "n/a",

    ):

        return False

    raise ValueError(f"Invalid string value for boolean conversion: {value}")





def _get_package_path(package_name: str) -> Path:

    from importlib.util import find_spec



    spec = find_spec(package_name)

    if spec:

                                                                        

        try:

            loader = spec.loader

            if loader is not None:

                file_path = loader.get_filename()                              

                return Path(file_path).parent

        except AttributeError:

            pass

    return CWD / package_name





BUILD_LIBTORCH_WHL = str2bool(os.getenv("BUILD_LIBTORCH_WHL"))

BUILD_PYTHON_ONLY = str2bool(os.getenv("BUILD_PYTHON_ONLY"))



                                  

if BUILD_LIBTORCH_WHL:

                                                                                           

                                               

    os.environ["BUILD_FUNCTORCH"] = "OFF"



if BUILD_PYTHON_ONLY:

    os.environ["BUILD_LIBTORCHLESS"] = "ON"

    os.environ["LIBTORCH_LIB_PATH"] = (_get_package_path("torch") / "lib").as_posix()



                                                                                

                                    

                                                                                



VERBOSE_SCRIPT = str2bool(os.getenv("VERBOSE", "1"))

RUN_BUILD_DEPS = True

                                                                       

                                

EMIT_BUILD_WARNING = False

RERUN_CMAKE = str2bool(os.environ.pop("CMAKE_FRESH", None))

CMAKE_ONLY = str2bool(os.environ.pop("CMAKE_ONLY", None))

filtered_args = []

for i, arg in enumerate(sys.argv):

    if arg == "--cmake":

        RERUN_CMAKE = True

        continue

    if arg == "--cmake-only":

                                                                          

                  

        CMAKE_ONLY = True

        continue

    if arg == "rebuild" or arg == "build":

        arg = "build"                                  

        EMIT_BUILD_WARNING = True

    if arg == "--":

        filtered_args += sys.argv[i:]

        break

    if arg == "-q" or arg == "--quiet":

        VERBOSE_SCRIPT = False

    if arg in ["clean", "dist_info", "egg_info", "sdist"]:

        RUN_BUILD_DEPS = False

    filtered_args.append(arg)

sys.argv = filtered_args



if VERBOSE_SCRIPT:



    def report(

        *args: Any, file: IO[str] = sys.stderr, flush: bool = True, **kwargs: Any

    ) -> None:

        print(*args, file=file, flush=flush, **kwargs)



else:



    def report(

        *args: Any, file: IO[str] = sys.stderr, flush: bool = True, **kwargs: Any

    ) -> None:

        pass



                                        

    setuptools.distutils.log.warn = report                              



                                                    

TORCH_DIR = CWD / "torch"

TORCH_LIB_DIR = TORCH_DIR / "lib"

THIRD_PARTY_DIR = CWD / "third_party"



                                    

if IS_WINDOWS:

    CMAKE_PYTHON_LIBRARY = (

        Path(sysconfig.get_config_var("prefix"))

        / "libs"

        / f"python{sysconfig.get_config_var('VERSION')}.lib"

    )

                           

    if not CMAKE_PYTHON_LIBRARY.exists():

        CMAKE_PYTHON_LIBRARY = (

            Path(sys.base_prefix)

            / "libs"

            / f"python{sysconfig.get_config_var('VERSION')}.lib"

        )

else:

    CMAKE_PYTHON_LIBRARY = Path(

        sysconfig.get_config_var("LIBDIR")

    ) / sysconfig.get_config_var("INSTSONAME")





                                                                                

                                                

                                                                                



TORCH_PACKAGE_NAME = os.getenv("TORCH_PACKAGE_NAME", "torch")

LIBTORCH_PKG_NAME = os.getenv("LIBTORCH_PACKAGE_NAME", "torch_no_python")

if BUILD_LIBTORCH_WHL:

    TORCH_PACKAGE_NAME = LIBTORCH_PKG_NAME



TORCH_VERSION = get_torch_version()

report(f"Building wheel {TORCH_PACKAGE_NAME}-{TORCH_VERSION}")



cmake = CMake()





def get_submodule_folders() -> list[Path]:

    git_modules_file = CWD / ".gitmodules"

    default_modules_path = [

        THIRD_PARTY_DIR / name

        for name in [

            "gloo",

            "cpuinfo",

            "onnx",

            "fbgemm",

            "cutlass",

        ]

    ]

    if not git_modules_file.exists():

        return default_modules_path

    with git_modules_file.open(encoding="utf-8") as f:

        return [

            CWD / line.partition("=")[-1].strip()

            for line in f

            if line.strip().startswith("path")

        ]





def check_submodules() -> None:

    def check_for_files(folder: Path, files: list[str]) -> None:

        if not any((folder / f).exists() for f in files):

            report("Could not find any of {} in {}".format(", ".join(files), folder))

            report("Did you run 'git submodule update --init --recursive'?")

            sys.exit(1)



    def not_exists_or_empty(folder: Path) -> bool:

        return not folder.exists() or (

            folder.is_dir() and next(folder.iterdir(), None) is None

        )



    if str2bool(os.getenv("USE_SYSTEM_LIBS")):

        return

    folders = get_submodule_folders()

                                                                     

    if all(not_exists_or_empty(folder) for folder in folders):

        try:

            report(" --- Trying to initialize submodules")

            start = time.time()

            subprocess.check_call(

                ["git", "submodule", "update", "--init", "--recursive"], cwd=CWD

            )

            end = time.time()

            report(f" --- Submodule initialization took {end - start:.2f} sec")

        except Exception:

            report(" --- Submodule initialization failed")

            report("Please run:\n\tgit submodule update --init --recursive")

            sys.exit(1)

    for folder in folders:

        check_for_files(

            folder,

            [

                "CMakeLists.txt",

                "Makefile",

                "setup.py",

                "LICENSE",

                "LICENSE.md",

                "LICENSE.txt",

            ],

        )

    check_for_files(

        THIRD_PARTY_DIR / "fbgemm" / "external" / "asmjit",

        ["CMakeLists.txt"],

    )





                                                  

                                                           

def mirror_files_into_torchgen() -> None:

                           

                                                      

    paths = [

        (

            CWD / "torchgen/packaged/ATen/native/native_functions.yaml",

            CWD / "aten/src/ATen/native/native_functions.yaml",

        ),

        (

            CWD / "torchgen/packaged/ATen/native/tags.yaml",

            CWD / "aten/src/ATen/native/tags.yaml",

        ),

        (

            CWD / "torchgen/packaged/ATen/templates",

            CWD / "aten/src/ATen/templates",

        ),

        (

            CWD / "torchgen/packaged/autograd",

            CWD / "tools/autograd",

        ),

        (

            CWD / "torchgen/packaged/autograd/templates",

            CWD / "tools/autograd/templates",

        ),

    ]

    for new_path, orig_path in paths:

                                                                  

        if not new_path.exists():

            new_path.parent.mkdir(parents=True, exist_ok=True)



                                                                   

        if orig_path.is_file():

            shutil.copyfile(orig_path, new_path)

            continue

        if orig_path.is_dir():

            if new_path.exists():

                                                                          

                shutil.rmtree(new_path)

            shutil.copytree(orig_path, new_path)

            continue

        raise RuntimeError("Check the file paths in `mirror_files_into_torchgen()`")





                            

def extract_variant_from_version(version: str) -> str:

    

    import re



    variant_match = re.search(r"\+([^-\s,)]+)", version)

    return variant_match.group(1) if variant_match else "cpu"





                            

def get_nightly_git_hash(version: str) -> str:

    

                                                           

    variant = extract_variant_from_version(version)

    nightly_index_url = f"https://download.pytorch.org/whl/nightly/{variant}/"



    torch_version_spec = f"torch=={version}"



                                                  

    with tempfile.TemporaryDirectory(prefix="pytorch-hash-extract-") as temp_dir:

        temp_path = Path(temp_dir)



                            

        report(f"-- Downloading {version} wheel to extract git hash...")

        download_cmd = [

            "uvx",

            "pip",

            "download",

            "--index-url",

            nightly_index_url,

            "--pre",

            "--no-deps",

            "--dest",

            str(temp_path),

            torch_version_spec,

        ]



        result = subprocess.run(download_cmd, capture_output=True, text=True)

        if result.returncode != 0:

            raise RuntimeError(

                f"Failed to download {version} wheel for git hash extraction: {result.stderr}"

            )



                                        

        wheel_files = list(temp_path.glob("torch-*.whl"))

        if not wheel_files:

            raise RuntimeError(f"No torch wheel found after downloading {version}")



        wheel_file = wheel_files[0]



                                                   

        with tempfile.TemporaryDirectory(

            prefix="pytorch-wheel-extract-"

        ) as extract_dir:

            extract_path = Path(extract_dir)



            with zipfile.ZipFile(wheel_file, "r") as zip_ref:

                zip_ref.extractall(extract_path)



                                                 

            torch_dirs = list(extract_path.glob("torch"))

            if not torch_dirs:

                torch_dirs = list(extract_path.glob("*/torch"))



            if not torch_dirs:

                raise RuntimeError(f"Could not find torch directory in {version} wheel")



            version_file = torch_dirs[0] / "version.py"

            if not version_file.exists():

                raise RuntimeError(f"Could not find version.py in {version} wheel")



                                                                                      

            from ast import literal_eval



            nightly_commit = None

            with version_file.open(encoding="utf-8") as f:

                for line in f:

                    if line.strip().startswith("git_version"):

                        try:

                                                                                                  

                            nightly_commit = literal_eval(

                                line.partition("=")[2].strip()

                            )

                            break

                        except (ValueError, SyntaxError):

                            continue



            if not nightly_commit:

                raise RuntimeError(

                    f"Could not parse git_version from {version} wheel's version.py"

                )



                                                                                              

            report("-- Fetching nightly branch to extract source commit...")



                                           

            subprocess.check_call(["git", "fetch", "origin", "nightly"], cwd=str(CWD))



                                                            

            commit_message = subprocess.check_output(

                ["git", "show", "--no-patch", "--format=%s", nightly_commit],

                cwd=str(CWD),

                text=True,

            ).strip()



                                                               

                                                                                             

            import re



            hash_match = re.search(r"\(([0-9a-fA-F]{40})\)", commit_message)

            if hash_match:

                real_commit = hash_match.group(1)

                report(f"-- Extracted source commit: {real_commit[:12]}...")

                return real_commit

            else:

                raise RuntimeError(

                    f"Could not parse commit hash from nightly commit message: {commit_message}"

                )





                            

def get_latest_nightly_version(variant: str = "cpu") -> str:

    

                                                                        

    nightly_index_url = f"https://download.pytorch.org/whl/nightly/{variant}/"



                                             

    output = subprocess.check_output(

        [

            "uvx",

            "pip",

            "index",

            "versions",

            "--index-url",

            nightly_index_url,

            "--pre",

            "torch",

        ],

        text=True,

        timeout=30,

    )



                                                    

                                                                            

    first_line = output.strip().split("\n")[0]

    if "(" in first_line and ")" in first_line:

                                                              

        version = first_line.split("(")[1].split(")")[0]

        return version



    raise RuntimeError(f"Could not parse version from pip index output: {first_line}")





                            

def download_and_extract_nightly_wheel(version: str) -> None:

    



                                                                     

    variant = extract_variant_from_version(version)

    nightly_index_url = f"https://download.pytorch.org/whl/nightly/{variant}/"



                                           

    torch_version_spec = f"torch=={version}"



                                                  

    with tempfile.TemporaryDirectory(prefix="pytorch-nightly-") as temp_dir:

        temp_path = Path(temp_dir)



                                                        

        download_cmd = [

            "uvx",

            "pip",

            "download",

            "--index-url",

            nightly_index_url,

            "--pre",

            "--no-deps",

            "--dest",

            str(temp_path),

            torch_version_spec,

        ]



        report("-- Downloading nightly PyTorch wheel...")

        result = subprocess.run(download_cmd, capture_output=True, text=True)

        if result.returncode != 0:

                                                                                         

            variant = extract_variant_from_version(version)

            try:

                report(f"-- Detecting latest {variant} nightly version...")

                latest_version = get_latest_nightly_version(variant)

                error_msg = f"Failed to download nightly wheel for version {version}: {result.stderr.strip()}"

                error_msg += (

                    f"\n\nLatest available {variant} nightly version: {latest_version}"

                )

                error_msg += f'\nTry: USE_NIGHTLY="{latest_version}"'



                                                              

                git_hash = get_nightly_git_hash(latest_version)

                error_msg += f"\n\nIMPORTANT: You must checkout the matching source commit:\ngit checkout {git_hash}"

            except Exception:

                                                                              

                try:

                    report("-- Detecting latest CPU nightly version...")

                    latest_version = get_latest_nightly_version("cpu")

                    error_msg = f"Failed to download nightly wheel for version {version}: {result.stderr.strip()}"

                    error_msg += f"\n\nCould not find {variant} nightlies. Latest available CPU nightly version: {latest_version}"

                    error_msg += f'\nTry: USE_NIGHTLY="{latest_version}"'

                except Exception:

                    error_msg = f"Failed to download nightly wheel for version {version}: {result.stderr.strip()}"

                    error_msg += "\n\nCould not determine latest nightly version. "

                    error_msg += "Check https://download.pytorch.org/whl/nightly/ for available versions."



            raise RuntimeError(error_msg)



                                        

        wheel_files = list(temp_path.glob("torch-*.whl"))

        if not wheel_files:

            raise RuntimeError("No torch wheel found after download")

        elif len(wheel_files) > 1:

            raise RuntimeError(f"Multiple torch wheels found: {wheel_files}")



        wheel_file = wheel_files[0]

        report(f"-- Downloaded wheel: {wheel_file.name}")



                           

        with tempfile.TemporaryDirectory(

            prefix="pytorch-wheel-extract-"

        ) as extract_dir:

            extract_path = Path(extract_dir)



                                                       

            with zipfile.ZipFile(wheel_file, "r") as zip_ref:

                zip_ref.extractall(extract_path)



                                                             

            torch_dirs = list(extract_path.glob("torch"))

            if not torch_dirs:

                                                               

                torch_dirs = list(extract_path.glob("*/torch"))



            if not torch_dirs:

                raise RuntimeError("Could not find torch directory in extracted wheel")



            source_torch_dir = torch_dirs[0]

            target_torch_dir = TORCH_DIR



            report(

                f"-- Extracting wheel contents from {source_torch_dir} to {target_torch_dir}"

            )



                                                                            

                                                                   

            files_to_copy: list[Path] = []



                                                

            if IS_LINUX:

                files_to_copy.extend(source_torch_dir.glob("*.so"))

                files_to_copy.extend(

                    (source_torch_dir / "lib").glob("*.so*")

                    if (source_torch_dir / "lib").exists()

                    else []

                )

            elif IS_DARWIN:

                files_to_copy.extend(source_torch_dir.glob("*.so"))

                files_to_copy.extend(

                    (source_torch_dir / "lib").glob("*.dylib")

                    if (source_torch_dir / "lib").exists()

                    else []

                )

            elif IS_WINDOWS:

                files_to_copy.extend(source_torch_dir.glob("*.pyd"))

                files_to_copy.extend(

                    (source_torch_dir / "lib").glob("*.lib")

                    if (source_torch_dir / "lib").exists()

                    else []

                )

                files_to_copy.extend(

                    (source_torch_dir / "lib").glob("*.dll")

                    if (source_torch_dir / "lib").exists()

                    else []

                )



                                                 

            essential_items = ["version.py", "bin", "include", "lib"]

            for item_name in essential_items:

                item_path = source_torch_dir / item_name

                if item_path.exists():

                    files_to_copy.append(item_path)



                                                  

            testing_generated = source_torch_dir / "testing" / "_internal" / "generated"

            if testing_generated.exists():

                files_to_copy.append(testing_generated)



                                                

            for src_path in files_to_copy:

                rel_path = src_path.relative_to(source_torch_dir)

                dst_path = target_torch_dir / rel_path



                                                                                

                if src_path.is_dir():

                                                                      

                    dst_path.mkdir(parents=True, exist_ok=True)

                                                                   

                    for src_item in src_path.iterdir():

                        dst_item = dst_path / src_item.name

                        if src_item.is_dir():

                                                                                                

                            shutil.copytree(src_item, dst_item, dirs_exist_ok=True)

                        else:

                                                                              

                            shutil.copy2(src_item, dst_item)

                else:

                                                             

                    if dst_path.exists():

                        dst_path.unlink()

                    dst_path.parent.mkdir(parents=True, exist_ok=True)

                    shutil.copy2(src_path, dst_path)



                report(f"   Copied {rel_path}")



    report("-- Nightly wheel extraction completed")





                                                

def build_deps() -> None:

    report(f"-- Building version {TORCH_VERSION}")



                                

                                                                                     

    nightly_version = os.getenv("USE_NIGHTLY")

    if nightly_version is not None:

        import re



        if (

            nightly_version == ""

            or nightly_version == "cpu"

            or re.match(r"^cu\d+$", nightly_version)

            or re.match(r"^rocm\d+\.\d+$", nightly_version)

        ):

                                                                                        

            variant = "cpu" if nightly_version == "" else nightly_version

            report(f"-- Detecting latest {variant} nightly version...")

            latest_version = get_latest_nightly_version(variant)

                                                                         

            git_hash = get_nightly_git_hash(latest_version)



            if nightly_version == "":

                error_msg = f"USE_NIGHTLY cannot be empty. Latest available version: {latest_version}\n"

            else:

                error_msg = (

                    "USE_NIGHTLY requires a specific version, not just a variant. "

                    "Latest available {nightly_version} version: {latest_version}\n"

                )



            error_msg += f'Try: USE_NIGHTLY="{latest_version}"'

            error_msg += f"\n\nIMPORTANT: You must checkout the matching source commit for this binary:\ngit checkout {git_hash}"

            raise RuntimeError(error_msg)

        else:

                                        

            report(

                f"-- USE_NIGHTLY={nightly_version} detected, downloading nightly wheel"

            )

            download_and_extract_nightly_wheel(nightly_version)

            return



    check_submodules()

    check_pydep("yaml", "pyyaml")

    build_pytorch(

        version=TORCH_VERSION,

        cmake_python_library=CMAKE_PYTHON_LIBRARY.as_posix(),

        build_python=not BUILD_LIBTORCH_WHL,

        rerun_cmake=RERUN_CMAKE,

        cmake_only=CMAKE_ONLY,

        cmake=cmake,

    )



    if CMAKE_ONLY:

        report(

            'Finished running cmake. Run "ccmake build" or '

            '"cmake-gui build" to adjust build options and '

            '"python -m pip install --no-build-isolation -v ." to build.'

        )

        sys.exit()



                                           

                                             

    sym_files = [

        CWD / "tools/shared/_utils_internal.py",

        CWD / "torch/utils/benchmark/utils/valgrind_wrapper/callgrind.h",

        CWD / "torch/utils/benchmark/utils/valgrind_wrapper/valgrind.h",

    ]

    orig_files = [

        CWD / "torch/_utils_internal.py",

        CWD / "third_party/valgrind-headers/callgrind.h",

        CWD / "third_party/valgrind-headers/valgrind.h",

    ]

    for sym_file, orig_file in zip(sym_files, orig_files):

        same = False

        if sym_file.exists():

            if filecmp.cmp(sym_file, orig_file):

                same = True

            else:

                sym_file.unlink()

        if not same:

            shutil.copyfile(orig_file, sym_file)





                                                                                

                              

                                                                                



missing_pydep = """
Missing build dependency: Unable to `import {importname}`.
Please install it via `conda install {module}` or `pip install {module}`
""".strip()





def check_pydep(importname: str, module: str) -> None:

    try:

        importlib.import_module(importname)

    except ImportError as e:

        raise RuntimeError(

            missing_pydep.format(importname=importname, module=module)

        ) from e





class build_ext(setuptools.command.build_ext.build_ext):

    def _embed_libomp(self) -> None:

                                                                            

        build_lib = Path(self.build_lib)

        build_torch_lib_dir = build_lib / "torch" / "lib"

        build_torch_include_dir = build_lib / "torch" / "include"

        libtorch_cpu_path = build_torch_lib_dir / "libtorch_cpu.dylib"

        if not libtorch_cpu_path.exists():

            return

                                          

        otool_cmds = (

            subprocess.check_output(["otool", "-l", str(libtorch_cpu_path)])

            .decode("utf-8")

            .split("\n")

        )

        rpaths: list[str] = []

        libs: list[str] = []

        for idx, line in enumerate(otool_cmds):

            if line.strip() == "cmd LC_LOAD_DYLIB":

                lib_name = otool_cmds[idx + 2].strip()

                assert lib_name.startswith("name ")

                libs.append(lib_name.split(" ", 1)[1].rsplit("(", 1)[0][:-1])



            if line.strip() == "cmd LC_RPATH":

                rpath = otool_cmds[idx + 2].strip()

                assert rpath.startswith("path ")

                rpaths.append(rpath.split(" ", 1)[1].rsplit("(", 1)[0][:-1])



        omplib_path: str = get_cmake_cache_vars()["OpenMP_libomp_LIBRARY"]                            

        omplib_name: str = get_cmake_cache_vars()["OpenMP_C_LIB_NAMES"]                            

        omplib_name += ".dylib"

        omplib_rpath_path = os.path.join("@rpath", omplib_name)



                                                          

                                                                                                            

                                                                                                              

        if not any(c in libs for c in [omplib_path, omplib_rpath_path]):

            return



                                                   

        target_lib = build_torch_lib_dir / omplib_name

        libomp_relocated = False

        install_name_tool_args: list[str] = []

        for rpath in rpaths:

            source_lib = os.path.join(rpath, omplib_name)

            if not os.path.exists(source_lib):

                continue

            self.copy_file(source_lib, target_lib)

                                                               

                                                                                      

                                                                                       

                                                                                  

            install_name_tool_args = [

                "-rpath",

                rpath,

                "@loader_path",

            ]

            libomp_relocated = True

            break

        if not libomp_relocated and os.path.exists(omplib_path):

            self.copy_file(omplib_path, target_lib)

            install_name_tool_args = [

                "-change",

                omplib_path,

                omplib_rpath_path,

            ]

            if "@loader_path" not in rpaths:

                install_name_tool_args += [

                    "-add_rpath",

                    "@loader_path",

                ]

            libomp_relocated = True

        if libomp_relocated:

            install_name_tool_args = [

                "install_name_tool",

                *install_name_tool_args,

                str(libtorch_cpu_path),

            ]

            subprocess.check_call(install_name_tool_args)

                                                                        

        omp_cflags: str = get_cmake_cache_vars()["OpenMP_C_FLAGS"]                            

        if not omp_cflags:

            return

        for include_dir in [

            Path(f.removeprefix("-I"))

            for f in omp_cflags.split(" ")

            if f.startswith("-I")

        ]:

            omp_h = include_dir / "omp.h"

            if not omp_h.exists():

                continue

            target_omp_h = build_torch_include_dir / "omp.h"

            self.copy_file(omp_h, target_omp_h)

            break



    def run(self) -> None:

                                                                                                  

                                                                            

        cmake_cache_vars = get_cmake_cache_vars()

        if cmake_cache_vars["USE_NUMPY"]:

            report("-- Building with NumPy bindings")

        else:

            report("-- NumPy not found")

        if cmake_cache_vars["USE_CUDNN"]:

            report(

                "-- Detected cuDNN at "

                f"{cmake_cache_vars['CUDNN_LIBRARY']}, "

                f"{cmake_cache_vars['CUDNN_INCLUDE_DIR']}"

            )

        else:

            report("-- Not using cuDNN")

        if cmake_cache_vars["USE_CUDA"]:

            report(f"-- Detected CUDA at {cmake_cache_vars['CUDA_TOOLKIT_ROOT_DIR']}")

        else:

            report("-- Not using CUDA")

        if cmake_cache_vars["USE_XPU"]:

            report(f"-- Detected XPU runtime at {cmake_cache_vars['SYCL_LIBRARY_DIR']}")

        else:

            report("-- Not using XPU")

        if cmake_cache_vars["USE_MKLDNN"]:

            report("-- Using MKLDNN")

            if cmake_cache_vars["USE_MKLDNN_ACL"]:

                report("-- Using Compute Library for the Arm architecture with MKLDNN")

            else:

                report(

                    "-- Not using Compute Library for the Arm architecture with MKLDNN"

                )

            if cmake_cache_vars["USE_MKLDNN_CBLAS"]:

                report("-- Using CBLAS in MKLDNN")

            else:

                report("-- Not using CBLAS in MKLDNN")

        else:

            report("-- Not using MKLDNN")

        if cmake_cache_vars["USE_NCCL"] and cmake_cache_vars["USE_SYSTEM_NCCL"]:

            report(

                "-- Using system provided NCCL library at "

                f"{cmake_cache_vars['NCCL_LIBRARIES']}, "

                f"{cmake_cache_vars['NCCL_INCLUDE_DIRS']}"

            )

        elif cmake_cache_vars["USE_NCCL"]:

            report("-- Building NCCL library")

        else:

            report("-- Not using NCCL")

        if cmake_cache_vars["USE_DISTRIBUTED"]:

            if IS_WINDOWS:

                report("-- Building without distributed package")

            else:

                report("-- Building with distributed package: ")

                report(f"  -- USE_TENSORPIPE={cmake_cache_vars['USE_TENSORPIPE']}")

                report(f"  -- USE_GLOO={cmake_cache_vars['USE_GLOO']}")

                report(f"  -- USE_MPI={cmake_cache_vars['USE_OPENMPI']}")

        else:

            report("-- Building without distributed package")

        if cmake_cache_vars["STATIC_DISPATCH_BACKEND"]:

            report(

                "-- Using static dispatch with "

                f"backend {cmake_cache_vars['STATIC_DISPATCH_BACKEND']}"

            )

        if cmake_cache_vars["USE_LIGHTWEIGHT_DISPATCH"]:

            report("-- Using lightweight dispatch")



        if cmake_cache_vars["USE_ITT"]:

            report("-- Using ITT")

        else:

            report("-- Not using ITT")



        super().run()



        if IS_DARWIN:

            self._embed_libomp()



                                                                      

        if IS_WINDOWS:

            build_temp = Path(self.build_temp)

            build_lib = Path(self.build_lib)



            ext_filename = self.get_ext_filename("_C")

            lib_filename = ".".join(ext_filename.split(".")[:-1]) + ".lib"



            export_lib = build_temp / "torch" / "csrc" / lib_filename

            target_lib = build_lib / "torch" / "lib" / "_C.lib"



                                                         

                                                        

            target_dir = target_lib.parent

            target_dir.mkdir(parents=True, exist_ok=True)

            self.copy_file(export_lib, target_lib)



    def build_extensions(self) -> None:

        self.create_compile_commands()



        build_lib = Path(self.build_lib).resolve()



                                  

        for ext in self.extensions:

            if ext.name != "functorch._C":

                continue

            fullname = self.get_ext_fullname(ext.name)

            filename = Path(self.get_ext_filename(fullname))

            src = filename.with_stem("functorch")

            dst = build_lib / filename

            if src.exists():

                report(f"Copying {ext.name} from {src} to {dst}")

                dst.parent.mkdir(parents=True, exist_ok=True)

                self.copy_file(src, dst)



        super().build_extensions()



    def get_outputs(self) -> list[str]:

        outputs = super().get_outputs()

        outputs.append(os.path.join(self.build_lib, "caffe2"))

        report(f"setup.py::get_outputs returning {outputs}")

        return outputs



    def create_compile_commands(self) -> None:

        def load(file: Path) -> list[dict[str, Any]]:

            return json.loads(file.read_text(encoding="utf-8"))



        ninja_files = (CWD / BUILD_DIR).glob("*compile_commands.json")

        cmake_files = (CWD / "torch" / "lib" / "build").glob("*/compile_commands.json")

        all_commands = [

            entry

            for f in itertools.chain(ninja_files, cmake_files)

            for entry in load(f)

        ]



                                                                

                                                           

                                                                        

                                                   

        for command in all_commands:

            if command["command"].startswith("gcc "):

                command["command"] = "g++ " + command["command"][4:]



        new_contents = json.dumps(all_commands, indent=2)

        contents = ""

        compile_commands_json = CWD / "compile_commands.json"

        if compile_commands_json.exists():

            contents = compile_commands_json.read_text(encoding="utf-8")

        if contents != new_contents:

            compile_commands_json.write_text(new_contents, encoding="utf-8")





class concat_license_files:

    



    def __init__(self, include_files: bool = False) -> None:

        self.f1 = CWD / "LICENSE"

        self.f2 = THIRD_PARTY_DIR / "LICENSES_BUNDLED.txt"

        self.include_files = include_files

        self.bsd_text = ""



    def __enter__(self) -> None:

        



        old_path = sys.path

        sys.path.append(str(THIRD_PARTY_DIR))

        try:

            from build_bundled import create_bundled                                  

        finally:

            sys.path = old_path



        self.bsd_text = self.f1.read_text(encoding="utf-8")



        with self.f1.open(mode="a", encoding="utf-8") as f1:

            f1.write("\n\n")

            create_bundled(

                str(THIRD_PARTY_DIR.resolve()),

                f1,

                include_files=self.include_files,

            )



    def __exit__(self, *exc_info: object) -> None:

        

        self.f1.write_text(self.bsd_text, encoding="utf-8")





                                                     

class bdist_wheel(setuptools.command.bdist_wheel.bdist_wheel):

    def run(self) -> None:

        with concat_license_files(include_files=True):

            super().run()



    def write_wheelfile(self, *args: Any, **kwargs: Any) -> None:

        super().write_wheelfile(*args, **kwargs)



        if BUILD_LIBTORCH_WHL:

            assert self.bdist_dir is not None

            bdist_dir = Path(self.bdist_dir)

                                                             

            for file in itertools.chain(

                bdist_dir.rglob("*.a"),

                bdist_dir.rglob("*.so"),

            ):

                if (bdist_dir / file.name).is_file():

                    file.unlink()

            for file in bdist_dir.rglob("*.py"):

                file.unlink()

                                                                           

            (bdist_dir / "torch" / "__init__.py").touch()





class clean(Command):

    user_options: ClassVar[list[tuple[str, str | None, str]]] = []



    def initialize_options(self) -> None:

        pass



    def finalize_options(self) -> None:

        pass



    def run(self) -> None:

        ignores = (CWD / ".gitignore").read_text(encoding="utf-8")

        for wildcard in filter(None, ignores.splitlines()):

            if wildcard.strip().startswith("#"):

                if "BEGIN NOT-CLEAN-FILES" in wildcard:

                                                                  

                    break

                                                    

            else:

                                                             

                wildcard = wildcard.lstrip("./")

                for filename in glob.iglob(wildcard):

                    try:

                        os.remove(filename)

                    except OSError:

                        shutil.rmtree(filename, ignore_errors=True)





                                                                               

class sdist(setuptools.command.sdist.sdist):

    def run(self) -> None:

        with concat_license_files():

            super().run()





def get_cmake_cache_vars() -> defaultdict[str, CMakeValue]:

    try:

        return defaultdict(lambda: False, cmake.get_cmake_cache_variables())

    except FileNotFoundError:

                                        

                                                                          

        return defaultdict(lambda: False)





def configure_extension_build() -> tuple[

    list[Extension],               

    dict[str, type[Command]],            

    list[str],            

    dict[str, list[str]],                

    list[str],                          

]:

    



    cmake_cache_vars = get_cmake_cache_vars()



                                                                                    

                             

                                                                                    



    library_dirs: list[str] = [str(TORCH_LIB_DIR)]

    extra_install_requires: list[str] = []



    if IS_WINDOWS:

                                                              

                                                         

        extra_link_args: list[str] = ["/NODEFAULTLIB:LIBCMT.LIB"]

                                       

                                                         

                                                        

        extra_compile_args: list[str] = ["/MD", "/FS", "/EHsc"]

    else:

        extra_link_args = []

        extra_compile_args = [

            "-Wall",

            "-Wextra",

            "-Wno-strict-overflow",

            "-Wno-unused-parameter",

            "-Wno-missing-field-initializers",

            "-Wno-unknown-pragmas",

                                                           

                                                         

                                                               

            "-fno-strict-aliasing",

        ]



    main_compile_args: list[str] = []

    main_libraries: list[str] = ["torch_python"]



    main_link_args: list[str] = []

    main_sources: list[str] = ["torch/csrc/stub.c"]



    if BUILD_LIBTORCH_WHL:

        main_libraries = ["torch"]

        main_sources = []



    if build_type.is_debug():

        if IS_WINDOWS:

            extra_compile_args += ["/Z7"]

            extra_link_args += ["/DEBUG:FULL"]

        else:

            extra_compile_args += ["-O0", "-g"]

            extra_link_args += ["-O0", "-g"]



    if build_type.is_rel_with_deb_info():

        if IS_WINDOWS:

            extra_compile_args += ["/Z7"]

            extra_link_args += ["/DEBUG:FULL"]

        else:

            extra_compile_args += ["-g"]

            extra_link_args += ["-g"]



                                                                                    

                                                       

    pytorch_extra_install_requires = os.getenv("PYTORCH_EXTRA_INSTALL_REQUIREMENTS")

    if pytorch_extra_install_requires:

        report(f"pytorch_extra_install_requirements: {pytorch_extra_install_requires}")

        extra_install_requires.extend(

            map(str.strip, pytorch_extra_install_requires.split("|"))

        )



                          

    if IS_DARWIN:

        macos_target_arch = os.getenv("CMAKE_OSX_ARCHITECTURES", "")

        if macos_target_arch in ["arm64", "x86_64"]:

            macos_sysroot_path = os.getenv("CMAKE_OSX_SYSROOT")

            if macos_sysroot_path is None:

                macos_sysroot_path = (

                    subprocess.check_output(

                        ["xcrun", "--show-sdk-path", "--sdk", "macosx"]

                    )

                    .decode("utf-8")

                    .strip()

                )

            extra_compile_args += [

                "-arch",

                macos_target_arch,

                "-isysroot",

                macos_sysroot_path,

            ]

            extra_link_args += ["-arch", macos_target_arch]



    def make_relative_rpath_args(path: str) -> list[str]:

        if IS_DARWIN:

            return ["-Wl,-rpath,@loader_path/" + path]

        elif IS_WINDOWS:

            return []

        else:

            return ["-Wl,-rpath,$ORIGIN/" + path]



                                                                                    

                                    

                                                                                    



    ext_modules: list[Extension] = []

                                                                                    

    includes = ["torch", "torch.*", "torchgen", "torchgen.*"]

                                                                                      

    excludes = ["tools", "tools.*", "caffe2", "caffe2.*"]

    if cmake_cache_vars["BUILD_FUNCTORCH"]:

        includes.extend(["functorch", "functorch.*"])

    else:

        excludes.extend(["functorch", "functorch.*"])

    packages = find_packages(include=includes, exclude=excludes)

    C = Extension(

        "torch._C",

        libraries=main_libraries,

        sources=main_sources,

        language="c",

        extra_compile_args=[

            *main_compile_args,

            *extra_compile_args,

        ],

        include_dirs=[],

        library_dirs=library_dirs,

        extra_link_args=[

            *extra_link_args,

            *main_link_args,

            *make_relative_rpath_args("lib"),

        ],

    )

    ext_modules.append(C)



                                                                                   

                                         

    if cmake_cache_vars["BUILD_FUNCTORCH"]:

        ext_modules.append(Extension(name="functorch._C", sources=[]))



    cmdclass = {

        "bdist_wheel": bdist_wheel,

        "build_ext": build_ext,

        "clean": clean,

        "sdist": sdist,

    }



    entry_points = {

        "console_scripts": [

            "torchrun = torch.distributed.run:main",

        ],

        "torchrun.logs_specs": [

            "default = torch.distributed.elastic.multiprocessing:DefaultLogsSpecs",

        ],

    }



    if cmake_cache_vars["USE_DISTRIBUTED"]:

                                                                

        entry_points["console_scripts"].append(

            "torchfrtrace = tools.flight_recorder.fr_trace:main",

        )

    return ext_modules, cmdclass, packages, entry_points, extra_install_requires





                                                                  

build_update_message = """
It is no longer necessary to use the 'build' or 'rebuild' targets

To install:
  $ python -m pip install --no-build-isolation -v .
To develop locally:
  $ python -m pip install --no-build-isolation -v -e .
To force cmake to re-generate native build files (off by default):
  $ CMAKE_FRESH=1 python -m pip install --no-build-isolation -v -e .
""".strip()





def print_box(msg: str) -> None:

    msg = textwrap.dedent(msg).strip()

    lines = ["", *msg.split("\n"), ""]

    max_width = max(len(l) for l in lines)

    print("+" + "-" * (max_width + 4) + "+", file=sys.stderr, flush=True)

    for line in lines:

        print(f"|  {line:<{max_width}s}  |", file=sys.stderr, flush=True)

    print("+" + "-" * (max_width + 4) + "+", file=sys.stderr, flush=True)





def main() -> None:

    if BUILD_LIBTORCH_WHL and BUILD_PYTHON_ONLY:

        raise RuntimeError(

            "Conflict: 'BUILD_LIBTORCH_WHL' and 'BUILD_PYTHON_ONLY' can't both be 1. "

            "Set one to 0 and rerun."

        )



    install_requires = [

        "filelock",

        "typing-extensions>=4.10.0",

        'setuptools ; python_version >= "3.12"',

        "sympy>=1.13.3",

        "networkx>=2.5.1",

        "jinja2",

        "fsspec>=0.8.5",

    ]

    if BUILD_PYTHON_ONLY:

        install_requires += [f"{LIBTORCH_PKG_NAME}=={TORCH_VERSION}"]



    if str2bool(os.getenv("USE_PRIORITIZED_TEXT_FOR_LD")):

        gen_linker_script(

            filein="cmake/prioritized_text.txt", fout="cmake/linker_script.ld"

        )

        linker_script_path = os.path.abspath("cmake/linker_script.ld")

        os.environ["LDFLAGS"] = os.getenv("LDFLAGS", "") + f" -T{linker_script_path}"

        os.environ["CFLAGS"] = (

            os.getenv("CFLAGS", "") + " -ffunction-sections -fdata-sections"

        )

        os.environ["CXXFLAGS"] = (

            os.getenv("CXXFLAGS", "") + " -ffunction-sections -fdata-sections"

        )

    elif platform.system() == "Linux" and platform.processor() == "aarch64":

        print_box(

            """
            WARNING: we strongly recommend enabling linker script optimization for ARM + CUDA.
            To do so please export USE_PRIORITIZED_TEXT_FOR_LD=1
            """

        )



                                                                           

                                                                       

    dist = Distribution()

    dist.script_name = os.path.basename(sys.argv[0])

    dist.script_args = sys.argv[1:]

    try:

        dist.parse_command_line()

    except setuptools.errors.BaseError as e:

        print(e, file=sys.stderr)

        sys.exit(1)



    mirror_files_into_torchgen()

    if RUN_BUILD_DEPS:

        build_deps()



    (

        ext_modules,

        cmdclass,

        packages,

        entry_points,

        extra_install_requires,

    ) = configure_extension_build()

    install_requires += extra_install_requires



    torch_package_data = [

        "py.typed",

        "bin/*",

        "test/*",

        "*.pyi",

        "**/*.pyi",

        "lib/*.pdb",

        "lib/**/*.pdb",

        "lib/*shm*",

        "lib/torch_shm_manager",

        "lib/*.h",

        "lib/**/*.h",

        "include/*.h",

        "include/**/*.h",

        "include/*.hpp",

        "include/**/*.hpp",

        "include/*.cuh",

        "include/**/*.cuh",

        "csrc/inductor/aoti_runtime/model.h",

        "_inductor/codegen/*.h",

        "_inductor/codegen/aoti_runtime/*.h",

        "_inductor/codegen/aoti_runtime/*.cpp",

        "_inductor/script.ld",

        "_inductor/kernel/flex/templates/*.jinja",

        "_export/serde/*.yaml",

        "_export/serde/*.thrift",

        "share/cmake/ATen/*.cmake",

        "share/cmake/Caffe2/*.cmake",

        "share/cmake/Caffe2/public/*.cmake",

        "share/cmake/Caffe2/Modules_CUDA_fix/*.cmake",

        "share/cmake/Caffe2/Modules_CUDA_fix/upstream/*.cmake",

        "share/cmake/Caffe2/Modules_CUDA_fix/upstream/FindCUDA/*.cmake",

        "share/cmake/Gloo/*.cmake",

        "share/cmake/Tensorpipe/*.cmake",

        "share/cmake/Torch/*.cmake",

        "utils/benchmark/utils/*.cpp",

        "utils/benchmark/utils/valgrind_wrapper/*.cpp",

        "utils/benchmark/utils/valgrind_wrapper/*.h",

        "utils/model_dump/skeleton.html",

        "utils/model_dump/code.js",

        "utils/model_dump/*.mjs",

        "_dynamo/graph_break_registry.json",

        "tools/dynamo/gb_id_mapping.py",

    ]



    if not BUILD_LIBTORCH_WHL:

        torch_package_data += [

            "lib/libtorch_python.so",

            "lib/libtorch_python.dylib",

            "lib/libtorch_python.dll",

        ]

    if not BUILD_PYTHON_ONLY:

        torch_package_data += [

            "lib/*.so*",

            "lib/*.dylib*",

            "lib/*.dll",

            "lib/*.lib",

        ]

                                                                                                

        aotriton_image_path = TORCH_DIR / "lib" / "aotriton.images"

        aks2_files = [

            file.relative_to(TORCH_DIR).as_posix()

            for file in aotriton_image_path.rglob("*")

            if file.is_file()

        ]

        torch_package_data += aks2_files

    if get_cmake_cache_vars()["USE_TENSORPIPE"]:

        torch_package_data += [

            "include/tensorpipe/*.h",

            "include/tensorpipe/**/*.h",

        ]

    if get_cmake_cache_vars()["USE_KINETO"]:

        torch_package_data += [

            "include/kineto/*.h",

            "include/kineto/**/*.h",

        ]

    torchgen_package_data = [

        "packaged/*",

        "packaged/**/*",

    ]

    package_data = {

        "torch": torch_package_data,

    }

    exclude_package_data = {}



    if not BUILD_LIBTORCH_WHL:

        package_data["torchgen"] = torchgen_package_data

        exclude_package_data["torchgen"] = ["*.py[co]"]

    else:

                                                  

        ext_modules = []



    setup(

        name=TORCH_PACKAGE_NAME,

        version=TORCH_VERSION,

        ext_modules=ext_modules,

        cmdclass=cmdclass,

        packages=packages,

        entry_points=entry_points,

        install_requires=install_requires,

        package_data=package_data,

        exclude_package_data=exclude_package_data,

                                                                      

                                                       

        include_package_data=False,

    )

    if EMIT_BUILD_WARNING:

        print_box(build_update_message)





if __name__ == "__main__":

    main()

