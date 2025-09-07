                      



import argparse

import contextlib

import copy

import glob

import json

import os

import platform

import re

import shutil

import signal

import subprocess

import sys

import tempfile

import time

from collections import defaultdict

from collections.abc import Sequence

from contextlib import ExitStack

from datetime import datetime

from importlib.metadata import PackageNotFoundError, version

from pathlib import Path

from typing import Any, cast, NamedTuple, Optional, Union



import torch

import torch.distributed as dist

from torch.multiprocessing import current_process, get_context

from torch.testing._internal.common_utils import (

    get_report_path,

    IS_CI,

    IS_MACOS,

    retry_shell,

    set_cwd,

    shell,

    TEST_CUDA,

    TEST_SAVE_XML,

    TEST_WITH_ASAN,

    TEST_WITH_ROCM,

    TEST_WITH_SLOW_GRADCHECK,

)





                                    

REPO_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(REPO_ROOT))



from tools.stats.import_test_stats import (

    ADDITIONAL_CI_FILES_FOLDER,

    TEST_CLASS_TIMES_FILE,

    TEST_TIMES_FILE,

)

from tools.stats.upload_metrics import add_global_metric, emit_metric

from tools.testing.discover_tests import (

    CPP_TEST_PATH,

    CPP_TEST_PREFIX,

    CPP_TESTS_DIR,

    parse_test_module,

    TESTS,

)

from tools.testing.do_target_determination_for_s3 import import_results

from tools.testing.target_determination.gen_artifact import gen_ci_artifact

from tools.testing.target_determination.heuristics.previously_failed_in_pr import (

    gen_additional_test_failures_file,

)

from tools.testing.target_determination.heuristics.utils import get_pr_number

from tools.testing.test_run import TestRun

from tools.testing.test_selections import (

    calculate_shards,

    get_test_case_configs,

    NUM_PROCS,

    ShardedTest,

    THRESHOLD,

)

from tools.testing.upload_artifacts import zip_and_upload_artifacts





                                                    

sys.path.remove(str(REPO_ROOT))





HAVE_TEST_SELECTION_TOOLS = True

TEST_CONFIG = os.getenv("TEST_CONFIG", "")

BUILD_ENVIRONMENT = os.getenv("BUILD_ENVIRONMENT", "")

RERUN_DISABLED_TESTS = os.getenv("PYTORCH_TEST_RERUN_DISABLED_TESTS", "0") == "1"

DISTRIBUTED_TEST_PREFIX = "distributed"

INDUCTOR_TEST_PREFIX = "inductor"

IS_SLOW = "slow" in TEST_CONFIG or "slow" in BUILD_ENVIRONMENT

IS_S390X = platform.machine() == "s390x"





                                 

                                                                                        

                                                                                             

                                                           

                                                                                                              

                                                      

 

                                                      

                                                                                                           

                                                                                             

                                                                                           

def maybe_set_hip_visible_devies():

                                                                                 

    if torch.version.hip:

        p = current_process()

        if p.name != "MainProcess":

                                                                         

            os.environ["HIP_VISIBLE_DEVICES"] = str(p._identity[0] % NUM_PROCS)





def strtobool(s):

    return s.lower() not in {"", "0", "false", "off"}





class TestChoices(list):

    def __init__(self, *args, **kwargs):

        super().__init__(args[0])



    def __contains__(self, item):

        return list.__contains__(self, parse_test_module(item))





FSDP_TEST = [test for test in TESTS if test.startswith("distributed/fsdp")]



WINDOWS_BLOCKLIST = [

    "distributed/nn/jit/test_instantiator",

    "distributed/rpc/test_faulty_agent",

    "distributed/rpc/test_tensorpipe_agent",

    "distributed/rpc/test_share_memory",

    "distributed/rpc/cuda/test_tensorpipe_agent",

    "distributed/pipeline/sync/skip/test_api",

    "distributed/pipeline/sync/skip/test_gpipe",

    "distributed/pipeline/sync/skip/test_inspect_skip_layout",

    "distributed/pipeline/sync/skip/test_leak",

    "distributed/pipeline/sync/skip/test_portal",

    "distributed/pipeline/sync/skip/test_stash_pop",

    "distributed/pipeline/sync/skip/test_tracker",

    "distributed/pipeline/sync/skip/test_verify_skippables",

    "distributed/pipeline/sync/test_balance",

    "distributed/pipeline/sync/test_bugs",

    "distributed/pipeline/sync/test_checkpoint",

    "distributed/pipeline/sync/test_copy",

    "distributed/pipeline/sync/test_deferred_batch_norm",

    "distributed/pipeline/sync/test_dependency",

    "distributed/pipeline/sync/test_inplace",

    "distributed/pipeline/sync/test_microbatch",

    "distributed/pipeline/sync/test_phony",

    "distributed/pipeline/sync/test_pipe",

    "distributed/pipeline/sync/test_pipeline",

    "distributed/pipeline/sync/test_stream",

    "distributed/pipeline/sync/test_transparency",

    "distributed/pipeline/sync/test_worker",

    "distributed/elastic/agent/server/test/api_test",

    "distributed/elastic/multiprocessing/api_test",

    "distributed/_shard/checkpoint/test_checkpoint"

    "distributed/_shard/checkpoint/test_file_system_checkpoint"

    "distributed/_shard/sharding_spec/test_sharding_spec",

    "distributed/_shard/sharding_plan/test_sharding_plan",

    "distributed/_shard/sharded_tensor/test_sharded_tensor",

    "distributed/_shard/sharded_tensor/test_sharded_tensor_reshard",

    "distributed/_shard/sharded_tensor/ops/test_embedding",

    "distributed/_shard/sharded_tensor/ops/test_embedding_bag",

    "distributed/_shard/sharded_tensor/ops/test_binary_cmp",

    "distributed/_shard/sharded_tensor/ops/test_init",

    "distributed/_shard/sharded_optim/test_sharded_optim",

] + FSDP_TEST



ROCM_BLOCKLIST = [

    "distributed/rpc/test_faulty_agent",

    "distributed/rpc/test_tensorpipe_agent",

    "distributed/rpc/test_share_memory",

    "distributed/rpc/cuda/test_tensorpipe_agent",

    "test_determination",

    "test_jit_legacy",

    "test_cuda_nvml_based_avail",

    "test_jit_cuda_fuser",

]



S390X_BLOCKLIST = [

                                             

    "dynamo/test_misc",

    "inductor/test_cpu_repro",

    "inductor/test_cpu_select_algorithm",

    "inductor/test_torchinductor_codegen_dynamic_shapes",

    "lazy/test_meta_kernel",

    "onnx/test_utility_funs",

    "profiler/test_profiler",

    "test_jit",

    "dynamo/test_utils",

    "test_nn",

                                                       

    "dynamo/test_dynamic_shapes",

    "test_quantization",

    "inductor/test_torchinductor",

    "inductor/test_torchinductor_dynamic_shapes",

    "inductor/test_torchinductor_opinfo",

                                                 

    "inductor/test_aot_inductor",

    "inductor/test_best_config",

    "inductor/test_cudacodecache",

    "inductor/test_inductor_utils",

    "inductor/test_inplacing_pass",

    "inductor/test_kernel_benchmark",

    "inductor/test_max_autotune",

    "inductor/test_move_constructors_to_cuda",

    "inductor/test_multi_kernel",

    "inductor/test_pattern_matcher",

    "inductor/test_perf",

    "inductor/test_select_algorithm",

    "inductor/test_snode_runtime",

    "inductor/test_triton_wrapper",

                                                   

    "inductor/test_custom_post_grad_passes",

    "inductor/test_mkldnn_pattern_matcher",

    "test_metal",

                                

    "onnx/test_models_quantized_onnxruntime",

    "onnx/test_pytorch_onnx_onnxruntime",

                                           

    "test_mps",

                                                      

    "test_decomp",

                                                      

    "test_model_exports_to_core_aten",

                                  

    "inductor/test_layout_optim",

    "test_fx",

                       

    "doctests",

                                         

    "test_tensorboard",

                                  

                                                              

    "dynamo/test_backends",

    "dynamo/test_modules",

    "inductor/test_config",

    "test_public_bindings",

    "test_testing",

                         

    "fx/test_z3_gradual_types",

    "test_proxy_tensor",

]



XPU_BLOCKLIST = [

    "test_autograd",

    "profiler/test_cpp_thread",

    "profiler/test_execution_trace",

    "profiler/test_memory_profiler",

    "profiler/test_profiler",

    "profiler/test_profiler_tree",

    "profiler/test_record_function",

    "profiler/test_torch_tidy",

]



XPU_TEST = [

    "test_xpu",

]



                                                                              

RUN_PARALLEL_BLOCKLIST = [

    "test_extension_utils",

    "test_cpp_extensions_jit",

    "test_cpp_extensions_stream_and_event",

    "test_cpp_extensions_mtia_backend",

    "test_jit_disabled",

    "test_mobile_optimizer",

    "test_multiprocessing",

    "test_multiprocessing_spawn",

    "test_namedtuple_return_api",

    "test_openreg",

    "test_overrides",

    "test_show_pickle",

    "test_tensorexpr",

    "test_cuda_primary_ctx",

    "test_cuda_trace",

    "inductor/test_benchmark_fusion",

    "test_cuda_nvml_based_avail",

                                      

    "test_autograd_fallback",

    "inductor/test_compiler_bisector",

] + FSDP_TEST



                                                                      

                                                                             

CI_SERIAL_LIST = [

    "test_nn",

    "test_fake_tensor",

    "test_cpp_api_parity",

    "test_reductions",

    "test_fx_backends",

    "test_cpp_extensions_jit",

    "test_torch",

    "test_tensor_creation_ops",

    "test_dispatch",

    "test_python_dispatch",                                                          

    "test_spectral_ops",                                                                                    

    "nn/test_pooling",

    "nn/test_convolution",                                                                                                     

    "distributions/test_distributions",

    "test_fx",                

    "functorch/test_memory_efficient_fusion",                          

    "test_utils",       

    "test_sort_and_select",       

    "test_backward_compatible_arguments",       

    "test_autocast",       

    "test_native_mha",       

    "test_module_hooks",       

    "inductor/test_max_autotune",

    "inductor/test_cutlass_backend",                                            

    "inductor/test_flex_attention",       

]

                                                                              

ONNX_SERIAL_LIST = [

    "onnx/test_models",

    "onnx/test_models_quantized_onnxruntime",

    "onnx/test_models_onnxruntime",

    "onnx/test_custom_ops",

    "onnx/test_utility_funs",

]



                                                                                                    

CORE_TEST_LIST = [

    "test_autograd",

    "test_autograd_fallback",

    "test_modules",

    "test_nn",

    "test_ops",

    "test_ops_gradients",

    "test_ops_fwd_gradients",

    "test_ops_jit",

    "test_torch",

]





                                                                      

SLOW_TEST_THRESHOLD = 300



DISTRIBUTED_TESTS_CONFIG = {}





if dist.is_available():

    num_gpus = torch.cuda.device_count()

    DISTRIBUTED_TESTS_CONFIG["test"] = {"WORLD_SIZE": "1"}

    if not TEST_WITH_ROCM and dist.is_mpi_available():

        DISTRIBUTED_TESTS_CONFIG["mpi"] = {

            "WORLD_SIZE": "3",

        }

    if dist.is_nccl_available() and num_gpus > 0:

        DISTRIBUTED_TESTS_CONFIG["nccl"] = {

            "WORLD_SIZE": f"{num_gpus}",

        }

    if dist.is_gloo_available():

        DISTRIBUTED_TESTS_CONFIG["gloo"] = {

                                                 

            "WORLD_SIZE": f"{num_gpus if num_gpus > 0 else 3}",

        }

    del num_gpus

                                          

                                                        

                                 

                                             

                                                           

                                    

                                         

                                                                                                  

                                                                                           

           



                                                                                     

SIGNALS_TO_NAMES_DICT = {

    getattr(signal, n): n for n in dir(signal) if n.startswith("SIG") and "_" not in n

}



CPP_EXTENSIONS_ERROR = """
Ninja (https://ninja-build.org) is required for some of the C++ extensions
tests, but it could not be found. Install ninja with `pip install ninja`
or `conda install ninja`. Alternatively, disable said tests with
`run_test.py --exclude test_cpp_extensions_aot_ninja test_cpp_extensions_jit`.
"""



PYTORCH_COLLECT_COVERAGE = bool(os.environ.get("PYTORCH_COLLECT_COVERAGE"))



JIT_EXECUTOR_TESTS = [

    "test_jit_profiling",

    "test_jit_legacy",

    "test_jit_fuser_legacy",

]



INDUCTOR_TESTS = [test for test in TESTS if test.startswith(INDUCTOR_TEST_PREFIX)]

DISTRIBUTED_TESTS = [test for test in TESTS if test.startswith(DISTRIBUTED_TEST_PREFIX)]

TORCH_EXPORT_TESTS = [test for test in TESTS if test.startswith("export")]

AOT_DISPATCH_TESTS = [

    test for test in TESTS if test.startswith("functorch/test_aotdispatch")

]

FUNCTORCH_TESTS = [test for test in TESTS if test.startswith("functorch")]

ONNX_TESTS = [test for test in TESTS if test.startswith("onnx")]





def _is_cpp_test(test):

                                                                              

                                                                

    return test.startswith(CPP_TEST_PREFIX) and not test.startswith("cpp_extensions")





CPP_TESTS = [test for test in TESTS if _is_cpp_test(test)]



TESTS_REQUIRING_LAPACK = [

    "distributions/test_constraints",

    "distributions/test_distributions",

]



                                                                 

TESTS_NOT_USING_GRADCHECK = [

                                                                           

                                                    

    "doctests",

    "test_meta",

    "test_hub",

    "test_fx",

    "test_decomp",

    "test_cpp_extensions_jit",

    "test_jit",

    "test_matmul_cuda",

    "test_ops",

    "test_ops_jit",

    "dynamo/test_recompile_ux",

    "inductor/test_compiled_optimizers",

    "inductor/test_cutlass_backend",

    "inductor/test_max_autotune",

    "inductor/test_select_algorithm",

    "inductor/test_smoke",

    "test_quantization",

]





def print_to_stderr(message):

    print(message, file=sys.stderr)





def get_executable_command(options, disable_coverage=False, is_cpp_test=False):

    if options.coverage and not disable_coverage:

        if not is_cpp_test:

            executable = ["coverage", "run", "--parallel-mode", "--source=torch"]

        else:

                                                          

            executable = []

    else:

        if not is_cpp_test:

            executable = [sys.executable, "-bb"]

        else:

            executable = ["pytest"]



    return executable





def run_test(

    test_module: ShardedTest,

    test_directory,

    options,

    launcher_cmd=None,

    extra_unittest_args=None,

    env=None,

    print_log=True,

) -> int:

    scribe_token = os.getenv("SCRIBE_GRAPHQL_ACCESS_TOKEN", "")

    if scribe_token:

        print_to_stderr("SCRIBE_GRAPHQL_ACCESS_TOKEN is set")

    else:

        print_to_stderr("SCRIBE_GRAPHQL_ACCESS_TOKEN is NOT set")



    env = env or os.environ.copy()

    maybe_set_hip_visible_devies()

    unittest_args = options.additional_args.copy()

    test_file = test_module.name

    stepcurrent_key = test_file



    is_distributed_test = test_file.startswith(DISTRIBUTED_TEST_PREFIX)

    is_cpp_test = _is_cpp_test(test_file)

                                                                                     

                                                                                    

                                      

    if is_cpp_test and RERUN_DISABLED_TESTS:

        print_to_stderr(

            "Skipping C++ tests when running under RERUN_DISABLED_TESTS mode"

        )

        return 0



    if is_cpp_test:

        stepcurrent_key = f"{test_file}_{os.urandom(8).hex()}"

    else:

        unittest_args.extend(

            [

                f"--shard-id={test_module.shard}",

                f"--num-shards={test_module.num_shards}",

            ]

        )

        stepcurrent_key = f"{test_file}_{test_module.shard}_{os.urandom(8).hex()}"



    if options.verbose:

        unittest_args.append(f"-{'v' * options.verbose}")                     



    if test_file in RUN_PARALLEL_BLOCKLIST:

        unittest_args = [

            arg for arg in unittest_args if not arg.startswith("--run-parallel")

        ]



    if extra_unittest_args:

        assert isinstance(extra_unittest_args, list)

        unittest_args.extend(extra_unittest_args)



                                                    

    if options.pytest:

        unittest_args.extend(

            get_pytest_args(

                options,

                is_cpp_test=is_cpp_test,

                is_distributed_test=is_distributed_test,

            )

        )

        unittest_args.extend(test_module.get_pytest_args())

        replacement = {"-f": "-x", "-dist=loadfile": "--dist=loadfile"}

        unittest_args = [replacement.get(arg, arg) for arg in unittest_args]



    if options.showlocals:

        if options.pytest:

            unittest_args.extend(["--showlocals", "--tb=long", "--color=yes"])

        else:

            unittest_args.append("--locals")



                                                                                       

                                                                         

    if IS_CI and not is_cpp_test:

        ci_args = ["--import-slow-tests", "--import-disabled-tests"]

        if RERUN_DISABLED_TESTS:

            ci_args.append("--rerun-disabled-tests")

                                                                              

        unittest_args.extend(ci_args)



    if test_file in PYTEST_SKIP_RETRIES:

        if not options.pytest:

            raise RuntimeError(

                "A test running without pytest cannot skip retries using "

                "the PYTEST_SKIP_RETRIES set."

            )

        unittest_args = [arg for arg in unittest_args if "--reruns" not in arg]



                                                   

    executable = get_executable_command(options, is_cpp_test=is_cpp_test)

    if not executable:

                                                                                    

                                                                              

        return 0



    if is_cpp_test:

                                                      

        if CPP_TESTS_DIR:

            cpp_test = os.path.join(

                CPP_TESTS_DIR,

                test_file.replace(f"{CPP_TEST_PREFIX}/", ""),

            )

        else:

            cpp_test = os.path.join(

                Path(test_directory).parent,

                CPP_TEST_PATH,

                test_file.replace(f"{CPP_TEST_PREFIX}/", ""),

            )



        argv = [

            cpp_test if sys.platform != "win32" else cpp_test + ".exe"

        ] + unittest_args

    else:

                                                                                 

                                                                               

        argv = [test_file + ".py"] + unittest_args



    os.makedirs(REPO_ROOT / "test" / "test-reports", exist_ok=True)

    if options.pipe_logs:

        log_fd, log_path = tempfile.mkstemp(

            dir=REPO_ROOT / "test" / "test-reports",

            prefix=f"{sanitize_file_name(str(test_module))}_",

            suffix="_toprint.log",

        )

        os.close(log_fd)



    command = (launcher_cmd or []) + executable + argv

    should_retry = (

        "--subprocess" not in command

        and not RERUN_DISABLED_TESTS

        and not is_cpp_test

        and "-n" not in command

    )

    timeout = (

        None

        if not options.enable_timeout

        else THRESHOLD * 6

        if IS_SLOW

        else THRESHOLD * 3

        if should_retry

        and isinstance(test_module, ShardedTest)

        and test_module.time is not None

        else THRESHOLD * 3

        if is_cpp_test

        else None

    )

    print_to_stderr(f"Executing {command} ... [{datetime.now()}]")



    with ExitStack() as stack:

        output = None

        if options.pipe_logs:

            output = stack.enter_context(open(log_path, "w"))



        if should_retry:

            ret_code, was_rerun = run_test_retries(

                command,

                test_directory,

                env,

                timeout,

                stepcurrent_key,

                output,

                options.continue_through_error,

                test_file,

            )

        else:

            command.extend([f"--sc={stepcurrent_key}", "--print-items"])

            ret_code, was_rerun = retry_shell(

                command,

                test_directory,

                stdout=output,

                stderr=output,

                env=env,

                timeout=timeout,

                retries=0,

            )



                                                                             

                                                                              

                                                                              

                                                                               

                                                                             

                                                                       

            ret_code = 0 if ret_code == 5 else ret_code



    if options.pipe_logs and print_log:

        handle_log_file(

            test_module, log_path, failed=(ret_code != 0), was_rerun=was_rerun

        )

    return ret_code





def install_cpp_extensions(cpp_extensions_test_dir, env=os.environ):

                                                 

    cpp_extensions_test_build_dir = os.path.join(cpp_extensions_test_dir, "build")

    if os.path.exists(cpp_extensions_test_build_dir):

        shutil.rmtree(cpp_extensions_test_build_dir)



                                           

                                                   

    cmd = [sys.executable, "setup.py", "install", "--root", "./install"]

    return_code = shell(cmd, cwd=cpp_extensions_test_dir, env=env)

    if return_code != 0:

        return None, return_code



    install_directory = ""

                                                              

    for root, directories, _ in os.walk(

        os.path.join(cpp_extensions_test_dir, "install")

    ):

        for directory in directories:

            if "-packages" in directory:

                install_directory = os.path.join(root, directory)



    assert install_directory, "install_directory must not be empty"

    return install_directory, 0





@contextlib.contextmanager

def extend_python_path(install_directories):

    python_path = os.environ.get("PYTHONPATH", "")

    try:

        os.environ["PYTHONPATH"] = os.pathsep.join(install_directories + [python_path])

        yield

    finally:

        os.environ["PYTHONPATH"] = python_path





def try_set_cpp_stack_traces(env, command, set=True):

                                                

    env = env or {}

    env["TORCH_SHOW_CPP_STACKTRACES"] = "1" if set else "0"

    return env





def run_test_retries(

    command,

    test_directory,

    env,

    timeout,

    stepcurrent_key,

    output,

    continue_through_error,

    test_file,

):

                                                                               

                                                                               

                            

     

                                                              

     

                                                                               

                                                                             

                                                                              

                                                                              

                                              



    def print_to_file(s):

        print(s, file=output, flush=True)



    num_failures = defaultdict(int)



    print_items = ["--print-items"]

    sc_command = f"--sc={stepcurrent_key}"

    while True:

        ret_code, _ = retry_shell(

            command + [sc_command] + print_items,

            test_directory,

            stdout=output,

            stderr=output,

            env=env,

            timeout=timeout,

            retries=0,                                                                                           

        )

        ret_code = 0 if ret_code == 5 else ret_code

        if ret_code == 0 and not sc_command.startswith("--rs="):

            break                                                 

        signal_name = f" ({SIGNALS_TO_NAMES_DICT[-ret_code]})" if ret_code < 0 else ""

        print_to_file(f"Got exit code {ret_code}{signal_name}")



                                   

        try:

            with open(

                REPO_ROOT / ".pytest_cache/v/cache/stepcurrent" / stepcurrent_key

            ) as f:

                current_failure = f.read()

        except FileNotFoundError:

            print_to_file(

                "No stepcurrent file found. Either pytest didn't get to run (e.g. import error)"

                + " or file got deleted (contact dev infra)"

            )

            break



        env = try_set_cpp_stack_traces(env, command, set=False)

        if ret_code != 0:

            num_failures[current_failure] += 1



        if ret_code == 0:

                                                                            

                                 

            sc_command = f"--scs={stepcurrent_key}"

            print_to_file(

                "Test succeeeded in new process, continuing with the rest of the tests"

            )

        elif num_failures[current_failure] >= 3:

            if not continue_through_error:

                print_to_file("Stopping at first consistent failure")

                break

            sc_command = f"--scs={stepcurrent_key}"

            print_to_file(

                "Test failed consistently, "

                "continuing with the rest of the tests due to continue-through-error being set"

            )

        else:

            env = try_set_cpp_stack_traces(env, command, set=True)

            sc_command = f"--rs={stepcurrent_key}"

            print_to_file("Retrying single test...")

        print_items = []                                                         



    if "null" in num_failures:

        num_failures[f"'{test_file}'"] = num_failures.pop("null")

    consistent_failures = [x[1:-1] for x in num_failures.keys() if num_failures[x] >= 3]

    flaky_failures = [x[1:-1] for x in num_failures.keys() if 0 < num_failures[x] < 3]

    if len(flaky_failures) > 0:

        print_to_file(

            "The following tests failed and then succeeded when run in a new process"

            + f"{flaky_failures}",

        )

    if len(consistent_failures) > 0:

        print_to_file(f"The following tests failed consistently: {consistent_failures}")

        return 1, True

    return ret_code, any(x > 0 for x in num_failures.values())





def run_test_with_subprocess(test_module, test_directory, options):

    return run_test(

        test_module, test_directory, options, extra_unittest_args=["--subprocess"]

    )





def _test_cpp_extensions_aot(test_directory, options, use_ninja):

    if use_ninja:

        try:

            from torch.utils import cpp_extension



            cpp_extension.verify_ninja_availability()

        except RuntimeError:

            print_to_stderr(CPP_EXTENSIONS_ERROR)

            return 1



                                                 

    cpp_extensions_test_dir = os.path.join(test_directory, "cpp_extensions")

    cpp_extensions_test_build_dir = os.path.join(cpp_extensions_test_dir, "build")

    if os.path.exists(cpp_extensions_test_build_dir):

        shutil.rmtree(cpp_extensions_test_build_dir)



                                           

    shell_env = os.environ.copy()

    shell_env["USE_NINJA"] = str(1 if use_ninja else 0)

    install_cmd = [sys.executable, "setup.py", "install", "--root", "./install"]

    wheel_cmd = [sys.executable, "setup.py", "bdist_wheel"]

    return_code = shell(install_cmd, cwd=cpp_extensions_test_dir, env=shell_env)

    if return_code != 0:

        return return_code

    if sys.platform != "win32":

        exts_to_build = [

            (install_cmd, "no_python_abi_suffix_test"),

        ]

        if TEST_CUDA:

            exts_to_build.append((wheel_cmd, "python_agnostic_extension"))

            exts_to_build.append((install_cmd, "libtorch_agnostic_extension"))

        for cmd, extension_dir in exts_to_build:

            return_code = shell(

                cmd,

                cwd=os.path.join(cpp_extensions_test_dir, extension_dir),

                env=shell_env,

            )

            if return_code != 0:

                return return_code



    from shutil import copyfile



    os.environ["USE_NINJA"] = shell_env["USE_NINJA"]

    test_module = "test_cpp_extensions_aot" + ("_ninja" if use_ninja else "_no_ninja")

    copyfile(

        test_directory + "/test_cpp_extensions_aot.py",

        test_directory + "/" + test_module + ".py",

    )



    try:

        cpp_extensions = os.path.join(test_directory, "cpp_extensions")

        install_directories = []

                                                                  

        for root, directories, _ in os.walk(os.path.join(cpp_extensions, "install")):

            for directory in directories:

                if "-packages" in directory:

                    install_directories.append(os.path.join(root, directory))



        for root, directories, _ in os.walk(

            os.path.join(cpp_extensions, "libtorch_agnostic_extension", "install")

        ):

            for directory in directories:

                if "-packages" in directory:

                    install_directories.append(os.path.join(root, directory))



        with extend_python_path(install_directories):

            return run_test(ShardedTest(test_module, 1, 1), test_directory, options)

    finally:

        if os.path.exists(test_directory + "/" + test_module + ".py"):

            os.remove(test_directory + "/" + test_module + ".py")

        os.environ.pop("USE_NINJA")





def test_cpp_extensions_aot_ninja(test_module, test_directory, options):

    return _test_cpp_extensions_aot(test_directory, options, use_ninja=True)





def test_cpp_extensions_aot_no_ninja(test_module, test_directory, options):

    return _test_cpp_extensions_aot(test_directory, options, use_ninja=False)





def test_autoload_enable(test_module, test_directory, options):

    return _test_autoload(test_directory, options, enable=True)





def test_autoload_disable(test_module, test_directory, options):

    return _test_autoload(test_directory, options, enable=False)





def _test_autoload(test_directory, options, enable=True):

    cpp_extensions_test_dir = os.path.join(test_directory, "cpp_extensions")

    install_directory, return_code = install_cpp_extensions(cpp_extensions_test_dir)

    if return_code != 0:

        return return_code



    try:

        os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = str(int(enable))

        with extend_python_path([install_directory]):

            cmd = [sys.executable, "test_autoload.py"]

            return_code = shell(cmd, cwd=test_directory, env=os.environ)

            return return_code

    finally:

        os.environ.pop("TORCH_DEVICE_BACKEND_AUTOLOAD")





def run_test_with_openreg(test_module, test_directory, options):

    openreg_dir = os.path.join(

        test_directory, "cpp_extensions", "open_registration_extension", "torch_openreg"

    )

    install_dir, return_code = install_cpp_extensions(openreg_dir)

    if return_code != 0:

        return return_code



    with extend_python_path([install_dir]):

        return run_test(test_module, test_directory, options)





def test_distributed(test_module, test_directory, options):

                                          

    mpi_available = subprocess.call(

        "command -v mpiexec", shell=True

    ) == 0 and sys.version_info < (3, 9)

    if options.verbose and not mpi_available:

        print_to_stderr("MPI not available -- MPI backend tests will be skipped")



    config = DISTRIBUTED_TESTS_CONFIG

    for backend, env_vars in config.items():

        if sys.platform == "win32" and backend != "gloo":

            continue

        if backend == "mpi" and not mpi_available:

            continue

        for with_init_file in {True, False}:

            if sys.platform == "win32" and not with_init_file:

                continue

            tmp_dir = tempfile.mkdtemp()

            init_method = "file" if with_init_file else "env"

            if options.verbose:

                with_init = f"with {init_method} init_method"

                print_to_stderr(

                    f"Running distributed tests for the {backend} backend {with_init}"

                )

            old_environ = dict(os.environ)

            os.environ["TEMP_DIR"] = tmp_dir

            os.environ["BACKEND"] = backend

            os.environ.update(env_vars)

            report_tag = f"dist-{backend}" if backend != "test" else ""

            report_tag += f"-init-{init_method}"

            os.environ["TEST_REPORT_SOURCE_OVERRIDE"] = report_tag

            try:

                os.mkdir(os.path.join(tmp_dir, "barrier"))

                os.mkdir(os.path.join(tmp_dir, "test_dir"))

                if backend == "mpi":

                                                        

                    with open(os.devnull, "w") as devnull:

                        allowrunasroot_opt = (

                            "--allow-run-as-root"

                            if subprocess.call(

                                'mpiexec --allow-run-as-root -n 1 bash -c ""',

                                shell=True,

                                stdout=devnull,

                                stderr=subprocess.STDOUT,

                            )

                            == 0

                            else ""

                        )

                        noprefix_opt = (

                            "--noprefix"

                            if subprocess.call(

                                f'mpiexec {allowrunasroot_opt} -n 1 --noprefix bash -c ""',

                                shell=True,

                                stdout=devnull,

                                stderr=subprocess.STDOUT,

                            )

                            == 0

                            else ""

                        )



                    mpiexec = ["mpiexec", "-n", "3", noprefix_opt, allowrunasroot_opt]



                    return_code = run_test(

                        test_module, test_directory, options, launcher_cmd=mpiexec

                    )

                else:

                    return_code = run_test(

                        test_module,

                        test_directory,

                        options,

                        extra_unittest_args=["--subprocess"],

                    )

                if return_code != 0:

                    return return_code

            finally:

                shutil.rmtree(tmp_dir)

                os.environ.clear()

                os.environ.update(old_environ)

    return 0





def run_doctests(test_module, test_directory, options):

    

    import xdoctest



    pkgpath = Path(torch.__file__).parent



    exclude_module_list = ["torch._vendor.*"]

    enabled = {

                                                

                                                       

                           

                         

                          

                            

        "lapack": 0,

        "cuda": 0,

        "cuda1": 0,

        "qengine": 0,

        "autograd_profiler": 0,

        "cpp_ext": 0,

        "monitor": 0,

        "onnx": "auto",

    }



                                                                              

    if enabled["cuda"] == "auto" and torch.cuda.is_available():

        enabled["cuda"] = True



    if (

        enabled["cuda1"] == "auto"

        and torch.cuda.is_available()

        and torch.cuda.device_count() > 1

    ):

        enabled["cuda1"] = True



    if enabled["lapack"] == "auto" and torch._C.has_lapack:

        enabled["lapack"] = True



    if enabled["qengine"] == "auto":

        try:

                                                                 

            import torch.ao.nn.quantized as nnq              



            torch.backends.quantized.engine = "qnnpack"

            torch.backends.quantized.engine = "fbgemm"

        except (ImportError, RuntimeError):

            ...

        else:

            enabled["qengine"] = True



    if enabled["onnx"] == "auto":

        try:

            import onnx              

            import onnxruntime              

            import onnxscript              

        except ImportError:

            exclude_module_list.append("torch.onnx.*")

            enabled["onnx"] = False

        else:

            enabled["onnx"] = True



                                       

    if enabled["cuda"]:

        os.environ["TORCH_DOCTEST_CUDA"] = "1"



    if enabled["cuda1"]:

        os.environ["TORCH_DOCTEST_CUDA1"] = "1"



    if enabled["lapack"]:

        os.environ["TORCH_DOCTEST_LAPACK"] = "1"



    if enabled["qengine"]:

        os.environ["TORCH_DOCTEST_QENGINE"] = "1"



    if enabled["autograd_profiler"]:

        os.environ["TORCH_DOCTEST_AUTOGRAD_PROFILER"] = "1"



    if enabled["cpp_ext"]:

        os.environ["TORCH_DOCTEST_CPP_EXT"] = "1"



    if enabled["monitor"]:

        os.environ["TORCH_DOCTEST_MONITOR"] = "1"



    if enabled["onnx"]:

        os.environ["TORCH_DOCTEST_ONNX"] = "1"



    if torch.mps.is_available():

        os.environ["TORCH_DOCTEST_MPS"] = "1"



    if 0:

                                                 

        os.environ["TORCH_DOCTEST_QUANTIZED_DYNAMIC"] = "1"

        os.environ["TORCH_DOCTEST_ANOMALY"] = "1"

        os.environ["TORCH_DOCTEST_AUTOGRAD"] = "1"

        os.environ["TORCH_DOCTEST_HUB"] = "1"

        os.environ["TORCH_DOCTEST_DATALOADER"] = "1"

        os.environ["TORCH_DOCTEST_FUTURES"] = "1"



    pkgpath = os.path.dirname(torch.__file__)



    xdoctest_config = {

        "global_exec": r"\n".join(

            [

                "from torch import nn",

                "import torch.nn.functional as F",

                "import torch",

            ]

        ),

        "analysis": "static",                                                      

        "style": "google",

        "options": "+IGNORE_WHITESPACE",

    }

    xdoctest_verbose = max(1, options.verbose)

    run_summary = xdoctest.runner.doctest_module(

        os.fspath(pkgpath),

        config=xdoctest_config,

        verbose=xdoctest_verbose,

        command=options.xdoctest_command,

        argv=[],

        exclude=exclude_module_list,

    )

    result = 1 if run_summary.get("n_failed", 0) else 0

    return result





def sanitize_file_name(file: str):

    return file.replace("\\", ".").replace("/", ".").replace(" ", "_")





def handle_log_file(

    test: ShardedTest, file_path: str, failed: bool, was_rerun: bool

) -> None:

    test = str(test)

    with open(file_path, errors="ignore") as f:

        full_text = f.read()



    new_file = "test/test-reports/" + sanitize_file_name(

        f"{test}_{os.urandom(8).hex()}_.log"

    )

    os.rename(file_path, REPO_ROOT / new_file)



    if not failed and not was_rerun and "=== RERUNS ===" not in full_text:

                                                                               

                                                            

        print_to_stderr(

            f"\n{test} was successful, full logs can be found in artifacts with path {new_file}"

        )

        for line in full_text.splitlines():

            if re.search("Running .* items in this shard:", line):

                print_to_stderr(line.rstrip())

        print_to_stderr("")

        return



                                  

    print_to_stderr(f"\nPRINTING LOG FILE of {test} ({new_file})")

    print_to_stderr(full_text)

    print_to_stderr(f"FINISHED PRINTING LOG FILE of {test} ({new_file})\n")





def get_pytest_args(options, is_cpp_test=False, is_distributed_test=False):

    if RERUN_DISABLED_TESTS:

                                                                                                  

                                                                                                  

                                                                                             

                                     

        count = 15 if is_distributed_test or TEST_WITH_ASAN else 50

                                                                                                    

                                                 

        rerun_options = ["--flake-finder", f"--flake-runs={count}"]

    else:

                                                                                                  

                 

        rerun_options = ["-x", "--reruns=2"]



    pytest_args = [

        "-vv",

        "-rfEX",

    ]

    if not is_cpp_test:

                                                                       

                                                                             

        pytest_args.extend(["-p", "no:xdist", "--use-pytest"])

    else:

                                                                                                  

                                                   

        pytest_args.extend(["-n", str(NUM_PROCS)])



        if TEST_SAVE_XML:

                                                                          

                                        

            test_report_path = get_report_path(pytest=True)

            pytest_args.extend(["--junit-xml-reruns", test_report_path])



    if options.pytest_k_expr:

        pytest_args.extend(["-k", options.pytest_k_expr])



    pytest_args.extend(rerun_options)

    return pytest_args





def run_ci_sanity_check(test: ShardedTest, test_directory, options):

    assert test.name == "test_ci_sanity_check_fail", (

        f"This handler only works for test_ci_sanity_check_fail, got {test.name}"

    )

    ret_code = run_test(test, test_directory, options, print_log=False)

                           

    if ret_code != 1:

        return 1

    test_reports_dir = str(REPO_ROOT / "test/test-reports")

                                                         

    for file in glob.glob(f"{test_reports_dir}/{test.name}*.log"):

        os.remove(file)

    for dirname in glob.glob(f"{test_reports_dir}/**/{test.name}"):

        shutil.rmtree(dirname)

    return 0





CUSTOM_HANDLERS = {

    "test_cuda_primary_ctx": run_test_with_subprocess,

    "test_cuda_nvml_based_avail": run_test_with_subprocess,

    "test_cuda_trace": run_test_with_subprocess,

    "test_cpp_extensions_aot_no_ninja": test_cpp_extensions_aot_no_ninja,

    "test_cpp_extensions_aot_ninja": test_cpp_extensions_aot_ninja,

    "distributed/test_distributed_spawn": test_distributed,

    "distributed/algorithms/quantization/test_quantization": test_distributed,

    "distributed/test_c10d_nccl": run_test_with_subprocess,

    "distributed/test_c10d_gloo": run_test_with_subprocess,

    "distributed/test_c10d_ucc": run_test_with_subprocess,

    "distributed/test_c10d_common": run_test_with_subprocess,

    "distributed/test_c10d_spawn_gloo": run_test_with_subprocess,

    "distributed/test_c10d_spawn_nccl": run_test_with_subprocess,

    "distributed/test_c10d_spawn_ucc": run_test_with_subprocess,

    "distributed/test_store": run_test_with_subprocess,

    "distributed/test_pg_wrapper": run_test_with_subprocess,

    "distributed/rpc/test_faulty_agent": run_test_with_subprocess,

    "distributed/rpc/test_tensorpipe_agent": run_test_with_subprocess,

    "distributed/rpc/test_share_memory": run_test_with_subprocess,

    "distributed/rpc/cuda/test_tensorpipe_agent": run_test_with_subprocess,

    "doctests": run_doctests,

    "test_ci_sanity_check_fail": run_ci_sanity_check,

    "test_autoload_enable": test_autoload_enable,

    "test_autoload_disable": test_autoload_disable,

    "test_openreg": run_test_with_openreg,

    "test_transformers_privateuse1": run_test_with_openreg,

}





PYTEST_SKIP_RETRIES = {"test_public_bindings"}





def parse_args():

    parser = argparse.ArgumentParser(

        description="Run the PyTorch unit test suite",

        epilog="where TESTS is any of: {}".format(", ".join(TESTS)),

        formatter_class=argparse.RawTextHelpFormatter,

    )

    parser.add_argument(

        "-v",

        "--verbose",

        action="count",

        default=0,

        help="Print verbose information and test-by-test results",

    )

    parser.add_argument(

        "--showlocals",

        action=argparse.BooleanOptionalAction,

        default=strtobool(os.environ.get("TEST_SHOWLOCALS", "False")),

        help="Show local variables in tracebacks (default: True)",

    )

    parser.add_argument("--jit", "--jit", action="store_true", help="run all jit tests")

    parser.add_argument(

        "--distributed-tests",

        "--distributed-tests",

        action="store_true",

        help="Run all distributed tests",

    )

    parser.add_argument(

        "--functorch",

        "--functorch",

        action="store_true",

        help=(

            "If this flag is present, we will only run functorch tests. "

            "If this flag is not present, we will run all tests "

            "(including functorch tests)."

        ),

    )

    parser.add_argument(

        "--einops",

        "--einops",

        action="store_true",

        help=(

            "If this flag is present, we will only run einops tests. "

            "If this flag is not present, we will run all tests "

            "(including einops tests)."

        ),

    )

    parser.add_argument(

        "--mps",

        "--mps",

        action="store_true",

        help=("If this flag is present, we will only run test_mps and test_metal"),

    )

    parser.add_argument(

        "--xpu",

        "--xpu",

        action="store_true",

        help=("If this flag is present, we will run xpu tests except XPU_BLOCK_LIST"),

    )

    parser.add_argument(

        "--cpp",

        "--cpp",

        action="store_true",

        help=("If this flag is present, we will only run C++ tests"),

    )

    parser.add_argument(

        "-core",

        "--core",

        action="store_true",

        help="Only run core tests, or tests that validate PyTorch's ops, modules,"

        "and autograd. They are defined by CORE_TEST_LIST.",

    )

    parser.add_argument(

        "--onnx",

        "--onnx",

        action="store_true",

        help=(

            "Only run ONNX tests, or tests that validate PyTorch's ONNX export. "

            "If this flag is not present, we will exclude ONNX tests."

        ),

    )

    parser.add_argument(

        "-k",

        "--pytest-k-expr",

        default="",

        help="Pass to pytest as its -k expr argument",

    )

    parser.add_argument(

        "-c",

        "--coverage",

        action="store_true",

        help="enable coverage",

        default=PYTORCH_COLLECT_COVERAGE,

    )

    parser.add_argument(

        "-i",

        "--include",

        nargs="+",

        choices=TestChoices(TESTS),

        default=TESTS,

        metavar="TESTS",

        help="select a set of tests to include (defaults to ALL tests)."

        " tests must be a part of the TESTS list defined in run_test.py",

    )

    parser.add_argument(

        "-x",

        "--exclude",

        nargs="+",

        choices=TESTS,

        metavar="TESTS",

        default=[],

        help="select a set of tests to exclude",

    )

    parser.add_argument(

        "--ignore-win-blocklist",

        action="store_true",

        help="always run blocklisted windows tests",

    )

                                                                         

                          

                             

                                                                                    

       

    parser.add_argument(

        "--continue-through-error",

        "--keep-going",

        action="store_true",

        help="Runs the full test suite despite one of the tests failing",

        default=strtobool(os.environ.get("CONTINUE_THROUGH_ERROR", "False")),

    )

    parser.add_argument(

        "--pipe-logs",

        action="store_true",

        help="Print logs to output file while running tests.  True if in CI and env var is not set",

        default=IS_CI and not strtobool(os.environ.get("VERBOSE_TEST_LOGS", "False")),

    )

    parser.add_argument(

        "--enable-timeout",

        action="store_true",

        help="Set a timeout based on the test times json file.  Only works if there are test times available",

        default=IS_CI and not strtobool(os.environ.get("NO_TEST_TIMEOUT", "False")),

    )

    parser.add_argument(

        "--enable-td",

        action="store_true",

        help="Enables removing tests based on TD",

        default=IS_CI

        and get_pr_number() is not None

        and not strtobool(os.environ.get("NO_TD", "False"))

        and not IS_MACOS

        and "xpu" not in BUILD_ENVIRONMENT

        and "onnx" not in BUILD_ENVIRONMENT

        and os.environ.get("GITHUB_WORKFLOW", "slow")

        in ("trunk", "pull", "rocm", "rocm-mi300"),

    )

    parser.add_argument(

        "--shard",

        nargs=2,

        type=int,

        help="runs a shard of the tests (taking into account other selections), e.g., "

        "--shard 2 3 will break up the selected tests into 3 shards and run the tests "

        "in the 2nd shard (the first number should not exceed the second)",

    )

    parser.add_argument(

        "--exclude-jit-executor",

        action="store_true",

        help="exclude tests that are run for a specific jit config",

    )

    parser.add_argument(

        "--exclude-torch-export-tests",

        action="store_true",

        help="exclude torch export tests",

    )

    parser.add_argument(

        "--exclude-aot-dispatch-tests",

        action="store_true",

        help="exclude aot dispatch tests",

    )

    parser.add_argument(

        "--exclude-distributed-tests",

        action="store_true",

        help="exclude distributed tests",

    )

    parser.add_argument(

        "--exclude-inductor-tests",

        action="store_true",

        help="exclude inductor tests",

    )

    parser.add_argument(

        "--dry-run",

        action="store_true",

        help="Only list the test that will run.",

    )

    parser.add_argument(

        "--xdoctest-command",

        default="all",

        help=(

            "Control the specific doctest action. "

            "Use 'list' to simply parse doctests and check syntax. "

            "Use 'all' to execute all doctests or specify a specific "

            "doctest to run"

        ),

    )

    parser.add_argument(

        "--no-translation-validation",

        action="store_false",

        help="Run tests without translation validation.",

    )

    parser.add_argument(

        "--upload-artifacts-while-running",

        action="store_true",

        default=IS_CI,

    )



    group = parser.add_mutually_exclusive_group()

    group.add_argument(

        "--dynamo",

        action="store_true",

        help="Run tests with TorchDynamo+EagerBackend turned on",

    )

    group.add_argument(

        "--inductor",

        action="store_true",

        help="Run tests with TorchInductor turned on",

    )



    args, extra = parser.parse_known_args()

    if "--" in extra:

        extra.remove("--")

    args.additional_args = extra

    return args





def exclude_tests(

    exclude_list, selected_tests, exclude_message=None, exact_match=False

):

    for exclude_test in exclude_list:

        tests_copy = selected_tests[:]

        for test in tests_copy:

            if (

                not exact_match and test.startswith(exclude_test)

            ) or test == exclude_test:

                if exclude_message is not None:

                    print_to_stderr(f"Excluding {test} {exclude_message}")

                selected_tests.remove(test)

    return selected_tests





def must_serial(file: Union[str, ShardedTest]) -> bool:

    if isinstance(file, ShardedTest):

        file = file.name

    return (

        os.getenv("PYTORCH_TEST_RUN_EVERYTHING_IN_SERIAL", "0") == "1"

        or DISTRIBUTED_TEST_PREFIX in os.getenv("TEST_CONFIG", "")

        or DISTRIBUTED_TEST_PREFIX in file

        or file in CUSTOM_HANDLERS

        or file in RUN_PARALLEL_BLOCKLIST

        or file in CI_SERIAL_LIST

        or file in JIT_EXECUTOR_TESTS

        or file in ONNX_SERIAL_LIST

        or NUM_PROCS == 1

    )





def can_run_in_pytest(test):

    return os.getenv("PYTORCH_TEST_DO_NOT_USE_PYTEST", "0") == "0"





def get_selected_tests(options) -> list[str]:

    selected_tests = options.include



                                                                  

    if options.jit:

        selected_tests = list(

            filter(lambda test_name: "jit" in test_name, selected_tests)

        )



    if options.distributed_tests:

        selected_tests = list(

            filter(lambda test_name: test_name in DISTRIBUTED_TESTS, selected_tests)

        )



                                                                   

    if options.core:

        selected_tests = list(

            filter(lambda test_name: test_name in CORE_TEST_LIST, selected_tests)

        )



                                                                             

    if options.functorch:

        selected_tests = list(

            filter(lambda test_name: test_name in FUNCTORCH_TESTS, selected_tests)

        )



                                                                       

    if options.einops:

        selected_tests = list(

            filter(

                lambda test_name: test_name.startswith("dynamo/test_einops"),

                selected_tests,

            )

        )



    if options.cpp:

        selected_tests = list(

            filter(lambda test_name: test_name in CPP_TESTS, selected_tests)

        )

    else:

                                                                               

                                        

        options.exclude.extend(CPP_TESTS)



    if options.mps:

        selected_tests = [

            "test_mps",

            "test_metal",

            "test_modules",

            "nn/test_convolution",

            "nn/test_dropout",

            "nn/test_pooling",

            "test_view_ops",

            "test_nn",

            "inductor/test_mps_basic",

            "inductor/test_torchinductor",

            "inductor/test_aot_inductor",

            "inductor/test_torchinductor_dynamic_shapes",

        ]

    else:

                                         

        options.exclude.extend(["test_mps", "test_metal"])



    if options.xpu:

        selected_tests = exclude_tests(XPU_BLOCKLIST, selected_tests, "on XPU")

    else:

                                                 

        options.exclude.extend(XPU_TEST)



                                                                   

    onnx_tests = [tname for tname in selected_tests if tname in ONNX_TESTS]

    if options.onnx:

        selected_tests = onnx_tests

    else:

                                          

        options.exclude.extend(onnx_tests)



                       

    if options.exclude_jit_executor:

        options.exclude.extend(JIT_EXECUTOR_TESTS)



    if options.exclude_distributed_tests:

        options.exclude.extend(DISTRIBUTED_TESTS)



    if options.exclude_inductor_tests:

        options.exclude.extend(INDUCTOR_TESTS)



    if options.exclude_torch_export_tests:

        options.exclude.extend(TORCH_EXPORT_TESTS)



    if options.exclude_aot_dispatch_tests:

        options.exclude.extend(AOT_DISPATCH_TESTS)



                                                                                                                 

    if torch.version.cuda is not None:

        options.exclude.extend(["distributions/test_constraints"])



                                                              

    if sys.version_info >= (3, 12):

        options.exclude.extend(

            [

                "functorch/test_dims",

                "functorch/test_rearrange",

                "functorch/test_parsing",

                "functorch/test_memory_efficient_fusion",

                "torch_np/numpy_tests/core/test_multiarray",

            ]

        )



    if sys.version_info[:2] < (3, 13):

                                                                                 

                                         

        options.exclude.extend(

            [test for test in selected_tests if test.startswith("dynamo/cpython/3_13/")]

        )



    selected_tests = exclude_tests(options.exclude, selected_tests)



    if sys.platform == "win32" and not options.ignore_win_blocklist:

        target_arch = os.environ.get("VSCMD_ARG_TGT_ARCH")

        if target_arch != "x64":

            WINDOWS_BLOCKLIST.append("cpp_extensions_aot_no_ninja")

            WINDOWS_BLOCKLIST.append("cpp_extensions_aot_ninja")

            WINDOWS_BLOCKLIST.append("cpp_extensions_jit")

            WINDOWS_BLOCKLIST.append("jit")

            WINDOWS_BLOCKLIST.append("jit_fuser")



        selected_tests = exclude_tests(WINDOWS_BLOCKLIST, selected_tests, "on Windows")



    elif TEST_WITH_ROCM:

        selected_tests = exclude_tests(ROCM_BLOCKLIST, selected_tests, "on ROCm")



    elif IS_S390X:

        selected_tests = exclude_tests(S390X_BLOCKLIST, selected_tests, "on s390x")

        selected_tests = exclude_tests(

            DISTRIBUTED_TESTS,

            selected_tests,

            "Skip distributed tests on s390x",

        )



                                                                         

    if not dist.is_available():

        selected_tests = exclude_tests(

            DISTRIBUTED_TESTS,

            selected_tests,

            "PyTorch is built without distributed support.",

        )



                                                            

    if not torch._C.has_lapack:

        selected_tests = exclude_tests(

            TESTS_REQUIRING_LAPACK,

            selected_tests,

            "PyTorch is built without LAPACK support.",

        )



    if TEST_WITH_SLOW_GRADCHECK:

        selected_tests = exclude_tests(

            TESTS_NOT_USING_GRADCHECK,

            selected_tests,

            "Running in slow gradcheck mode, skipping tests that don't use gradcheck.",

            exact_match=True,

        )



    selected_tests = [parse_test_module(x) for x in selected_tests]

    return selected_tests





def load_test_times_from_file(file: str) -> dict[str, Any]:

                                                         

    path = os.path.join(str(REPO_ROOT), file)

    if not os.path.exists(path):

        print_to_stderr(

            f"::warning:: Failed to find test times file `{path}`. Using round robin sharding."

        )

        return {}



    with open(path) as f:

        test_times_file = cast(dict[str, Any], json.load(f))

    job_name = os.environ.get("JOB_NAME")

    if job_name is None or job_name == "":

                                                                        

        job_name = os.environ.get("BUILD_ENVIRONMENT")

    else:

        job_name = job_name.split(" / test (")[0]

    test_config = os.environ.get("TEST_CONFIG")

    if test_config in test_times_file.get(job_name, {}):

        print_to_stderr("Found test times from artifacts")

        return test_times_file[job_name][test_config]

    elif test_config in test_times_file["default"]:

        print_to_stderr(

            f"::warning:: Gathered no stats from artifacts for {job_name} build env"

            f" and {test_config} test config. Using default job name and {test_config} test config instead."

        )

        return test_times_file["default"][test_config]

    else:

        print_to_stderr(

            f"::warning:: Gathered no stats from artifacts for job name {job_name} build env"

            f" and {test_config} test config. Using default job name and default test config instead."

        )

        return test_times_file["default"]["default"]





def load_test_file_times(

    file: str = ADDITIONAL_CI_FILES_FOLDER / TEST_TIMES_FILE,

) -> dict[str, float]:

    return cast(dict[str, float], load_test_times_from_file(file))





def load_test_class_times(

    file: str = ADDITIONAL_CI_FILES_FOLDER / TEST_CLASS_TIMES_FILE,

) -> dict[str, dict[str, float]]:

    return cast(dict[str, dict[str, float]], load_test_times_from_file(file))





def get_sharding_opts(options) -> tuple[int, int]:

    which_shard, num_shards = 1, 1

    if options.shard:

        assert len(options.shard) == 2, "Unexpected shard format"

        assert min(options.shard) > 0, "Shards must be positive numbers"

        which_shard, num_shards = options.shard

        assert which_shard <= num_shards, (

            "Selected shard must be less than or equal to total number of shards"

        )



    return (which_shard, num_shards)





def do_sharding(

    options,

    selected_tests: Sequence[TestRun],

    test_file_times: dict[str, float],

    test_class_times: dict[str, dict[str, float]],

    sort_by_time: bool = True,

) -> tuple[float, list[ShardedTest]]:

    which_shard, num_shards = get_sharding_opts(options)



                 

    shards = calculate_shards(

        num_shards,

        selected_tests,

        test_file_times,

        test_class_times=test_class_times,

        must_serial=must_serial,

        sort_by_time=sort_by_time,

    )

    return shards[which_shard - 1]





class TestFailure(NamedTuple):

    test: TestRun

    message: str





def run_test_module(

    test: ShardedTest, test_directory: str, options

) -> Optional[TestFailure]:

    try:

        maybe_set_hip_visible_devies()



        test_name = test.name



                                                                       

        print_to_stderr(f"Running {str(test)} ... [{datetime.now()}]")

        handler = CUSTOM_HANDLERS.get(test_name, run_test)

        return_code = handler(test, test_directory, options)

        assert isinstance(return_code, int) and not isinstance(return_code, bool), (

            f"While running {str(test)} got non integer return code {return_code}"

        )

        if return_code == 0:

            return None



        message = f"{str(test)} failed!"

        if return_code < 0:

                                                                        

                                                           

            signal_name = SIGNALS_TO_NAMES_DICT[-return_code]

            message += f" Received signal: {signal_name}"

        return TestFailure(test.test, message)

    except Exception as e:

        return TestFailure(test.test, f"{str(test)} failed! {e}")





def run_tests(

    selected_tests: list[ShardedTest],

    test_directory: str,

    options,

    failures: list[TestFailure],

) -> None:

    if len(selected_tests) == 0:

        return



                                             

                                                                                                        

    selected_tests_parallel = [x for x in selected_tests if not must_serial(x)]

    selected_tests_serial = [

        x for x in selected_tests if x not in selected_tests_parallel

    ]



                                                                              

                                                                        

                                      

    conftest_files = [

        "conftest.py",

        "pytest_shard_custom.py",

    ]

    for conftest_file in conftest_files:

        cpp_file = os.path.join(CPP_TESTS_DIR, conftest_file)

        if (

            options.cpp

            and os.path.exists(CPP_TESTS_DIR)

            and os.path.isdir(CPP_TESTS_DIR)

            and not os.path.exists(cpp_file)

        ):

            shutil.copy(os.path.join(test_directory, conftest_file), cpp_file)



    def handle_complete(failure: Optional[TestFailure]):

        failed = failure is not None

        if IS_CI and options.upload_artifacts_while_running:

            zip_and_upload_artifacts(failed)

        if not failed:

            return False

        failures.append(failure)

        print_to_stderr(failure.message)

        return True



    keep_going_message = (

        "\n\nTip: You can keep running tests even on failure by passing --keep-going to run_test.py.\n"

        "If running on CI, add the 'keep-going' label to your PR and rerun your jobs."

    )



    pool = None

    try:

        for test in selected_tests_serial:

            options_clone = copy.deepcopy(options)

            if can_run_in_pytest(test):

                options_clone.pytest = True

            failure = run_test_module(test, test_directory, options_clone)

            test_failed = handle_complete(failure)

            if (

                test_failed

                and not options.continue_through_error

                and not RERUN_DISABLED_TESTS

            ):

                raise RuntimeError(failure.message + keep_going_message)



                                          

        for test in selected_tests_parallel:

            options_clone = copy.deepcopy(options)

            if can_run_in_pytest(test):

                options_clone.pytest = True

            options_clone.additional_args.extend(["-m", "serial"])

            failure = run_test_module(test, test_directory, options_clone)

            test_failed = handle_complete(failure)

            if (

                test_failed

                and not options.continue_through_error

                and not RERUN_DISABLED_TESTS

            ):

                raise RuntimeError(failure.message + keep_going_message)



                                                                             

                                                                                

        os.environ["NUM_PARALLEL_PROCS"] = str(1 if torch.version.hip else NUM_PROCS)



                                             

        pool = get_context("spawn").Pool(

            NUM_PROCS, maxtasksperchild=None if torch.version.hip else 1

        )



        def parallel_test_completion_callback(failure):

            test_failed = handle_complete(failure)

            if (

                test_failed

                and not options.continue_through_error

                and not RERUN_DISABLED_TESTS

            ):

                pool.terminate()



        for test in selected_tests_parallel:

            options_clone = copy.deepcopy(options)

            if can_run_in_pytest(test):

                options_clone.pytest = True

            options_clone.additional_args.extend(["-m", "not serial"])

            pool.apply_async(

                run_test_module,

                args=(test, test_directory, options_clone),

                callback=parallel_test_completion_callback,

            )

        pool.close()

        pool.join()

        del os.environ["NUM_PARALLEL_PROCS"]



    finally:

        if pool:

            pool.terminate()

            pool.join()



    return





def check_pip_packages() -> None:

    packages = [

        "pytest-rerunfailures",

        "pytest-flakefinder",

        "pytest-xdist",

    ]

    try:

        for pkg in packages:

            version(pkg)

    except PackageNotFoundError:

        print_to_stderr(

            f"Missing pip dependency: {pkg}, please run `pip install -r .ci/docker/requirements-ci.txt`"

        )

        sys.exit(1)





def main():

    check_pip_packages()



    options = parse_args()



                                          

    which_shard, num_shards = get_sharding_opts(options)

    add_global_metric("shard", which_shard)

    add_global_metric("num_shards", num_shards)



    test_directory = str(REPO_ROOT / "test")

    selected_tests = get_selected_tests(options)



    test_prioritizations = import_results()

    if len(test_prioritizations.get_all_tests()) == 0:

        options.enable_td = False

    test_prioritizations.amend_tests(selected_tests)



    os.makedirs(REPO_ROOT / "test" / "test-reports", exist_ok=True)



    if options.coverage and not PYTORCH_COLLECT_COVERAGE:

        shell(["coverage", "erase"])



    if IS_CI:

                                                                   

        get_test_case_configs(dirpath=test_directory)



    test_file_times_dict = load_test_file_times()

    test_class_times_dict = load_test_class_times()



    class TestBatch:

        



        name: str

        sharded_tests: list[ShardedTest]

        failures: list[TestFailure]



        def __init__(

            self, name: str, raw_tests: Sequence[TestRun], should_sort_shard: bool

        ):

            self.name = name

            self.failures = []

            self.time, self.sharded_tests = do_sharding(

                options,

                raw_tests,

                test_file_times_dict,

                test_class_times_dict,

                sort_by_time=should_sort_shard,

            )



        def __str__(self):

            s = f"Name: {self.name} (est. time: {round(self.time / 60, 2)}min)\n"

            serial = [test for test in self.sharded_tests if must_serial(test)]

            parallel = [test for test in self.sharded_tests if not must_serial(test)]

            s += f"  Serial tests ({len(serial)}):\n"

            s += "".join(f"    {test}\n" for test in serial)

            s += f"  Parallel tests ({len(parallel)}):\n"

            s += "".join(f"    {test}\n" for test in parallel)

            return s.strip()



    percent_to_run = 25 if options.enable_td else 100

    print_to_stderr(

        f"Running {percent_to_run}% of tests based on TD"

        if options.enable_td

        else "Running all tests"

    )

    include, exclude = test_prioritizations.get_top_per_tests(percent_to_run)



    test_batch = TestBatch("tests to run", include, False)

    test_batch_exclude = TestBatch("excluded", exclude, True)

    if IS_CI:

        gen_ci_artifact([x.to_json() for x in include], [x.to_json() for x in exclude])



    print_to_stderr(f"Running parallel tests on {NUM_PROCS} processes")

    print_to_stderr(test_batch)

    print_to_stderr(test_batch_exclude)



    if options.dry_run:

        return



    if options.dynamo:

        os.environ["PYTORCH_TEST_WITH_DYNAMO"] = "1"



    elif options.inductor:

        os.environ["PYTORCH_TEST_WITH_INDUCTOR"] = "1"



    if not options.no_translation_validation:

        os.environ["PYTORCH_TEST_WITH_TV"] = "1"



    try:

                                

        start_time = time.time()

        run_tests(

            test_batch.sharded_tests, test_directory, options, test_batch.failures

        )

        elapsed_time = time.time() - start_time

        print_to_stderr(

            f"Running test batch '{test_batch.name}' cost {round(elapsed_time, 2)} seconds"

        )



    finally:

        if options.coverage:

            from coverage import Coverage



            with set_cwd(test_directory):

                cov = Coverage()

                if PYTORCH_COLLECT_COVERAGE:

                    cov.load()

                cov.combine(strict=False)

                cov.save()

                if not PYTORCH_COLLECT_COVERAGE:

                    cov.html_report()



        all_failures = test_batch.failures



        if IS_CI:

            for test, _ in all_failures:

                test_stats = test_prioritizations.get_test_stats(test)

                print_to_stderr("Emiting td_test_failure_stats_v2")

                emit_metric(

                    "td_test_failure_stats_v2",

                    {

                        "selected_tests": selected_tests,

                        "failure": str(test),

                        **test_stats,

                    },

                )

            gen_additional_test_failures_file(

                [test.test_file for test, _ in all_failures]

            )



    if len(all_failures):

        for _, err in all_failures:

            print_to_stderr(err)



                                                                                           

        if not RERUN_DISABLED_TESTS:

            sys.exit(1)





if __name__ == "__main__":

    main()

