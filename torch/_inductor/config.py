import os

import sys

from typing import Any, Callable, Literal, Optional, TYPE_CHECKING, Union



import torch

import torch._inductor.custom_graph_pass

from torch._environment import is_fbcode

from torch.utils._config_module import Config, get_tristate_env, install_config_module





inplace_padding = os.environ.get("TORCHINDUCTOR_INPLACE_PADDING", "1") == "1"

can_inplace_pad_graph_input = False                





def fx_graph_remote_cache_default() -> Optional[bool]:

    return get_tristate_env("TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE")





def vec_isa_ok_default() -> Optional[bool]:

    if os.environ.get("TORCHINDUCTOR_VEC_ISA_OK") == "1":

        return True

    if os.environ.get("TORCHINDUCTOR_VEC_ISA_OK") == "0":

        return False

    return None





def autotune_remote_cache_default() -> Optional[bool]:

    return get_tristate_env("TORCHINDUCTOR_AUTOTUNE_REMOTE_CACHE")





def bundled_autotune_remote_cache_default() -> Optional[bool]:

    return get_tristate_env("TORCHINDUCTOR_BUNDLED_AUTOTUNE_REMOTE_CACHE")





def bundle_triton_into_fx_graph_cache_default() -> Optional[bool]:

    return get_tristate_env(

        "TORCHINDUCTOR_BUNDLE_TRITON_INTO_FX_GRAPH_CACHE",

        True if not is_fbcode() else None,

    )





def static_cuda_launcher_default() -> bool:

    STATIC_CUDA_LAUNCHER_VERSION = 2



    if "TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER" in os.environ:

        return os.environ.get("TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER") == "1"

    elif is_fbcode():

        version = torch._utils_internal.justknobs_getval_int(

            "pytorch/inductor:static_cuda_launcher_version"

        )

        return version <= STATIC_CUDA_LAUNCHER_VERSION

    else:

                             

        return True





def prologue_fusion_enabled() -> bool:

    ENABLE_PROLOGUE_FUSION_VERSION = 0



    if "TORCHINDUCTOR_PROLOGUE_FUSION" in os.environ:

        return os.environ.get("TORCHINDUCTOR_PROLOGUE_FUSION") == "1"

    elif is_fbcode():

        jk_name = "pytorch/inductor:prologue_fusion_version"

        version = torch._utils_internal.justknobs_getval_int(jk_name)

        return version <= ENABLE_PROLOGUE_FUSION_VERSION

    else:

        return True





                                                    

enable_auto_functionalized_v2 = (

    os.environ.get("TORCHDYNAMO_AUTO_FUNCTIONALIZED_V2", "1") == "1"

)



                          

debug = False



                                                  

disable_progress = True



                                                            

verbose_progress = False



                                                           

worker_log_path = (

    "/logs/dedicated_log_torch_compile_worker_rank" if is_fbcode() else None

)



                        

precompilation_timeout_seconds: int = 60 * 60



                                

fx_graph_cache: bool = Config(

    justknob="pytorch/remote_cache:enable_local_fx_graph_cache",

    env_name_force="TORCHINDUCTOR_FX_GRAPH_CACHE",

    default=True,

)



remote_gemm_autotune_cache: bool = False



                                       

                           

                         

                                                            

fx_graph_remote_cache: Optional[bool] = fx_graph_remote_cache_default()



                                                     

bundle_triton_into_fx_graph_cache: Optional[bool] = (

    bundle_triton_into_fx_graph_cache_default()

)



non_blocking_remote_cache_write: bool = Config(

    justknob="pytorch/remote_cache:enable_non_blocking_remote_cache_write_v2",

    env_name_force="TORCHINDUCTOR_NON_BLOCKING_REMOTE_CACHE_WRITE",

    default=True,

)



                              

 

                                                                               

               

autotune_local_cache: bool = True



                               

 

                                                                       

                                                                               

                                                                            

              

 

                           

                         

                                                            

autotune_remote_cache: Optional[bool] = autotune_remote_cache_default()



                                

 

                                                                        

                                                                            

                                                                              

                                     

 

                           

                                                         

                                                            

bundled_autotune_remote_cache: Optional[bool] = bundled_autotune_remote_cache_default()



                                                

force_disable_caches: bool = Config(alias="torch.compiler.config.force_disable_caches")



                                                                  

unsafe_skip_cache_dynamic_shape_guards: bool = False



                                                         

                                               

                                                                     

                                       

                                                        

                   

                

                                                              

                                             

   

                                                                               

                                                             

unsafe_marked_cacheable_functions: dict[str, str] = {}



                               

sleep_sec_TESTING_ONLY: Optional[int] = None



                                                                

                                                                       

triton_kernel_default_layout_constraint: Literal[

    "needs_fixed_stride_order", "flexible_layout"

] = "needs_fixed_stride_order"



                                           

                                       

cpp_wrapper: bool = os.environ.get("TORCHINDUCTOR_CPP_WRAPPER", "0") == "1"



                                                                               

                                                                                                         

                                                    

                                                                                                  

                                                      

cpp_wrapper_build_separate: bool = (

    os.environ.get("TORCHINDUCTOR_CPP_WRAPPER_BUILD_SEPARATE", "0") == "1"

)



fx_wrapper: bool = os.environ.get("TORCHINDUCTOR_FX_WRAPPER", "0") == "1"



                                                                                    

                                                                                      

                                

cpp_cache_precompile_headers: bool = not is_fbcode()



online_softmax = os.environ.get("TORCHINDUCTOR_ONLINE_SOFTMAX", "1") == "1"



                       

dce = False



                                      

static_weight_shapes = True



                                              

size_asserts = os.environ.get("TORCHINDUCTOR_SIZE_ASSERTS", "1") == "1"

nan_asserts = os.environ.get("TORCHINDUCTOR_NAN_ASSERTS") == "1"

scalar_asserts = os.environ.get("TORCHINDUCTOR_SCALAR_ASSERTS", "1") == "1"



                              

alignment_asserts = (

    os.environ.get("TORCHINDUCTOR_ALIGNMENT_ASSERTS", "0" if is_fbcode() else "1")

    == "1"

)



                                              

pick_loop_orders = True



                                    

inplace_buffers = True



                                         

allow_buffer_reuse = True



                                                  

memory_planning = os.environ.get("TORCHINDUCTOR_MEMORY_PLANNING", "0") == "1"



                                                                               

use_fast_math = os.environ.get("TORCHINDUCTOR_USE_FAST_MATH") == "1"



                                                                      

bfloat16_atomic_adds_enabled = True



                                                    

                                                  

                                                                                   

                                                                                     

                                                                

memory_pool: Literal["none", "intermediates", "outputs", "combined"] = os.environ.get(

    "TORCHINDUCTOR_MEMORY_POOL", "intermediates"

)                            



                           

benchmark_harness = True



                                         

epilogue_fusion = True



                                        

prologue_fusion = prologue_fusion_enabled()



                                          

epilogue_fusion_first = False



                                            

pattern_matcher = True



                                                  

b2b_gemm_pass = False



                                                                           

                                                                

 

                                                                         

                                                

post_grad_custom_pre_pass: torch._inductor.custom_graph_pass.CustomGraphPassType = None

post_grad_custom_post_pass: torch._inductor.custom_graph_pass.CustomGraphPassType = None



                                      

joint_custom_pre_pass: torch._inductor.custom_graph_pass.CustomGraphPassType = None

joint_custom_post_pass: torch._inductor.custom_graph_pass.CustomGraphPassType = None



                                                                  

                                                                              

                       

pre_grad_custom_pass: Optional[Callable[[torch.fx.graph.Graph], None]] = None



                                                                              

                                                                             

                                                                      

_pre_fusion_custom_pass: Optional[

    Callable[

        [list["torch._inductor.scheduler.BaseSchedulerNode"]],

        list["torch._inductor.scheduler.BaseSchedulerNode"],

    ]

] = None



                                                                             

                                                                             

                                                                      

_post_fusion_custom_pass: Optional[

    Callable[

        [list["torch._inductor.scheduler.BaseSchedulerNode"]],

        list["torch._inductor.scheduler.BaseSchedulerNode"],

    ]

] = None



            

split_cat_fx_passes = True



                                                                                             

efficient_conv_bn_eval_fx_passes = False



                                       

is_predispatch = False



            

group_fusion = False



            

batch_fusion = True



                                                                            

                                                                                                          

                       

              

                  

                 

            

            

               



                           

                    

                                 

                        

                         

                   

                 

                

pre_grad_fusion_options: dict[str, dict[str, Any]] = {}



                                                                    

                                                                                                               

post_grad_fusion_options: dict[str, dict[str, Any]] = {}



                                                      

reorder_for_locality = True



                                          

dynamic_scale_rblock = os.environ.get("TORCHINDUCTOR_DYNAMIC_SCALE_RBLOCK", "1") == "1"



                                                                                           

                                                          

force_fuse_int_mm_with_mul = False



                                      

use_mixed_mm = True



                                                          

                                                                                       

                                                                                             

                                     

                                                                                                          

fx_passes_numeric_check: dict[str, Any] = {

    "pre_grad": False,

    "precision": 1e-4,

    "num_iterations": 1,

    "requires_optimizer": True,

}



                                      

mixed_mm_choice: Literal["default", "triton", "aten", "heuristic"] = "heuristic"



                                                                                 

reorder_for_compute_comm_overlap = False



                                                                                      

                                                                                            

                                                                             

                                                                      

reorder_for_compute_comm_overlap_passes: list[

    Union[

        str,

        Callable[

            [list["torch._inductor.scheduler.BaseSchedulerNode"]],

            list["torch._inductor.scheduler.BaseSchedulerNode"],

        ],

    ]

] = [

    "reorder_compute_for_overlap",

    "sink_waits",

    "raise_comms",

]



                                                                                 

reorder_prefetch_limit: Optional[int] = None



                                                         

reorder_for_peak_memory = True



reorder_iterative_debug_memory_recompute: bool = False

reorder_iterative_debug_limit_to_reorder: Optional[int] = (

    None

    if (env_str := os.getenv("PYTORCH_REORDER_COLLECTIVES_LIMIT")) is None

    else int(env_str)

)

sink_waits_iterative_debug_limit_to_sink: Optional[int] = (

    None if (env_str := os.getenv("PYTORCH_SINK_WAITS_LIMIT")) is None else int(env_str)

)



bucket_all_gathers_fx: Literal["none", "all", "only_fsdp"] = "none"

                                                                                 

bucket_all_gathers_fx_bucket_size_determinator: Optional[Callable[[int], int]] = None



bucket_reduce_scatters_fx: Literal["none", "all"] = "none"

                                                                                 

bucket_reduce_scatters_fx_bucket_size_determinator: Optional[Callable[[int], int]] = (

    None

)



                                     

                                                                                                                        

estimate_op_runtime = "default"



                                                    

                         

intra_node_bw = 300



                                                    

                             

inter_node_bw = 25



                                                                   

                                                                

                                                               

                                                           

use_experimental_benchmarker: bool = Config(

    default=True,

    env_name_force="TORCHINDUCTOR_USE_EXPERIMENTAL_BENCHMARKER",

    justknob="pytorch/inductor:use_experimental_benchmarker",

)



                                                    

max_autotune = os.environ.get("TORCHINDUCTOR_MAX_AUTOTUNE") == "1"



                                                                         

max_autotune_pointwise = os.environ.get("TORCHINDUCTOR_MAX_AUTOTUNE_POINTWISE") == "1"



                                                         

max_autotune_gemm = os.environ.get("TORCHINDUCTOR_MAX_AUTOTUNE_GEMM") == "1"



                                                                          

autotune_num_choices_displayed: Optional[int] = 10



                                                                           

max_autotune_report_choices_stats = (

    os.environ.get("TORCHINDUCTOR_MAX_AUTOTUNE_REPORT_CHOICES_STATS", "1") == "1"

)



                                                                                             

graph_partition: bool = (

    os.environ.get("TORCHINDUCTOR_GRAPH_PARTITION", "1" if not is_fbcode() else "0")

    == "1"

)





                                                                                               

                                                                                             

                                                                                               

                                                                  

                                                                                               

force_same_precision: bool = Config(

    justknob="pytorch/compiler:force_same_precision",

    env_name_force="TORCHINDUCTOR_FORCE_SAME_PRECISION",

    default=False,

)



                                       

                                                                    

                                                                                  

                                                

multi_kernel_hints: list[int] = []



                                               

                                                                               

                                     

                                                                           

                                                            

                                                                       

                                                                                    

                                         

max_autotune_gemm_backends = os.environ.get(

    "TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS", "ATEN,TRITON,CPP"

).upper()





                                                         

                                                    

                                                             

max_autotune_conv_backends = os.environ.get(

    "TORCHINDUCTOR_MAX_AUTOTUNE_CONV_BACKENDS", "ATEN,TRITON"

).upper()





                                                           

                                                                     

                                    

max_autotune_gemm_search_space: Literal["DEFAULT", "EXHAUSTIVE"] = os.environ.get(

    "TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE", "DEFAULT"

).upper()                            



                                                                     

                                                                     

                                    

max_autotune_flex_search_space: Literal["DEFAULT", "EXHAUSTIVE"] = os.environ.get(

    "TORCHINDUCTOR_MAX_AUTOTUNE_FLEX_SEARCH_SPACE", "DEFAULT"

).upper()                            



                                      

autotune_fallback_to_aten = False



                                                       

                                                           

unbacked_symint_fallback = 8192



                                      

search_autotune_cache = False



save_args = os.environ.get("TORCHINDUCTOR_SAVE_ARGS") == "1"



                                                                     

autotune_in_subproc = os.environ.get("TORCHINDUCTOR_AUTOTUNE_IN_SUBPROC") == "1"



                                                                             



                                                                   

max_autotune_subproc_result_timeout_seconds = 60.0

                                      

max_autotune_subproc_graceful_timeout_seconds = 0.0

                                      

max_autotune_subproc_terminate_timeout_seconds = 0.0



                                                              

autotune_multi_device = os.environ.get("TORCHINDUCTOR_AUTOTUNE_MULTI_DEVICE") == "1"



coordinate_descent_tuning = (

    os.environ.get("TORCHINDUCTOR_COORDINATE_DESCENT_TUNING") == "1"

)

coordinate_descent_check_all_directions = (

    os.environ.get("TORCHINDUCTOR_COORDINATE_DESCENT_CHECK_ALL_DIRECTIONS") == "1"

)

coordinate_descent_search_radius = int(

    os.environ.get("TORCHINDUCTOR_COORDINATE_DESCENT_RADIUS", "1")

)



                                                                                                                      

                                                                           

                                                                     

autoheuristic_collect = os.environ.get("TORCHINDUCTOR_AUTOHEURISTIC_COLLECT", "")

                                                                               

autoheuristic_use = os.environ.get("TORCHINDUCTOR_AUTOHEURISTIC_USE", "mixed_mm")



                                                              

run_jit_post_compile_hook = (

    os.environ.get("TORCHINDUCTOR_RUN_JIT_POST_COMPILE_HOOK", "0") == "1"

)





def run_autoheuristic(name: str) -> bool:

    return collect_autoheuristic(name) or use_autoheuristic(name)





def collect_autoheuristic(name: str) -> bool:

    return name in torch._inductor.config.autoheuristic_collect.split(",")





def use_autoheuristic(name: str) -> bool:

    return name in torch._inductor.config.autoheuristic_use.split(",")





                                                                                        

                                                                                   

autoheuristic_log_path = os.environ.get(

    "TORCHINDUCTOR_AUTOHEURISTIC_LOG_PATH", "DEFAULT"

)



                                                                         

layout_opt_default = "1" if not torch.version.hip else "0"

layout_optimization = (

    os.environ.get("TORCHINDUCTOR_LAYOUT_OPTIMIZATION", layout_opt_default) == "1"

)



force_layout_optimization = os.environ.get("TORCHINDUCTOR_FORCE_LAYOUT_OPT", "0") == "1"





                                                                                 

keep_output_stride = os.environ.get("TORCHINDUCTOR_KEEP_OUTPUT_STRIDE", "1") == "1"



                                                                              

                                                                           

                                                                                 

                       

warn_mix_layout = os.environ.get("TORCHINDUCTOR_WARN_MIX_LAYOUT") == "1"



                                      

                                                                         

                   

realize_reads_threshold = 4

realize_opcount_threshold = 30



                                                                                  

realize_acc_reads_threshold = 8

realize_acc_reads_size_threshold: Optional[int] = (

    None                                                     

)



                                                                             

fallback_random = False



                                                                  

implicit_fallbacks = True

assume_unaligned_fallback_output = (

    os.environ.get("TORCHINDUCTOR_ASSUME_UNALIGNED_FALLBACK_OUTPUT") == "1"

)



                                         

aggressive_fusion = False



                                                                              

                              

debug_fusion: bool = os.environ.get("TORCHINDUCTOR_DEBUG_FUSION") == "1"

benchmark_fusion: bool = os.environ.get("TORCHINDUCTOR_BENCHMARK_FUSION") == "1"

enabled_metric_tables = os.environ.get("TORCHINDUCTOR_ENABLED_METRIC_TABLES", "")

loop_ordering_after_fusion: bool = (

    os.environ.get("TORCHINDUCTOR_LOOP_ORDERING_AFTER_FUSION", "0") == "1"

)



                                                                               

                                        

 

                                                                                        

                                                                         

                                                                          

                      

 

                                                                             

score_fusion_memory_threshold = 10



                                                                                                              

benchmark_epilogue_fusion = (

    os.environ.get("TORCHINDUCTOR_BENCHMARK_EPILOGUE_FUSION", "1") == "1"

)



                                                               

max_epilogue_benchmarked_choices = 1



                                              

max_fusion_size = 64



                                                                  

max_fusion_buffer_group_pairwise_attempts = 64



                                                                          

max_pointwise_cat_inputs = 8



                                                                  

force_pointwise_cat = False



                                                             

unroll_reductions_threshold = 8



                                                                 

comment_origin = False



                                

conv_1x1_as_mm = False



                                                                                       

                                                                                                

                                                                  

                                                                    

                                                                                                   

                                                                 

split_reductions = True



                                                                       

                                                                         

                                                                        

                            

min_num_split = int(os.environ.get("TORCHINDUCTOR_MIN_NUM_SPLIT", 0))



benchmark_kernel = os.environ.get("TORCHINDUCTOR_BENCHMARK_KERNEL", "0") == "1"



                                        

constant_and_index_propagation = True



                                                      

                                               

always_keep_tensor_constants = False



                                                                   

assert_indirect_indexing = True



                                                                    

compute_all_bounds = False



                                                                            

                                                      

combo_kernels = False

                                                             

benchmark_combo_kernel = False

                                                                              

                    

combo_kernels_autotune = 1

                                                                              

                                                

combo_kernel_allow_mixed_sizes = 1

                                           

combo_kernel_foreach_dynamic_shapes = True



                                     

joint_graph_constant_folding = True



                                                                   

debug_index_asserts = False



                                                                           

                                                                             

                                                                              

                                                                        

                                                                       

                                                                           

                                                                            

                             

emulate_precision_casts = (

    os.environ.get("TORCHINDUCTOR_EMULATE_PRECISION_CASTS", "0") == "1"

)



                                                                      

is_nightly_or_source = "dev" in torch.__version__ or "git" in torch.__version__

developer_warnings = is_fbcode() or is_nightly_or_source



                                                 

                                      

                                                         

                                                                           

                                                                               

                              

optimize_scatter_upon_const_tensor = (

    os.environ.get("TORCHINDUCTOR_OPTIMIZE_SCATTER_UPON_CONST_TENSOR", "1") == "1"

)



                                                         

add_pre_grad_passes: Optional[str] = None

remove_pre_grad_passes: Optional[str] = None





                                                                                

def decide_worker_start_method() -> str:

    if "TORCHINDUCTOR_WORKER_START" in os.environ:

        start_method = os.environ["TORCHINDUCTOR_WORKER_START"]

    else:

        start_method = "subprocess"

    assert start_method in (

        "subprocess",

        "fork",

        "spawn",

    ), f"Invalid start method: {start_method}"

    return start_method





worker_start_method: str = decide_worker_start_method()



                                                           

worker_suppress_logging: bool = Config(

    justknob="pytorch/compiler:worker_suppress_logging",

    env_name_force="TORCHINDUCTOR_WORKER_SUPPRESS_LOGGING",

    default=True,

)



                                                           

log_tlparse: bool = Config(

    env_name_force="LOG_TLPARSE",

    default=False,

)



                                                                                  

                                               

_fuse_ddp_communication = False

_fuse_ddp_bucket_size = 25



                                                                          

                                                                      

                                                                           

                                                                              

                  

 

                                                                         

                                                          

 

                                                                          

                                                             

                                                                      

                                                             

_fuse_ddp_communication_passes: list[Union[Callable[..., None], str]] = [

    "fuse_ddp_with_concat_op",

    "schedule_comm_wait",

]



_micro_pipeline_tp: bool = False





class _collective:

    auto_select: bool = False

    one_shot_all_reduce_threshold_bytes: int = 128 * 1024





def parallel_compile_enabled_internally() -> bool:

    

    ENABLE_PARALLEL_COMPILE_VERSION = 1



    jk_name = "pytorch/inductor:enable_parallel_compile_version"

    version = torch._utils_internal.justknobs_getval_int(jk_name)

    return ENABLE_PARALLEL_COMPILE_VERSION >= version





def decide_compile_threads() -> int:

    

    import logging



                                                                   

                         

    log = logging.getLogger(__name__)



    if "TORCHINDUCTOR_COMPILE_THREADS" in os.environ:

        compile_threads = int(os.environ["TORCHINDUCTOR_COMPILE_THREADS"])

        log.info("compile_threads set to %d via env", compile_threads)

    elif sys.platform == "win32":

        compile_threads = 1

        log.info("compile_threads set to 1 for win32")

    elif is_fbcode() and not parallel_compile_enabled_internally():

        compile_threads = 1

        log.info("compile_threads set to 1 in fbcode")

    else:

        cpu_count = (

            len(os.sched_getaffinity(0))

            if hasattr(os, "sched_getaffinity")

            else os.cpu_count()

        )

        assert cpu_count

        compile_threads = min(32, cpu_count)

        log.info("compile_threads set to %d", compile_threads)



    return compile_threads





                                            

compile_threads: Optional[int] = None if is_fbcode() else decide_compile_threads()



                                                                                       

quiesce_async_compile_pool: bool = Config(

    justknob="pytorch/inductor:quiesce_async_compile_pool",

    env_name_force="TORCHINDUCTOR_QUIESCE_ASYNC_COMPILE_POOL",

    default=False,

)



                                                            

                                                             

use_static_cuda_launcher: bool = static_cuda_launcher_default()



                                                          

                                   

static_launch_user_defined_triton_kernels: bool = Config(

    justknob="pytorch/inductor:static_launch_user_defined_triton_kernels",

    env_name_force="TORCHINDUCTOR_STATIC_LAUNCH_USER_DEFINED_TRITON_KERNELS",

    default=False,

)



                                       

strict_static_cuda_launcher: bool = (

    os.environ.get("TORCHINDUCTOR_STRICT_STATIC_CUDA_LAUNCHER", "0") == "1"

)



                                  

global_cache_dir: Optional[str]

if is_fbcode():

    try:

        from libfb.py import parutil



        if __package__:

            global_cache_dir = parutil.get_dir_path(

                os.path.join(__package__.replace(".", os.sep), "fb/cache")

            )

        else:

            global_cache_dir = parutil.get_dir_path("fb/cache")

    except (ValueError, ImportError):

        global_cache_dir = None



else:

    global_cache_dir = None



                                                                         

                               

kernel_name_max_ops = 10



                                                                               

shape_padding = os.environ.get("TORCHINDUCTOR_SHAPE_PADDING", "1") == "1"



                                                        

comprehensive_padding = (

    os.environ.get("TORCHINDUCTOR_COMPREHENSIVE_PADDING", "1") == "1"

)

pad_channels_last = False



                                          

disable_padding_cpu = True



                                               

                                                           

padding_alignment_bytes = 128



                                                      

 

                                                                            

                                                                                       

                                                                     

 

                                                                

                                         

 

                                                                                           

                                                                         

                            

                                                                     

                                                                         

                                                            

 

                                                                                                 

                                                                                          

padding_stride_threshold = 1024



                                                                         

                                                    

pad_outputs = False



                                                                

                                                                                  

bw_outputs_user_visible = True



                                                                   

force_shape_pad: bool = False



                                                                

permute_fusion = os.environ.get("TORCHINDUCTOR_PERMUTE_FUSION", "0") == "1"



                                           

profiler_mark_wrapper_call = False



                                                                         

                                                                       

                            

generate_intermediate_hooks = False



                                                                           

                                                               

debug_ir_traceback = False



                                                        

_raise_error_for_testing = False



_profile_var = os.environ.get("TORCHINDUCTOR_PROFILE", "")

profile_bandwidth = _profile_var != ""

profile_bandwidth_regex = "" if _profile_var == "1" else _profile_var

                                                          

                                              

profile_bandwidth_output: Optional[str] = os.environ.get(

    "TORCHINDUCTOR_PROFILE_OUTPUT", None

)

                                                                 

profile_bandwidth_with_do_bench_using_profiling = (

    os.environ.get("TORCHINDUCTOR_PROFILE_WITH_DO_BENCH_USING_PROFILING") == "1"

)





                    

                               

disable_cpp_codegen = False





                                                                      

                                                                                   

                           

freezing: bool = os.environ.get("TORCHINDUCTOR_FREEZING", "0") == "1"



                                                                                       

                                                    

freezing_discard_parameters: bool = False



                                               

decompose_mem_bound_mm: bool = False



                                                                                     

                                                                                  

                                                  

assume_aligned_inputs: bool = False



                                                                                     

                                                                                 

                                                                                 

                                        

unsafe_ignore_unsupported_triton_autotune_args: bool = False



                                                                             

                                                                         

                                                                             

                                            

check_stack_no_cycles_TESTING_ONLY: bool = False



                                                       

always_complex_memory_overlap_TESTING_ONLY: bool = False



                              

enable_linear_binary_folding = (

    os.environ.get("TORCHINDUCTOR_ENABLE_LINEAR_BINARY_FOLDING", "0") == "1"

)





                                              

annotate_training: bool = os.environ.get("TORCHINDUCTOR_ANNOTATE_TRAINING", "0") == "1"



                                             

enable_caching_generated_triton_templates: bool = True



                                                                                  

autotune_lookup_table: dict[str, dict[str, Any]] = {}





def get_worker_log_path() -> Optional[str]:

    log_loc = None

    if is_fbcode():

        mast_job_name = os.environ.get("MAST_HPC_JOB_NAME", None)

        global_rank = os.environ.get("ROLE_RANK", "0")



        if mast_job_name is not None:

            log_loc = f"/logs/dedicated_log_torch_compile_worker_rank{global_rank}"



    return log_loc





torchinductor_worker_logpath: str = Config(

    env_name_force="TORCHINDUCTOR_WORKER_LOGPATH",

    default="",

)





                                   

class cpp:

    



                                    

    threads = -1



                                                                  

                                       

    no_redundant_loops = (

        os.environ.get("TORCHINDUCTOR_CPP_NO_REDUNDANT_LOOPS", "1") == "1"

    )



                                                                          

                                                                         

                                                                      

                              

    dynamic_threads = os.environ.get("TORCHINDUCTOR_CPP_DYNAMIC_THREADS", "0") == "1"



    simdlen: Optional[int] = None

    min_chunk_size = int(os.environ.get("TORCHINDUCTOR_CPP_MIN_CHUNK_SIZE", "512"))



    cxx: tuple[Literal[None], str] = (

        None,                                                         

        os.environ.get("CXX", "clang++" if sys.platform == "darwin" else "g++"),

    )                            



                                                             

    enable_kernel_profile = (

        os.environ.get("TORCHINDUCTOR_CPP_ENABLE_KERNEL_PROFILE", "0") == "1"

    )



                                                                                              

    weight_prepack = os.environ.get("TORCHINDUCTOR_CPP_WEIGHT_PREPACK", "1") == "1"



                                                                             

                                                

                                                                

    inject_relu_bug_TESTING_ONLY: Optional[str] = None

    inject_log1p_bug_TESTING_ONLY: Optional[str] = None



                                                                             

                                                              

    vec_isa_ok: Optional[bool] = get_tristate_env("TORCHINDUCTOR_VEC_ISA_OK")



                                                

    descriptive_names: Literal["torch", "original_aten", "inductor_node"] = (

        "original_aten"

    )



                                                             

    max_horizontal_fusion_size = int(

        os.environ.get("TORCHINDUCTOR_CPP_MAX_HORIZONTAL_FUSION_SIZE", "16")

    )



                                                                                     

                       

    fallback_scatter_reduce_sum = (

        os.environ.get("TORCHINDUCTOR_CPP_FALLBACK_SCATTER_REDUCE_SUM", "1") == "1"

    )



                                                   

    enable_unsafe_math_opt_flag = (

        os.environ.get("TORCHINDUCTOR_CPP_ENABLE_UNSAFE_MATH_OPT_FLAG", "0") == "1"

    )



                                     

                                            

                                                                                       

    enable_floating_point_contract_flag = os.environ.get(

        "TORCHINDUCTOR_CPP_ENABLE_FLOATING_POINT_CONTRACT_FLAG", "off"

    )



                                         

    enable_tiling_heuristics = (

        os.environ.get("TORCHINDUCTOR_CPP_ENABLE_TILING_HEURISTIC", "1") == "1"

    )



                                    

    enable_grouped_gemm_template = False



                                                                                

                                                                                 

                                                                              

                                                  

                                                       

    gemm_max_k_slices = int(os.environ.get("TORCHINDUCTOR_CPP_GEMM_MAX_K_SLICES", "1"))



                                                                                         

                                                                                   

                                    

                                                                                          

    gemm_cache_blocking = os.environ.get("TORCHINDUCTOR_CPP_GEMM_CACHE_BLOCKING", None)



                                                                                                  

                                                                                   

                                                        

                                                                                  

                                                                

    gemm_thread_factors = os.environ.get("TORCHINDUCTOR_CPP_GEMM_THREAD_FACTORS", None)



                                                               

    enable_loop_tail_vec = True



                                                    

                                                                                        

                                                                                     

                                        

    enable_concat_linear = False



                                                   

                                                                                

    use_decompose_tanh = (

        os.environ.get("TORCHINDUCTOR_CPP_USE_DECOMPOSE_TANH", "0") == "1"

    )



                                                                                

    use_small_dequant_buffer = False



    force_inline_kernel = (

        os.environ.get("TORCHINDUCTOR_CPP_FORCE_INLINE_KERNEL", "0") == "1"

    )



                                                        

    use_constexpr_for_int_array = (

        os.environ.get("TORCHINDUCTOR_CPP_USE_CONSTEXPR_FOR_INT_ARRAY", "1") == "1"

    )





class triton:

    



                                   

    cudagraphs = os.environ.get("TORCHINDUCTOR_CUDAGRAPHS") == "1"



                                                                    

    cudagraph_trees = True



                                                                  

                                                                             

    cudagraph_skip_dynamic_graphs = False



                                                                                       

                                                                        

    cudagraph_capture_sizes: Optional[tuple[Union[int, tuple[int, ...]]]] = None



                                                   

    slow_path_cudagraph_asserts = True



                                                    

    cudagraph_trees_history_recording = False



                                                                           

    cudagraph_support_input_mutation = False if is_fbcode() else True



                                                                      

                                                                    

                                                    

                                                                      

                                                              

    cudagraph_unexpected_rerecord_limit = 128



                                                                    

                        

    cudagraph_dynamic_shape_warn_limit: Optional[int] = 50



                                            

    force_cudagraph_sync = False



                                                     

                                                   

    force_cudagraphs_warmup = False



                                 

    fast_path_cudagraph_asserts = False



                                     

    skip_cudagraph_warmup = False



                                                        

    debug_sync_graph = False



                                                                  

    debug_sync_kernel = False



                                                                         

    dense_indexing = False



                              

    coalesce_tiling_analysis: bool = (

        os.environ.get(

            "TORCHINDUCTOR_COALESCE_TILING_ANALYSIS", "1" if not is_fbcode() else "0"

        )

        == "1"

    )



                             

                                     

                     

                                                       

                                   



                                                                              

                                                                            

    max_tiles: Optional[int] = None



                                                                                     

                                           

    prefer_nd_tiling: bool = False



                                                                

                                                        

    autotune_pointwise = True



                                     

    autotune_cublasLt = True



                                                                                      

                                         

    autotune_at_compile_time: Optional[bool] = None



                                                                                     

                                                                            

                                                                                              

    autotune_with_sample_inputs: bool = False



                                                        

                                                                  

    tile_reductions: bool = False



                                                     

    tiling_prevents_pointwise_fusion = True

    tiling_prevents_reduction_fusion = True



                                               

                                                                              

                                                                              

                                    

    unique_kernel_names = (

        os.environ.get("TORCHINDUCTOR_UNIQUE_KERNEL_NAMES", "1") == "1"

    )



                                                                                

                                                                    

                                                                                      

                                                  

                                                                                

    unique_user_kernel_names = (

        os.environ.get("TORCHINDUCTOR_UNIQUE_USER_KERNEL_NAMES", "0") == "1"

    )



                                            

                                                                                     

                                                                                  

                                                                               

    descriptive_names: Literal["torch", "original_aten", "inductor_node"] = (

        "original_aten"

    )



                                                  

    persistent_reductions = (

        os.environ.get("TORCHINDUCTOR_PERSISTENT_REDUCTIONS", "1") == "1"

    )



                                                                                                       

    cooperative_reductions = (

        os.environ.get("TORCHINDUCTOR_COOPERATIVE_REDUCTIONS", "0") == "1"

    )



                                                                                              

    force_cooperative_reductions = False



                

                                                                     

                                                                 

                                                                     

    multi_kernel: Literal[0, 1, 2, 3] = int(

        os.environ.get("TORCHINDUCTOR_MULTI_KERNEL", "0")

    )                            



                                                       

    divisible_by_16 = os.environ.get("TORCHINDUCTOR_DIVISIBLE_BY_16", "1") == "1"



                                                             

                                                                               

    min_split_scan_rblock = 256



                                                                  

    store_cubin = False



                                                                     

                                                                         

               

                                                                          

                                     

     

                                                                                   

                                                                           

                                                                          

                                           

                                                                                      

    spill_threshold: int = 16



                                                                                

    use_block_ptr = False



                    

                                                                             

                                                                                

                                                                

                                                        

                                                                                  

                          

                                                                            

                                                

                                                                            

                                                                                  

    use_tensor_descriptor = False



                                                                             

                                                

                                                                

    inject_relu_bug_TESTING_ONLY: Optional[str] = None



                                                                                      

    codegen_upcast_to_fp32 = True



                                                                                                

                                                        

    enable_persistent_tma_matmul = (

        os.environ.get("ENABLE_PERSISTENT_TMA_MATMUL", "0") == "1"

    )

                                                                             

    skip_l1_cache = os.environ.get("TORCHINDUCTOR_SKIP_L1", "0") == "1"



                                                                             

                                                                    

                                                                                  

                                                                       

    disallow_failing_autotune_kernels_TESTING_ONLY = False



                                                                                     

    num_decompose_k_splits = int(

        os.environ.get("TORCHINDUCTOR_NUM_DECOMPOSE_K_SPLITS", "10")

    )



                                                                                          

                                                

    decompose_k_threshold = int(

        os.environ.get("TORCHINDUCTOR_DECOMPOSE_K_THRESHOLD", "32")

    )





class aot_inductor:

    



                             

                                                                                                   

                                                                                                        

                                                                                        

                                                                                           

                                    

    output_path = ""



    debug_compile = os.environ.get("AOT_INDUCTOR_DEBUG_COMPILE", "0") == "1"



                                                                                

                                                                 

    compile_wrapper_opt_level = os.environ.get(

        "AOT_INDUCTOR_COMPILE_WRAPPER_OPT_LEVEL", "O1"

    )



                                                                                      

                              

                                                 

                                                   

                                                                                       

    debug_intermediate_value_printer: Literal["0", "1", "2", "3"] = os.environ.get(

        "AOT_INDUCTOR_DEBUG_INTERMEDIATE_VALUE_PRINTER", "0"

    )                            



                                                                                                                          

    filtered_kernel_names = os.environ.get(

        "AOT_INDUCTOR_FILTERED_KERNELS_TO_PRINT", None

    )



                                                

                                   

    serialized_in_spec = ""



                                                 

                                   

    serialized_out_spec = ""



                                                                      

    use_runtime_constant_folding: bool = False



                                                                                         

                                                                                        

    force_mmap_weights: bool = False



                                                                                        

                                                             

    use_consts_asm_build = True



    package: bool = False

    package_cpp_only: Optional[bool] = None



                                                                             

                                                                          

    metadata: dict[str, str] = {}



                                                                               

    raise_error_on_ignored_optimization: bool = (

        os.environ.get("AOTINDUCTOR_RAISE_ERROR_ON_IGNORED_OPTIMIZATION", "1") == "1"

    )



                                             

    dump_aoti_minifier: bool = os.environ.get("DUMP_AOTI_MINIFIER", "0") == "1"



                                     

                                                                      

                                                    

                                                                 

                                                            

    repro_level: int = int(os.environ.get("AOTINDUCTOR_REPRO_LEVEL", 2))



                                                 

    presets: dict[str, Any] = {}



                                                                                       

                                                                                 

    allow_stack_allocation: bool = False



                                                                                    

                                                                                     

                           

                                                                                         

                                  

                                                                                             

     

                                                                                         

                                                         

    use_minimal_arrayref_interface: bool = False



                                                                                        

    weight_use_caching_allocator: bool = (

        os.environ.get("AOT_INDUCTOR_WEIGHT_USE_CACHING_ALLOCATOR", "0") == "1"

    )



                                                                    

    package_constants_in_so: bool = True



                                                                                

    package_constants_on_disk: bool = False



                                                                                  

    precompile_headers: bool = not is_fbcode()



                                                       

    embed_kernel_binary: Optional[bool] = None



                                                       

                                                                                    

                                                         

    emit_multi_arch_kernel: Optional[bool] = None



                                                                       

                                                

     

                                                                                       

                                             

     

                                                                                   

     

                                                                   

    model_name_for_generated_files: Optional[str] = None



                                                                                                   

    custom_ops_to_c_shims: dict[torch._ops.OpOverload, list[str]] = {}

                                                          

    custom_op_libs: Optional[list[str]] = None



    compile_standalone: bool = False



                                              

    enable_lto = os.environ.get("AOT_INDUCTOR_ENABLE_LTO", "0") == "1"





class cuda:

    



                                                            

                                       

                                                                           

    arch: Optional[str] = None



                                                               

                               

                                                             

    version: Optional[str] = None



                                               

    compile_opt_level: Literal["-O0", "-O1", "-O2", "-O3", "-OS"] = "-O1"



                                                            

    enable_cuda_lto = False



                                                           

    enable_ptxas_info = False



                                                                         

    enable_debug_info = False



                               

    use_fast_math = False



                                              

                                                                              

    cutlass_dir = os.path.realpath(

        os.environ.get(

            "TORCHINDUCTOR_CUTLASS_DIR",

            os.path.join(os.path.dirname(torch.__file__), "../third_party/cutlass/"),

        )

    )



                                                                                  

                                                                  

                                                    

    cutlass_max_profiling_configs: Optional[int] = None



                                                                                       

    cutlass_max_profiling_swizzle_options: list[int] = [1, 2, 4, 8]



                                                    

    cutlass_epilogue_fusion_enabled = (

        os.environ.get("CUTLASS_EPILOGUE_FUSION", "0") == "1"

    )



                                                           

    cutlass_tma_only = False



                        

                        

                                    

                                     

                                       

                                    

    cuda_cxx: Optional[str] = None



                                                                          

    cutlass_backend_min_gemm_size: int = 1



                                                                              

                                                                              

    generate_test_runner: bool = (

        os.environ.get("INDUCTOR_CUDA_BACKEND_GENERATE_TEST_RUNNER_CODE", "0") == "1"

    )



                                                                                

                                                                                                               

    cutlass_op_allowlist_regex: Optional[str] = os.environ.get(

        "TORCHINDUCTOR_CUTLASS_ALLOWLIST"

    )



                                                                 

                                                                         

                                                                        

                                     



                                                                          

                                                      

                                                               

                                           

    cutlass_op_denylist_regex: Optional[str] = os.environ.get(

        "TORCHINDUCTOR_CUTLASS_DENYLIST"

    )



                                                                              

                                                                                      

                                                                   

                                                           

                                                            

                                                                

    cutlass_instantiation_level: str = os.environ.get(

        "TORCHINDUCTOR_CUTLASS_INSTANTIATION_LEVEL", "0"

    )



                                                                                  

                                                                              

                                                                                    

    cutlass_presets: Optional[str] = os.environ.get("TORCHINDUCTOR_CUTLASS_PRESETS")



                                                           

    cutlass_hash_with_compile_cmd: bool = (

        os.environ.get("TORCHINDUCTOR_CUTLASS_HASH_WITH_COMPILE_CMD", "0") == "1"

    )



                                                                     

    cutlass_prescreening: bool = (

        os.environ.get("TORCHINDUCTOR_CUTLASS_PRESCREENING", "1") == "1"

    )



                                                         

                                                                                          

                                                                                         

    cutlass_enabled_ops: str = os.environ.get(

        "TORCHINDUCTOR_CUTLASS_ENABLED_OPS", "all"

    )



                                                

    use_binary_remote_cache: bool = True



                                                        

    upload_to_binary_remote_cache: bool = False



                                                       

                                                      

    binary_remote_cache_force_write: bool = False



                                               

    enable_caching_codegen: bool = True





class rocm:

                                                                               

                                         

    arch: list[str] = []



                                                              

                                                                                 

    ck_supported_arch: list[Literal["gfx90a", "gfx942", "gfx950"]] = [

        "gfx90a",

        "gfx942",

        "gfx950",

    ]



                                                                                   

                                                                                      

    compile_opt_level: Literal[

        "-O0", "-O1", "-O2", "-O3", "-Os", "-Oz", "-Omin", "-Ofast", "-Omax"

    ] = "-O2"



                                                        

    is_debug = False



                                                                                     

    save_temps = False



                                                 

    use_fast_math = True



                                                                  

    flush_denormals = True



                                                             

    print_kernel_resource_usage = False



                                                                     

                                                                 

    rocm_home: Optional[str] = None



                                        

                                                                                       

    ck_dir = os.environ.get("TORCHINDUCTOR_CK_DIR")



                                                                                 

    generate_test_runner: bool = (

        os.environ.get("INDUCTOR_CK_BACKEND_GENERATE_TEST_RUNNER_CODE", "0") == "1"

    )



                                                         

    n_max_profiling_configs: Optional[int] = None



                                                                                          

                    

    ck_max_profiling_configs: Optional[int] = None



                                                                                          

                         

    ck_tile_max_profiling_configs: Optional[int] = None



                                                                                             

                                

    use_preselected_instances: bool = False



                                                                                               

                                                            

    kBatch_sweep: Optional[list[int]] = None



                                                                                                   

    split_k_threshold: int = 16





                                                                                                   

cpu_backend: Literal["cpp", "triton", "halide"] = "cpp"



                                                                            

cuda_backend: Literal["triton", "halide"] = "triton"





class halide:

                                               

    cpu_target = "host"



                                                

    gpu_target = "host-cuda"



                                               

                                                                                                

    scheduler_cuda: Literal["Anderson2021", "Li2018", "Adams2019", "Mullapudi2016"] = (

        "Anderson2021"

    )

    scheduler_cpu: Literal["Anderson2021", "Li2018", "Adams2019", "Mullapudi2016"] = (

        "Adams2019"

    )



                                                                                      

    asserts = False



                                                   

    debug = False



                                                         

                                                       

    scan_kernels = False





                                                         

class trace:

                                                 

    enabled = os.environ.get("TORCH_COMPILE_DEBUG", "0") == "1"



                       

    save_real_tensors = os.environ.get("TORCH_COMPILE_DEBUG_SAVE_REAL", "0") == "1"



                                                     

                                                                  

    debug_dir: Optional[str] = None



                                             

    debug_log = False



                                            

    info_log = False



                                                          

    fx_graph = True



                                         

    fx_graph_transformed = True



                                              

    ir_pre_fusion = True



                                             

    ir_post_fusion = True



                                      

    output_code = True



                                          

    graph_diagram = os.environ.get("INDUCTOR_POST_FUSION_SVG", "0") == "1"



                                       

    draw_orig_fx_graph = os.environ.get("INDUCTOR_ORIG_FX_SVG", "0") == "1"



                                                                         

                                                                                  

                                                                           

                                               

                                                                          

                                                                            

                                                                                  

                                      

    dot_graph_shape = os.environ.get("INDUCTOR_DOT_GRAPH_SHAPE_SVG", None)



                                                                               

                                               

                                                                                 

                                               

    log_url_for_graph_xform = os.environ.get("INDUCTOR_LOG_URL_FOR_GRAPH_XFORM", None)



                                           

    compile_profile = False



                             

                                                                

    upload_tar: Optional[Callable[[str], None]] = None



    log_autotuning_results = os.environ.get("LOG_AUTOTUNE_RESULTS", "0") == "1"



                                                                                     

             

                              

                  

                 

                             

                                                             

                                                             

    provenance_tracking_level: int = int(

        os.environ.get(

            "INDUCTOR_PROVENANCE", os.environ.get("TORCH_COMPILE_DEBUG", "0")

        )

    )





_save_config_ignore: list[str] = [

                                               

    "trace.upload_tar",

    "joint_custom_pre_pass",

    "joint_custom_post_pass",

    "pre_grad_custom_pass",

    "aot_inductor.repro_level",

    "aot_inductor.dump_aoti_minifier",

    "post_grad_custom_pre_pass",

    "post_grad_custom_post_pass",

    "_fuse_ddp_communication_passes",

    "_pre_fusion_custom_pass",

]



_cache_config_ignore_prefix: list[str] = [

                                                        

    "trace",

                        

    "cuda.cutlass_dir",

                  

    "worker_start_method",

    "compile_threads",

                                                      

    "post_grad_custom_post_pass",

    "post_grad_custom_pre_pass",

    "joint_custom_pre_pass",

    "joint_custom_post_pass",

    "_fuse_ddp_communication_passes",

    "_pre_fusion_custom_pass",

                                                           

    "always_complex_memory_overlap_TESTING_ONLY",

                                                             

    "fx_graph_cache",

    "fx_graph_remote_cache",

    "autotune_local_cache",

    "autotune_remote_cache",

]



                                                

external_matmul: list[Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]] = []





class test_configs:

    force_extern_kernel_in_multi_template: bool = False



    max_mm_configs: Optional[int] = None



    runtime_triton_dtype_assert = False

    static_cpp_dtype_assert = False



                                                       

                                                        

    autotune_choice_name_regex: Optional[str] = None

    autotune_choice_desc_regex: Optional[str] = None



    graphsafe_rng_func_ignores_fallback_random = False



    track_memory_lifecycle: Optional[Literal["assert", "log"]] = None



                                                                           

                      

    use_libtorch = False





if TYPE_CHECKING:

    from torch.utils._config_typing import *                    





                              

install_config_module(sys.modules[__name__])

