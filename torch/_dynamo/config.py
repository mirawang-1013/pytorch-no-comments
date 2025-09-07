



import getpass

import os

import sys

import tempfile

from os.path import abspath, dirname

from typing import Any, Callable, Literal, Optional, TYPE_CHECKING, Union



from torch._environment import is_fbcode

from torch.utils._config_module import Config, get_tristate_env, install_config_module





                                                    

                                                    

                                                                       

                                                                                                                

                                            

                                                                                                   

                                         

                           

log_file_name: Optional[str] = None



                                                                                       

verbose = os.environ.get("TORCHDYNAMO_VERBOSE", "0") == "1"



                                                                                   

verify_correctness = False



                                                                 

minimum_call_count = 1



                                                

dead_code_elimination = True



                                                       



                                                                              

                                                                               

                        

                                       

recompile_limit = 8



                                                                                

accumulated_recompile_limit = 256



                                                                                                                         

skip_code_recursive_on_recompile_limit_hit = True



                                                                            

                                                                           

                                                                               

                                                  

                                       

fail_on_recompile_limit_hit = False



cache_size_limit: int = Config(alias="torch._dynamo.config.recompile_limit")

accumulated_cache_size_limit: int = Config(

    alias="torch._dynamo.config.accumulated_recompile_limit"

)



                                    

skip_code_recursive_on_cache_limit_hit: bool = Config(

    alias="torch._dynamo.config.skip_code_recursive_on_recompile_limit_hit"

)

fail_on_cache_limit_hit: bool = Config(

    alias="torch._dynamo.config.fail_on_recompile_limit_hit"

)



                                                                           

                                                                           

                                                                         

                                                                        

                                                                          

specialize_int = False



                                                                           

                                                                             

                                                 

specialize_float = False



                                  

dynamic_shapes = True



use_lazy_graph_module = (

    os.environ.get("TORCH_COMPILE_USE_LAZY_GRAPH_MODULE", "1") == "1"

)



                                                                                

                                                                                                             

                                                                                              

                                           

assume_static_by_default = True



                                                                                         

                                     

                                                                                                       

                                                                                                         

automatic_dynamic_shapes = True



                                      

automatic_dynamic_shapes_mark_as: Literal["dynamic", "unbacked"] = "dynamic"



                                                             

                                                                                                                           

                                                                                               

                                                             

force_parameter_static_shapes = True



                                                                                  

                                                                                     

                                                                            

force_nn_module_property_static_shapes = True



                                                                            

                                                                           

                                                                           

                                                                            

        

allow_ignore_mark_dynamic = False



                                                                                                  

guard_nn_modules = True



                                                                         

                                                                             

                                                                               

                                                       

                                                                             

                                                                            

                                                  

                                                                               

                                                                       

            

                                                                                

                                                                          

guard_nn_modules_using_dict_tags = True



                                                                                 

                                                                       

                                                             

prepare_freezing = os.environ.get("TORCHDYNAMO_PREPARE_FREEZING", "0") == "1"



                                                     

traceable_tensor_subclasses: set[type[Any]] = set()



                                                                                

                                                                               

                                                                              

                                                                             

                                                                                

nontraceable_tensor_subclasses: set[type[Any]] = set()



                                                                                 

                                                                              

                                                                                     

                                                                

                                                              

suppress_errors = bool(os.environ.get("TORCHDYNAMO_SUPPRESS_ERRORS", False))



                                                                     

                                

                         

replay_record_enabled = os.environ.get("TORCH_COMPILE_REPLAY_RECORD", "0") == "1"



                                                       

rewrite_assert_with_torch_assert = True



                

disable = os.environ.get("TORCH_COMPILE_DISABLE", "0") == "1"



                                                                      

cprofile = os.environ.get("TORCH_COMPILE_CPROFILE", False)



                                  

skipfiles_inline_module_allowlist: dict[Any, Any] = {}



                                                                  

                                                                  

                                                               

        

allowed_functions_module_string_ignorelist = {

    "torch.distributions",

    "torch.testing",

    "torch._refs",

    "torch._prims",

    "torch._decomp",

}



                                                                                             

                                 

                                                                                 

                                                                               

                           

repro_after = os.environ.get("TORCHDYNAMO_REPRO_AFTER", None)



                                 

                                                                  

                                                       

                                                             

                                                        

                           

repro_level = int(os.environ.get("TORCHDYNAMO_REPRO_LEVEL", 2))



                                                                       

                                                                            

                                                                       

                                                                        

                                                                        

                

                                                                    

                            

                           

repro_forward_only = os.environ.get("TORCHDYNAMO_REPRO_FORWARD_ONLY") == "1"



                                                              

                                                                

                           

repro_tolerance = 1e-3





                                                                     

                                                                        

                              

                           

repro_ignore_non_fp = os.environ.get("TORCHDYNAMO_REPRO_IGNORE_NON_FP") == "1"



                                                                             

                                                                              

                                                                            

                              

                                       

same_two_models_use_fp64 = True



                                                                                                   

                                                                                  

                                          

capture_scalar_outputs = os.environ.get("TORCHDYNAMO_CAPTURE_SCALAR_OUTPUTS") == "1"



                                                                          

                                                                         

                                                                       

                                                                        

                                               

capture_dynamic_output_shape_ops = (

    os.environ.get("TORCHDYNAMO_CAPTURE_DYNAMIC_OUTPUT_SHAPE_OPS", "0") == "1"

)



                                

prefer_deferred_runtime_asserts_over_guards = False



                                                                                     

                                                                                 

                                                                                            

                                                               

allow_complex_guards_as_runtime_asserts = False



                                                                              

                                                                            

                                                                       

                                                               

                                                                        

                                                                          

                                                                          

                                                            

force_unspec_int_unbacked_size_like_on_torchrec_kjt = False



                                                                       

                                                                              

                                                                             

                                                                                  

                                  

                           

allow_unspec_int_on_nn_module = False



                                                                           

                                       

                                                                               

                                                                      

                       

                                                                          

                                                                               

                                                                    

                                                                    

                                                                          

                                                                            

                                                                           

                                                           

                                                                          

                                                                          

                  

optimize_ddp: Union[

    bool,

    Literal[

        "ddp_optimizer",

        "python_reducer",

        "python_reducer_without_compiled_forward",

        "no_optimization",

    ],

] = True



                                                                                                  

                                                         

                                                                                    

                                                                    

                                  

do_not_emit_runtime_asserts: bool = (

    os.environ.get("TORCH_DYNAMO_DO_NOT_EMIT_RUNTIME_ASSERTS", "0") == "1"

)



                                                                       

skip_torchrec = True



                                       

dont_skip_tracing = False



                

optimize_ddp_lazy_compile = False



                                                                        

              

use_lamba_guard_for_object_aliasing = True



                                                  

skip_fsdp_guards = True

                                                          

                                                                  

skip_fsdp_hooks = True



                                                  

                                                                                                   

                                                                               

skip_nnmodule_hook_guards = True



                                                         

                                                                              

                                                                          

                                      

skip_no_tensor_aliasing_guards_on_parameters = True



                                                                              

                                                     

skip_tensor_guards_with_matching_dict_tags = True



                                                                              

skip_guards_on_constant_func_defaults = True





                                                                            

                                                                            

                                              

 

                                     

                                        

                                 

 

                                                                               

                                            

 

                                                                  

 

                                                                           

                                                                           

                                                                             

assume_dunder_attributes_remain_unchanged = True



                                                                               

                                     

use_recursive_dict_tags_for_guards = True



                                                                          

                                  

max_saved_pointers_for_recursive_dict_tags_check = 256



                                                                           

raise_on_ctx_manager_usage = True



                                                   

raise_on_unsafe_aot_autograd = False



                                                                  

error_on_nested_jit_trace = True



                                                                      

                                                                

error_on_nested_fx_trace = True



                                                     

allow_rnn = False



                                                                

                                                                   

                                                                  

                          

capture_sparse_compute = False if is_fbcode() else True



                                                         

                   

                                       

error_on_recompile = False



                                                                                                   

report_guard_failures = True



                                                      

base_dir = dirname(dirname(dirname(abspath(__file__))))



                                   

trace_numpy = True



                                                      

                                                                               

numpy_default_float = "float64"

numpy_default_complex = "complex128"

numpy_default_int = "int64"



                                             

use_numpy_random_stream = False



                                                 

enable_cpp_guard_manager = True



                                           

enable_cpp_symbolic_shape_guards = not is_fbcode()



                                                  

enable_trace_contextlib = True



                                 

enable_trace_unittest = False



                                                                          

                                                                                     

enable_faithful_generator_behavior = True



                           

inline_inbuilt_nn_modules = Config(                               

    default=True,

    justknob="pytorch/compiler:inline_inbuilt_nn_modules",

)



                                                                

                                                                      

nested_graph_breaks = False



                                                                             

                                                        

                                                      

install_free_tensors = False



                                                                                                  

enable_cpp_framelocals_guard_eval = True



                                                           

                                        

use_graph_deduplication = False



                                                         

                                                         

track_nodes_for_deduplication = False



                                                         

         

graph_deduplication_lint = False



                                                                            

                                                                          

                                                                                                

issue_3_13_0_warning = True



                                                                                          

                                                   

allow_empty_graphs = False



                                                                                        

debug_force_nested_calls = False



                                                         

                                                    

debug_force_graph_break_on_leaf_return = False



                                                                

                                                                                                   

              

debug_disable_compile_counter = False



                                                                  

                                                   

record_compile_time_instruction_count = False





def default_debug_dir_root() -> str:

                               

    DEBUG_DIR_VAR_NAME = "TORCH_COMPILE_DEBUG_DIR"

    if DEBUG_DIR_VAR_NAME in os.environ:

        return os.path.join(os.environ[DEBUG_DIR_VAR_NAME], "torch_compile_debug")

    elif is_fbcode():

        return os.path.join(

            tempfile.gettempdir(), getpass.getuser(), "torch_compile_debug"

        )

    else:

        return os.path.join(os.getcwd(), "torch_compile_debug")





                           

debug_dir_root = default_debug_dir_root()



                           

_save_config_ignore = {

    "repro_after",

    "repro_level",

                                           

    "constant_functions",

                                        

    "skipfiles_inline_module_allowlist",

}



                                                                               

                                                                                   

                           

cudagraph_backend_keep_input_mutation = False



                                                                       

cudagraph_backend_support_input_mutation = False



                                                               

                                                                  

                                                            

                            

only_allow_pt2_compliant_ops = False



                                                                  

capture_autograd_function = True



                                                                  

capture_func_transforms = True



                                                                                              

log_compilation_metrics = True



                                                                                

                                                                    

                                                                                

                                    

reorderable_logging_functions: set[Callable[[Any], None]] = set()



                                                      

                          

                                                             

                                                                               

ignore_logger_methods: set[Callable[..., Any]] = set()



                                                                             

                  

inject_BUILD_SET_unimplemented_TESTING_ONLY = False



_autograd_backward_strict_mode_banned_ops = [

    "layout",

    "is_neg",

    "is_conj",

    "is_pinned",

]



_autograd_backward_strict_mode_conditional_banned_ops = [

    "stride",

    "storage_offset",

    "is_contiguous",

]



                                                

fake_tensor_cache_enabled = (

    os.environ.get("TORCH_FAKE_TENSOR_DISPATCH_CACHE", "1") == "1"

)



                                                                    

fake_tensor_cache_crosscheck_enabled = (

    os.environ.get("TORCH_FAKE_TENSOR_DISPATCH_CACHE_CROSSCHECK", "0") == "1"

)



                                                                              

                                        

fake_tensor_disable_inference_mode = True



                                                                

                                         

caching_precompile = os.environ.get("TORCH_CACHING_PRECOMPILE", "0") == "1"



strict_precompile = os.environ.get("TORCH_STRICT_PRECOMPILE", "0") == "1"



                                                                                          

                                                                                      

                                                                                       

                                                                                         

                                                                              

 

                                                                                      

                                                                                

                                                                             

compiled_autograd = False





                                                                       

                                                                          

                                                                              

                                                                       

graph_break_on_nn_param_ctor = True



                                                         

compiled_autograd_kwargs_override: dict[str, Any] = {}



                                                                         

                                                                              

                                                                     

                                                                        

                                                                          

                                                                            

                                                                          

                                                                        

               

enable_compiler_collectives = os.environ.get("TORCH_COMPILER_COLLECTIVES", "0") == "1"



                                                                       

                                                                           

                                                                       

                                                            

 

                                                                        

                                                                             

                                                                            

                                                                         

                                                                           

                                                                            

                                                                          

       

 

                                                                        

                                                                         

                                                                            

                                                                                  

                                                                         

                                                                               

                                  

automatic_dynamic_local_pgo: bool = Config(

    justknob="pytorch/remote_cache:enable_local_automatic_dynamic_pgo",

    env_name_force="TORCH_DYNAMO_AUTOMATIC_DYNAMIC_LOCAL_PGO",

    default=True,

)



                                    

automatic_dynamic_remote_pgo: Optional[bool] = get_tristate_env(

    "TORCH_DYNAMO_AUTOMATIC_DYNAMIC_REMOTE_PGO"

)



                                

_unsafe_skip_fsdp_module_guards = (

    os.environ.get("UNSAFE_SKIP_FSDP_MODULE_GUARDS", "0") == "1"

)



                                                                          

pt2_compile_id_prefix: Optional[str] = os.environ.get("PT2_COMPILE_ID_PREFIX", None)



                                  

run_gc_after_compile = Config(                               

    default=True,

    justknob="pytorch/compiler:enable_run_gc_after_compile",

    env_name_default="TORCH_DYNAMO_RUN_GC_AFTER_COMPILE",

)



                                                                                

                                                                                 

wrap_top_frame = False



                                                                                

                                  

record_runtime_overhead = True



enable_aot_compile = False



                                                     

_custom_ops_profile: Optional[Any] = None



if TYPE_CHECKING:

    from torch.utils._config_typing import *                    



    def _make_closure_patcher(**changes: Any) -> Any: ...





install_config_module(sys.modules[__name__])

