 

                                                            

                                                

 

                                                                

                 

 

                                                                     

                     

 

                                                                        

                            



import inspect

import os



            

import pkgutil

import re

from os import path



                                                                    

                                              

import torch





                                                                               

                                                                             

                                                                               





try:

    import torchvision              

except ImportError:

    import warnings



    warnings.warn('unable to load "torchvision" package')



RELEASE = os.environ.get("RELEASE", False)



import pytorch_sphinx_theme2





html_theme = "pytorch_sphinx_theme2"

html_theme_path = [pytorch_sphinx_theme2.get_html_theme_path()]





                                                                           



                                                                     

                                                                     

       

extensions = [

    "sphinx.ext.autodoc",

    "sphinx.ext.autosummary",

    "sphinx.ext.doctest",

    "sphinx.ext.intersphinx",

    "sphinx.ext.todo",

    "sphinx.ext.coverage",

    "sphinx.ext.napoleon",

    "sphinx.ext.autosectionlabel",

    "sphinxcontrib.katex",

    "sphinx_copybutton",

    "sphinx_design",

    "myst_nb",

    "sphinx.ext.linkcode",

    "sphinxcontrib.mermaid",

    "sphinx_sitemap",

]



myst_enable_extensions = [

    "colon_fence",

    "deflist",

    "html_image",

]



html_baseurl = "https://docs.pytorch.org/docs/stable/"                             

sitemap_locales = [None]

sitemap_excludes = [

    "search.html",

    "genindex.html",

]

sitemap_url_scheme = "{link}"



html_additional_pages = {

    "404": "404.html",

}



                                       

autosummary_generate = True

numpydoc_show_class_members = False



                                                                   

                                                                 

                                                           

autosectionlabel_prefix_document = True



               

 

 



katex_prerender = True



                                        

project = "PyTorch"

copyright = "PyTorch Contributors"

author = "PyTorch Contributors"

torch_version = str(torch.__version__)



                                                                              

                                                                           

                  

 

                        

                              

version = "main (" + torch_version + " )"

                                                 

release = "main"



                             

                                                                   

if RELEASE:

                                

                                                                                     

                                                                 

    version = ".".join(torch_version.split(".")[:2])

    html_title = " ".join((project, version, "documentation"))

    release = version



switcher_version = "main" if not RELEASE else version



html_static_path = ["_static"]

html_theme_options = {

    "logo": {"text": "Home"},

    "analytics_id": "GTM-T8XT4PS",

    "canonical_url": "https://pytorch.org/docs/stable/",

    "switcher": {

        "json_url": "https://docs.pytorch.org/docs/pytorch-versions.json",

        "version_match": switcher_version,

    },

    "show_toc_level": 2,

    "navigation_with_keys": False,

    "external_links": [

        {

            "name": "Tutorials",

            "url": "https://pytorch.org/tutorials/",

        },

    ],

    "show_version_warning_banner": True,

    "icon_links": [

        {

            "name": "X",

            "url": "https://x.com/PyTorch",

            "icon": "fa-brands fa-x-twitter",

        },

        {

            "name": "GitHub",

            "url": "https://github.com/pytorch/pytorch",

            "icon": "fa-brands fa-github",

        },

        {

            "name": "PyTorch Forum",

            "url": "https://discuss.pytorch.org/",

            "icon": "fa-brands fa-discourse",

        },

        {

            "name": "PyPi",

            "url": "https://pypi.org/project/torch/",

            "icon": "fa-brands fa-python",

        },

    ],

    "navbar_align": "left",

    "navbar_start": ["version-switcher", "navbar-logo"],

    "navbar_center": ["navbar-nav"],

    "navbar_end": ["search-field-custom", "theme-switcher", "navbar-icon-links"],

    "header_links_before_dropdown": 6,

    "navbar_persistent": [],

    "use_edit_page_button": True,

    "pytorch_project": "docs",

}



theme_variables = pytorch_sphinx_theme2.get_theme_variables()

html_context = {

    "github_url": "https://github.com",

    "github_user": "pytorch",

    "github_repo": "pytorch",

    "feedback_url": "https://github.com/pytorch/pytorch",

    "github_version": "main",

    "pytorch_project": "docs",

    "doc_path": "docs/source",

    "theme_variables": theme_variables,

                                  

                                                            

    "library_links": theme_variables.get("library_links", []),

    "version": version,

    "date_info": {

        "paths_to_skip": ["generated/", "index"],

    },

}



napoleon_use_ivar = True



                                                                        

templates_path = [

    "_templates",

    os.path.join(os.path.dirname(pytorch_sphinx_theme2.__file__), "templates"),

]

                                                 



coverage_ignore_functions = [

           

    "typename",

                

    "check_error",

    "cudart",

    "is_bf16_supported",

                           

    "zip_arguments",

    "zip_by_key",

                                

    "is_available",

                                             

    "gc_context",

    "state_dict",

                                      

    "construct_and_record_rdzv_event",

    "record_rdzv_event",

                                       

    "initialize_metrics",

                                                   

    "get_rendezvous_handler",

                              

    "launch",

    "main",

    "parse_args",

                           

    "is_available",

                           

    "config_from_args",

    "determine_local_world_size",

    "get_args_parser",

    "get_rdzv_endpoint",

    "get_use_env",

    "main",

    "parse_args",

    "parse_min_max_nnodes",

    "run",

    "run_script_path",

                                     

    "is_dependent",

               

    "import_module",

               

    "export_opnames",

                                      

    "execWrapper",

                

    "unregister_custom_op_symbolic",

                           

    "default_eval_fn",

                    

    "disable_global_flags",

    "flags_frozen",

                                                 

    "register_ddp_comm_hook",

                       

    "DistributedDataParallelCPU",

                 

    "set_module",

    "burn_in_info",

    "get_info_and_burn_skeleton",

    "get_inline_skeleton",

    "get_model_info",

    "get_storage_info",

    "hierarchical_pickle",

                             

    "autocast_decorator",

                                               

    "apply_permutation",

    "pack_weight_bias",

                                                 

    "get_quantized_weight",

                                  

    "get_matching_subgraph_pairs",

                                 

    "add_loggers_to_model",

    "create_a_shadows_b",

                             

    "add_op_to_sets_of_related_ops",

    "get_base_name_for_op",

    "get_base_name_to_sets_of_related_ops",

    "get_node_type_to_io_type_map",

    "get_unmatchable_types_map",

                                    

    "create_add_loggers_graph",

    "create_n_transformed_and_logged_copies_of_subgraph",

    "create_one_transformed_and_logged_copy_of_subgraph",

    "create_results_comparison",

    "create_submodule_from_subgraph",

    "extract_weight_comparison",

    "group_results_by_subgraph",

    "print_n_shadows_summary",

                                  

    "end_node_matches_reversed_fusion",

    "get_reversed_fusions",

    "get_type_a_related_to_b",

                          

    "get_arg_indices_of_inputs_to_log",

    "get_node_first_input_and_output_type",

    "get_node_input_qparams",

    "get_normalized_nth_input",

    "get_number_of_non_param_args",

    "get_target_type_str",

    "maybe_add_missing_fqns",

    "maybe_dequantize_first_two_tensor_args_and_handle_tuples",

    "op_type_supports_shadowing",

    "rekey_logger_info_on_node_name_of_model",

    "return_first_non_observer_node",

                                 

    "extract_weight_from_node",

    "get_conv_fun_weight",

    "get_conv_mod_weight",

    "get_linear_fun_weight",

    "get_linear_mod_weight",

    "get_lstm_mod_weights",

    "get_lstm_weight",

    "get_op_to_type_to_weight_extraction_fn",

    "get_qconv_fun_weight",

    "get_qlinear_fun_weight",

    "get_qlstm_weight",

    "mod_0_weight_detach",

    "mod_weight_bias_0",

    "mod_weight_detach",

                                       

    "fqn_to_module",

    "get_arg_info_from_tensor_fqn",

    "module_contains_param",

    "module_to_fqn",

    "swap_module",

                                                     

    "get_executorch_backend_config",

                                                 

    "get_fbgemm_backend_config",

                                                 

    "get_native_backend_config",

    "get_native_backend_config_dict",

    "get_test_only_legacy_native_backend_config",

    "get_test_only_legacy_native_backend_config_dict",

                                                 

    "get_onednn_backend_config",

                                                  

    "get_qnnpack_backend_config",

                                                   

    "get_tensorrt_backend_config",

    "get_tensorrt_backend_config_dict",

                                                

    "entry_to_pretty_str",

    "get_fused_module_classes",

    "get_fuser_method_mapping",

    "get_fusion_pattern_to_extra_inputs_getter",

    "get_fusion_pattern_to_root_node_getter",

    "get_module_to_qat_module",

    "get_pattern_to_dtype_configs",

    "get_pattern_to_input_type_to_index",

    "get_qat_module_classes",

    "get_root_module_to_quantized_reference_module",

    "pattern_to_human_readable",

    "remove_boolean_dispatch_from_name",

                                              

    "get_x86_backend_config",

                                        

    "fuse_known_modules",

    "fuse_modules_qat",

                                                 

    "fuse_conv_bn",

    "fuse_conv_bn_relu",

    "fuse_convtranspose_bn",

    "fuse_linear_bn",

    "get_fuser_method",

    "get_fuser_method_new",

                                      

    "convert",

    "convert_custom_module",

    "convert_standalone_module",

    "convert_weighted_module",

                                   

    "fuse",

                                              

    "lower_to_fbgemm",

                                               

    "lower_to_qnnpack",

                                            

    "get_default_fusion_patterns",

    "get_default_output_activation_post_process_map",

    "get_default_quant_patterns",

                                      

    "insert_observers_for_model",

    "prepare",

    "propagate_dtypes_for_known_nodes",

                                    

    "all_node_args_except_first",

    "all_node_args_have_no_tensors",

    "assert_and_get_unique_device",

    "collect_producer_nodes",

    "create_getattr_from_value",

    "create_node_from_old_node_preserve_meta",

    "get_custom_module_class_keys",

    "get_linear_prepack_op_for_dtype",

    "get_new_attr_name_with_prefix",

    "get_non_observable_arg_indexes_and_types",

    "get_qconv_prepack_op",

    "get_skipped_module_name_and_classes",

    "graph_module_from_producer_nodes",

    "maybe_get_next_module",

    "node_arg_is_bias",

    "node_arg_is_weight",

    "return_arg_list",

                                            

    "bfs_trace_with_node_process",

    "find_sequential_partitions",

    "get_equivalent_types",

    "update_equivalent_types_dict",

                                        

    "prepare",

                                                       

    "reference_representation_rewrite",

                                      

    "fold_bn_weights_into_conv_node",

    "remove_tensor_overload_for_qdq_ops",

                                   

    "get_default_qat_qconfig",

    "get_default_qat_qconfig_dict",

    "get_default_qconfig",

    "get_default_qconfig_dict",

    "qconfig_equals",

                                                 

    "get_default_compare_output_module_list",

    "get_default_dynamic_quant_module_mappings",

    "get_default_dynamic_sparse_quant_module_mappings",

    "get_default_float_to_quantized_operator_mappings",

    "get_default_qat_module_mappings",

    "get_default_qconfig_propagation_list",

    "get_default_static_quant_module_mappings",

    "get_default_static_quant_reference_module_mappings",

    "get_default_static_sparse_quant_module_mappings",

    "get_dynamic_quant_module_class",

    "get_embedding_qat_module_mappings",

    "get_embedding_static_quant_module_mappings",

    "get_quantized_operator",

    "get_static_quant_module_class",

    "no_observer_set",

                                    

    "get_default_custom_config_dict",

                                       

    "attach_preserved_attrs_to_model",

    "convert_to_reference_fx",

                                        

    "convert_dynamic_jit",

    "convert_jit",

    "fuse_conv_bn_jit",

    "prepare_dynamic_jit",

    "prepare_jit",

    "quantize_dynamic_jit",

    "quantize_jit",

    "script_qconfig",

    "script_qconfig_dict",

                                         

    "convert_pt2e",

    "prepare_pt2e",

    "prepare_qat_pt2e",

                                                         

    "get_embedding_operators_config",

                                                             

    "get_bias_qspec",

    "get_input_act_qspec",

    "get_output_act_qspec",

    "get_weight_qspec",

    "propagate_annotation",

    "register_annotator",

                                 

    "activation_dtype",

    "activation_is_dynamically_quantized",

    "activation_is_int32_quantized",

    "activation_is_int8_quantized",

    "activation_is_statically_quantized",

    "calculate_qmin_qmax",

    "check_min_max_valid",

    "check_node",

    "determine_qparams",

    "get_combined_dict",

    "get_fqn_to_example_inputs",

    "get_qconfig_dtypes",

    "get_qparam_dict",

    "get_quant_type",

    "get_swapped_custom_module_class",

    "getattr_from_fqn",

    "has_no_children_ignoring_parametrizations",

    "is_per_channel",

    "is_per_tensor",

    "op_is_int8_dynamically_quantized",

    "to_underlying_dtype",

    "validate_qmin_qmax",

    "weight_dtype",

    "weight_is_quantized",

    "weight_is_statically_quantized",

                              

    "get_cudnn_mode",

    "init_dropout_state",

                                 

    "create_args",

                                  

    "custom_bwd",

    "custom_fwd",

                           

    "amp_definitely_not_available",

                       

    "graph_pool_handle",

    "is_current_stream_capturing",

    "make_graphed_callables",

                       

    "reset_peak_memory_stats",

                     

    "all_gather",

    "all_reduce",

    "broadcast",

    "init_rank",

    "reduce",

    "reduce_scatter",

    "unique_id",

    "version",

                     

    "range",

    "range_end",

    "range_start",

                         

    "init",

    "profile",

    "start",

    "stop",

                       

    "get_rng_state",

    "get_rng_state_all",

    "initial_seed",

    "manual_seed",

    "manual_seed_all",

    "seed",

    "seed_all",

    "set_rng_state",

    "set_rng_state_all",

                                                               

    "hook_with_zero_step",

    "hook_with_zero_step_interleaved",

                                                                    

    "post_localSGD_hook",

                                                                    

    "quantization_perchannel_hook",

    "quantization_pertensor_hook",

                                                        

    "average_parameters",

    "average_parameters_or_parameter_groups",

    "get_params_to_average",

                                                  

    "create_default_global_load_plan",

    "create_default_global_save_plan",

    "create_default_local_load_plan",

    "create_default_local_save_plan",

                                            

    "load_sharded_optimizer_state_dict",

                                                  

    "create_read_items_for_chunk_list",

                                                    

    "load_state_dict",

                                                   

    "save_state_dict",

                                        

    "find_state_dict_object",

    "find_tensor_shard",

                                        

    "all_gather",

    "all_gather_object_enforce_type",

    "broadcast",

                                        

    "all_gather",

    "all_gather_coalesced",

    "all_gather_into_tensor",

    "all_gather_object",

    "all_reduce",

    "all_reduce_coalesced",

    "all_to_all",

    "all_to_all_single",

    "barrier",

    "batch_isend_irecv",

    "broadcast",

    "broadcast_object_list",

    "destroy_process_group",

    "gather",

    "gather_object",

    "get_backend",

    "get_backend_config",

    "get_global_rank",

    "get_group_rank",

    "get_process_group_ranks",

    "get_rank",

    "get_world_size",

    "init_process_group",

    "irecv",

    "is_backend_available",

    "is_gloo_available",

    "is_initialized",

    "is_mpi_available",

    "is_nccl_available",

    "is_torchelastic_launched",

    "is_ucc_available",

    "isend",

    "monitored_barrier",

    "new_group",

    "new_subgroups",

    "new_subgroups_by_enumeration",

    "recv",

    "reduce",

    "reduce_scatter",

    "reduce_scatter_tensor",

    "scatter",

    "scatter_object_list",

    "send",

    "supports_complex",

                                               

    "get_logging_handler",

                                           

    "configure",

    "getStream",

    "get_elapsed_time_ms",

    "prof",

    "profile",

    "publish_metric",

    "put_metric",

                                                   

    "get_std_cm",

    "to_map",

                                                               

    "get_error_handler",

                                                         

    "get_libc",

    "redirect",

                                                        

    "tail_logfile",

                                                             

    "get_method_name",

                                                          

    "create_rdzv_handler",

                                                      

    "find_free_port",

    "stop_etcd",

                                                     

    "cas_delay",

                                                                

    "create_rdzv_handler",

                                                

    "parse_rendezvous_endpoint",

                                         

    "configure",

    "expires",

                                         

    "get_env_variable_or_raise",

    "get_socket_with_port",

                                                 

    "create_c10d_store",

    "get_free_port",

    "get_socket_with_port",

                                               

    "get_log_level",

                                             

    "get_logger",

                                           

    "barrier",

    "get_all",

    "synchronize",

    "store_timeout",

                                 

    "always_wrap_policy",

    "enable_wrap",

    "lambda_auto_wrap_policy",

    "size_based_auto_wrap_policy",

    "transformer_auto_wrap_policy",

    "wrap",

                                     

    "all_gather",

    "all_reduce",

    "all_to_all",

    "all_to_all_single",

    "broadcast",

    "gather",

    "reduce",

    "reduce_scatter",

    "scatter",

                                           

    "get_arg_return_types_from_interface",

    "instantiate_non_scriptable_remote_module_template",

    "instantiate_scriptable_remote_module_template",

                                                               

    "get_remote_module_template",

                                   

    "as_functional_optim",

    "register_functional_optim",

                                  

    "register_rendezvous_handler",

    "rendezvous",

                               

    "get_worker_info",

    "method_factory",

    "new_method",

    "remote",

    "rpc_async",

    "rpc_sync",

    "shutdown",

                                            

    "backend_registered",

    "construct_rpc_backend_options",

    "init_backend",

    "register_backend",

                                    

    "deserialize",

    "serialize",

                                           

    "parallelize_module",

                                                     

    "input_reshard",

                                            

    "loss_parallel",

                                             

    "make_sharded_output_tensor",

                               

    "broadcast_all",

    "clamp_probs",

    "logits_to_probs",

    "probs_to_logits",

    "tril_matrix_to_vec",

    "vec_to_tril_matrix",

                       

    "annotate",

                                                   

    "check_dependency",

    "combine_two_partitions",

    "get_bfs_level_partition",

    "get_device_partition_stats",

    "get_device_to_partitions_mapping",

    "get_logical_id_to_device",

    "get_node_to_partition_mapping",

    "reorganize_partitions",

    "reset_partition_device",

    "set_parents_and_children",

                                      

    "get_unique_attr_name_in_module",

    "split_const_subgraphs",

                                 

    "set_trace",

                                                     

    "adaptiveavgpool2d_check",

    "adaptiveavgpool2d_inference_rule",

    "add_inference_rule",

    "all_eq",

    "bn2d_inference_rule",

    "broadcast_types",

    "calculate_out_dimension",

    "conv2d_inference_rule",

    "conv_refinement_rule",

    "conv_rule",

    "element_wise_eq",

    "expand_to_tensor_dim",

    "first_two_eq",

    "flatten_check",

    "flatten_inference_rule",

    "flatten_refinement_rule",

    "get_attr_inference_rule",

    "get_greatest_upper_bound",

    "get_parameter",

    "linear_check",

    "linear_inference_rule",

    "linear_refinement_rule",

    "maxpool2d_check",

    "maxpool2d_inference_rule",

    "register_algebraic_expressions_inference_rule",

    "register_inference_rule",

    "register_refinement_rule",

    "relu_inference_rule",

    "reshape_inference_rule",

    "transpose_inference_rule",

                                        

    "are_nodes_independent",

    "may_depend_on",

    "merge_matmul",

    "split_result_tensors",

                                       

    "embedding_override",

    "functional_relu_override",

    "gen_constructor_wrapper",

    "nn_layernorm_override",

    "proxys_to_metas",

    "symbolic_trace",

    "torch_abs_override",

    "torch_nn_relu_override",

    "torch_relu_override",

    "torch_where_override",

                                                            

    "is_algebraic_expression",

    "is_bool_expr",

    "is_dim",

                                                                      

    "adaptive_inference_rule",

    "add_layer_norm_constraints",

    "add_linear_constraints",

    "arange_inference_rule",

    "assert_inference_rule",

    "batchnorm_inference_rule",

    "bmm_inference_rule",

    "broadcasting_inference_rule",

    "conv2d_inference_rule",

    "cumsum_inference_rule",

    "embedding_inference_rule",

    "embedding_inference_rule_functional",

    "eq_inference_rule",

    "equality_inference_rule",

    "expand_inference_rule",

    "flatten_inference_rule",

    "full_inference_rule",

    "gen_broadcasting_constraints",

    "gen_embedding_rules",

    "gen_layer_norm_constraints",

    "generate_flatten_constraints",

    "get_attr_inference_rule",

    "getitem_inference_rule",

    "gt_inference_rule",

    "index_select_inference_rule",

    "layer_norm_functional",

    "layer_norm_inference_rule",

    "linear_constraints",

    "linear_inference_rule",

    "lt_inference_rule",

    "masked_fill_inference_rule",

    "maxpool_inference_rule",

    "neq_inference_rule",

    "range_check",

    "register_inference_rule",

    "relu_inference_rule",

    "reshape_inference_rule",

    "size_inference_rule",

    "tensor_inference_rule",

    "torch_dim_inference_rule",

    "torch_linear_inference_rule",

    "transpose_inference_rule",

    "type_inference_rule",

    "view_inference_rule",

                                                                           

    "apply_padding",

    "broadcast_dim",

    "calc_last_two_dims",

    "create_equality_constraints_for_broadcasting",

    "gen_all_reshape_possibilities",

    "gen_broadcasting_constraints",

    "gen_consistency_constraints",

    "gen_greatest_upper_bound",

    "gen_lists_of_dims",

    "generate_all_broadcasting_possibilities_no_padding",

    "generate_all_int_dyn_dim_possibilities",

    "generate_binconstraint_d",

    "generate_binconstraint_t",

    "generate_broadcasting",

    "generate_calc_conv",

    "generate_calc_maxpool",

    "generate_calc_product",

    "generate_conj",

    "generate_d_gub",

    "generate_disj",

    "generate_gub",

    "generate_reshape",

    "is_dim_div_by_target",

    "is_target_div_by_dim",

    "no_broadcast_dim_with_index",

    "register_transformation_rule",

    "transform_constraint",

    "transform_get_item",

    "transform_get_item_tensor",

    "transform_index_select",

    "transform_transpose",

    "valid_index",

    "valid_index_tensor",

                                                                 

    "evaluate_conditional_with_constraints",

                                                      

    "gen_bvar",

    "gen_dvar",

    "gen_nat_constraints",

    "gen_tensor_dims",

    "gen_tvar",

                                        

    "extract_subgraph",

    "fuse",

    "gen_mkl_autotuner",

    "matches_module_pattern",

    "modules_to_mkldnn",

    "optimize_for_inference",

    "remove_dropout",

    "replace_node_module",

    "reset_modules",

    "use_mkl_length",

                                             

    "get_comm_latency_between",

    "get_extra_size_of",

    "get_latency_of_one_partition",

    "get_latency_of_partitioned_graph",

    "get_partition_to_latency_mapping",

                                        

    "decompose",

    "disable_autocast_cache",

    "disable_proxy_modes_tracing",

    "dispatch_trace",

    "extract_val",

    "fake_signature",

    "fetch_sym_proxy",

    "fetch_object_proxy",

    "get_innermost_proxy_mode",

    "get_isolated_graphmodule",

    "get_proxy_slot",

    "get_torch_dispatch_modes",

    "has_proxy_slot",

    "is_sym_node",

    "maybe_handle_decomp",

    "proxy_call",

    "set_meta",

    "set_original_aten_op",

    "set_proxy_slot",

    "snapshot_fake",

    "thunkify",

    "track_tensor",

    "track_tensor_tree",

    "wrap_key",

    "wrapper_and_args_for_make_fx",

                                     

    "record_shapeenv_event",

    "replay_shape_env_events",

    "shape_env_check_state_equal",

                                    

    "ceil_impl",

    "floor_ceil_helper",

    "floor_impl",

    "method_to_operator",

    "sympy_is_channels_last_contiguous_2d",

    "sympy_is_channels_last_contiguous_3d",

    "sympy_is_channels_last_strides_2d",

    "sympy_is_channels_last_strides_3d",

    "sympy_is_channels_last_strides_generic",

    "sympy_is_contiguous",

    "sympy_is_contiguous_generic",

    "to_node",

    "wrap_node",

    "sym_sqrt",

                                           

    "bind_symbols",

    "cast_symbool_to_symint_guardless",

    "create_contiguous",

    "error",

    "eval_guards",

    "eval_is_non_overlapping_and_dense",

    "expect_true",

    "find_symbol_binding_fx_nodes",

    "free_symbols",

    "free_unbacked_symbols",

    "fx_placeholder_targets",

    "fx_placeholder_vals",

    "guard_bool",

    "guard_float",

    "guard_int",

    "guard_scalar",

    "has_hint",

    "has_symbolic_sizes_strides",

    "is_channels_last_contiguous_2d",

    "is_channels_last_contiguous_3d",

    "is_channels_last_strides_2d",

    "is_channels_last_strides_3d",

    "is_contiguous",

    "is_non_overlapping_and_dense_indicator",

    "is_nested_int",

    "is_symbol_binding_fx_node",

    "is_symbolic",

                                            

    "reify",

                                             

    "edge",

    "match",

    "ordering",

    "supercedes",

                                            

    "reify_object",

    "unifiable",

    "unify_object",

                                                                 

    "ambiguities",

    "ambiguous",

    "consistent",

    "edge",

    "ordering",

    "super_signature",

    "supercedes",

                                                             

    "dispatch",

    "ismethod",

                                                                   

    "ambiguity_warn",

    "halt_ordering",

    "restart_ordering",

    "source",

    "str_signature",

    "variadic_signature_matches",

    "variadic_signature_matches_iter",

    "warning_text",

                                                              

    "expand_tuples",

    "groupby",

    "raises",

    "reverse_dict",

                                                                 

    "isvariadic",

                                                         

    "assoc",

    "assoc_in",

    "dissoc",

    "first",

    "get_in",

    "getter",

    "groupby",

    "itemfilter",

    "itemmap",

    "keyfilter",

    "keymap",

    "merge",

    "merge_with",

    "update_in",

    "valfilter",

    "valmap",

                                             

    "freeze",

    "hashable",

    "raises",

    "reverse_dict",

    "transitive_get",

    "xfail",

                                                

    "var",

    "vars",

                                             

    "check_for_type_equality",

    "convert_eq",

    "infer_symbolic_types",

    "infer_symbolic_types_single_pass",

    "substitute_all_types",

    "substitute_solution_one_type",

    "unify_eq",

                                     

    "bisect",

    "translation_validation_enabled",

    "translation_validation_timeout",

    "z3op",

    "z3str",

                           

    "reduce_graph_module",

    "reduce_package_graph_module",

                   

    "has_side_effect",

    "map_aggregate",

    "map_arg",

                               

    "check_for_mutable_operation",

    "create_type_hint",

    "get_signature_for_torch_op",

    "normalize_function",

    "normalize_module",

    "type_matches",

                                            

    "annotate_getitem_nodes",

                                         

    "partition_cudagraphs",

                                             

    "get_CSE_banned_ops",

                                        

    "get_size_of_all_nodes",

    "get_size_of_node",

    "get_tensor_meta",

    "replace_target_nodes_with",

                                        

    "pass_result_wrapper",

    "this_before_that_pass_constraint",

                                      

    "any_chain",

    "chain",

    "create_op_support",

                                 

    "default_matching",

    "extract_attrs_for_lowering",

    "lift_lowering_attrs_to_nodes",

                                  

    "inplace_wrapper",

    "log_hook",

    "loop_pass",

    "these_before_those_pass_constraint",

    "this_before_that_pass_constraint",

                               

    "reinplace",

                                  

    "split_module",

                                 

    "getattr_recursive",

    "setattr_recursive",

    "split_by_tags",

                                   

    "generate_inputs_for_submodules",

                                  

    "get_acc_ops_name",

    "get_node_target",

    "is_node_output_tensor",

    "legalize_graph",

                                  

    "compare_graphs",

    "lift_subgraph_as_module",

                                       

    "erase_nodes",

    "fuse_as_graphmodule",

    "fuse_by_partitions",

    "insert_subgm",

    "topo_sort",

    "validate_partition",

                                                

    "check_subgraphs_connected",

    "get_source_partitions",

                    

    "assert_fn",

                                

    "replace_pattern",

    "replace_pattern_with_filters",

                          

    "is_consistent",

    "is_more_precise",

                        

    "format_stack",

    "get_current_meta",

    "has_preserved_node_meta",

    "preserve_node_meta",

    "reset_grad_fn_seq_nr",

    "set_current_meta",

    "set_grad_fn_seq_nr",

    "set_stack_trace",

                           

    "ann_to_type",

    "check_fn",

    "get_enum_value_type",

    "get_param_names",

    "get_signature",

    "get_type_line",

    "is_function_or_method",

    "is_tensor",

    "is_vararg",

    "parse_type_line",

    "split_type_line",

    "try_ann_to_type",

    "try_real_annotations",

                        

    "build_class_def",

    "build_def",

    "build_ignore_context_manager",

    "build_param",

    "build_param_list",

    "build_stmts",

    "build_withitems",

    "find_before",

    "get_class_assigns",

    "get_class_properties",

    "get_default_args",

    "get_default_args_for_class",

    "get_jit_class_def",

    "get_jit_def",

    "is_reserved_name",

    "is_torch_jit_ignore_context_manager",

                                 

    "format_bytecode",

    "generate_upgraders_bytecode",

                         

    "apply_permutation",

    "quantize_linear_modules",

    "quantize_rnn_cell_modules",

    "quantize_rnn_modules",

                   

    "define",

    "get_ctx",

    "impl",

    "impl_abstract",

                                    

    "is_masked_tensor",

                                        

    "as_masked_tensor",

    "masked_tensor",

                                

    "clean_worker",

                                      

    "fd_id",

    "init_reductions",

    "rebuild_cuda_tensor",

    "rebuild_meta_tensor",

    "rebuild_event",

    "rebuild_nested_tensor",

    "rebuild_sparse_coo_tensor",

    "rebuild_sparse_compressed_tensor",

    "rebuild_storage_empty",

    "rebuild_storage_fd",

    "rebuild_storage_filename",

    "rebuild_tensor",

    "rebuild_typed_storage",

    "rebuild_typed_storage_child",

    "reduce_event",

    "reduce_storage",

    "reduce_tensor",

    "reduce_typed_storage",

    "reduce_typed_storage_child",

    "storage_from_cache",

                                 

    "start_processes",

                         

    "adaptive_max_pool1d_with_indices",                                     

    "adaptive_max_pool2d_with_indices",                                     

    "adaptive_max_pool3d_with_indices",                                     

    "assert_int_or_pair",                                

    "fractional_max_pool2d_with_indices",                                       

    "fractional_max_pool3d_with_indices",                                       

    "max_pool1d_with_indices",                            

    "max_pool2d_with_indices",                            

    "max_pool3d_with_indices",                            

    "multi_head_attention_forward",

                   

    "conv1d_input",                                          

    "conv1d_weight",                                          

    "conv2d_input",                                          

    "conv2d_weight",                                          

    "conv3d_input",                                          

    "conv3d_weight",                                          

                   

    "constant",              

    "dirac",              

    "eye",              

    "kaiming_normal",              

    "kaiming_uniform",              

    "normal",              

    "orthogonal",              

    "sparse",              

    "uniform",              

    "xavier_normal",              

    "xavier_uniform",              

                          

    "apply_permutation",              

                            

    "consume_prefix_in_state_dict_if_present",

                            

    "broadcast",

    "broadcast_coalesced",

    "gather",

    "reduce_add",

    "reduce_add_coalesced",

    "scatter",

                                     

    "data_parallel",

                                      

    "get_a_var",

    "parallel_apply",

                                 

    "replicate",

                                      

    "gather",

    "is_namedtuple",

    "scatter",

    "scatter_kwargs",

                        

    "bind",                                

                          

    "reshape_from_tensor_shape",

    "shape_as_tensor",

                                

    "add",

    "avg_pool2d",

    "cat",

    "conv2d",

    "conv2d_relu",

    "conv_prepack",

    "dequantize",

    "linear",

    "linear_prepack",

    "max_pool2d",

    "nchw2nhwc",

    "nhwc2nchw",

    "quantize_per_tensor",

    "register_quantized_ops",

    "relu",

    "reshape",

    "sigmoid",

    "slice",

    "upsample_nearest2d",

                                

    "args_have_same_dtype",

    "check_training_mode",

    "dequantize_helper",

    "is_complex_value",

    "quantize_helper",

    "quantized_args",

    "requantize_bias_helper",

                                 

    "dequantize",

    "div",

    "embedding_bag",

    "fake_quantize_per_tensor_affine",

    "flip",

    "fmod",

    "isfinite",

    "isinf",

    "nan_to_num",

    "quantize_per_tensor",

    "quantized_add",

    "quantized_add_relu",

    "quantized_cat",

    "quantized_conv1d",

    "quantized_conv1d_relu",

    "quantized_conv2d",

    "quantized_conv2d_relu",

    "quantized_conv3d",

    "quantized_conv3d_relu",

    "quantized_conv_transpose1d",

    "quantized_conv_transpose2d",

    "quantized_conv_transpose3d",

    "quantized_group_norm",

    "quantized_hardswish",

    "quantized_instance_norm",

    "quantized_layer_norm",

    "quantized_leaky_relu",

    "quantized_linear",

    "quantized_linear_relu",

    "quantized_mul",

    "quantized_sigmoid",

    "slice",

    "sort",

    "topk",

                                 

    "Delete",

    "add",

    "append",

    "arange",

    "argsort",

    "atleast_1d",

    "atleast_2d",

    "atleast_3d",

    "cat",

    "chunk",

    "clamp",

    "clamp_max",

    "clamp_min",

    "constant_pad_nd",

    "cumsum",

    "embedding_bag",

    "embedding_renorm",

    "flatten",

    "gather",

    "hardtanh",

    "hstack",

    "im2col",

    "index",

    "index_copy",

    "index_fill",

    "index_put",

    "insert",

    "linalg_det",

    "linalg_vector_norm",

    "logdet",

    "masked_scatter",

    "masked_select",

    "mm",

    "narrow",

    "normal",

    "pad",

    "pixel_shuffle",

    "pop",

    "prim_constant_chunk",

    "reflection_pad",

    "relu6",

    "remainder",

    "replication_pad",

    "round",

    "scatter",

    "select",

    "size",

    "sort",

    "split",

    "split_with_sizes",

    "squeeze",

    "stack",

    "topk",

    "unbind",

    "unique_dim",

    "unsqueeze",

    "vstack",

                                 

    "argmax",

    "argmin",

    "binary_cross_entropy_with_logits",

    "celu",

    "cross_entropy_loss",

    "dropout",

    "einsum",

    "ge",

    "le",

    "native_dropout",

    "nll_loss",

    "nll_loss2d",

    "nll_loss_nd",

    "outer",

    "pow",

    "tensordot",

    "unfold",

                                 

    "diagonal",

    "fake_quantize_per_channel_affine",

    "fake_quantize_per_tensor_affine",

    "frobenius_norm",

    "log_softmax",

    "nonzero_numpy",

    "quantized_conv1d",

    "quantized_conv1d_relu",

    "quantized_conv2d",

    "quantized_conv2d_relu",

    "quantized_conv3d",

    "quantized_conv3d_relu",

    "quantized_conv_transpose1d",

    "quantized_conv_transpose2d",

    "quantized_conv_transpose3d",

    "quantized_linear",

    "quantized_linear_relu",

    "repeat_interleave",

    "softmax",

    "split",

    "split_with_sizes",

    "tensor_split",

    "tile",

    "unbind",

    "unflatten",

    "unsafe_chunk",

    "unsafe_split",

    "unsafe_split_with_sizes",

    "where",

                                 

    "batch_norm",

    "hardswish",

    "quantized_hardswish",

    "reshape",

    "scaled_dot_product_attention",

    "tril",

    "triu",

                                 

    "aten__is_",

    "aten__isnot_",

    "bernoulli",

    "prim_unchecked_cast",

                                 

    "grid_sampler",

    "scatter_add",

    "scatter_reduce",

                                 

    "layer_norm",

    "stft",

                                 

    "col2im",

                                

    "max",

    "min",

                                

    "addmm",

    "bmm",

    "empty",

    "empty_like",

    "flatten",

    "full",

    "full_like",

    "gt",

    "lt",

    "matmul",

    "mm",

    "ones",

    "ones_like",

    "prelu",

    "repeat",

    "zeros",

    "zeros_like",

                                

    "abs",

    "acos",

    "adaptive_avg_pool1d",

    "adaptive_avg_pool2d",

    "adaptive_avg_pool3d",

    "adaptive_max_pool1d",

    "adaptive_max_pool2d",

    "adaptive_max_pool3d",

    "add",

    "addcmul",

    "addmm",

    "alias",

    "amax",

    "amin",

    "aminmax",

    "arange",

    "argmax",

    "argmin",

    "as_strided",

    "as_tensor",

    "asin",

    "atan",

    "atan2",

    "avg_pool1d",

    "avg_pool2d",

    "avg_pool3d",

    "baddbmm",

    "batch_norm",

    "bernoulli",

    "bitwise_not",

    "bitwise_or",

    "bmm",

    "broadcast_tensors",

    "broadcast_to",

    "bucketize",

    "cat",

    "cdist",

    "ceil",

    "clamp",

    "clamp_max",

    "clamp_min",

    "clone",

    "constant_pad_nd",

    "contiguous",

    "conv1d",

    "conv2d",

    "conv3d",

    "conv_tbc",

    "conv_transpose1d",

    "conv_transpose2d",

    "conv_transpose3d",

    "convert_element_type",

    "convolution",

    "cos",

    "cosine_similarity",

    "cross",

    "cumsum",

    "detach",

    "dim",

    "div",

    "dot",

    "dropout",

    "elu",

    "embedding",

    "embedding_bag",

    "empty",

    "empty_like",

    "eq",

    "erf",

    "exp",

    "expand",

    "expand_as",

    "eye",

    "fill",

    "flatten",

    "floor",

    "floor_divide",

    "floordiv",

    "frobenius_norm",

    "full",

    "full_like",

    "gather",

    "ge",

    "gelu",

    "get_pool_ceil_padding",

    "glu",

    "group_norm",

    "gru",

    "gt",

    "hann_window",

    "hardshrink",

    "hardsigmoid",

    "hardswish",

    "hardtanh",

    "index",

    "index_add",

    "index_copy",

    "index_fill",

    "index_put",

    "index_select",

    "instance_norm",

    "is_floating_point",

    "is_pinned",

    "isnan",

    "item",

    "kl_div",

    "layer_norm",

    "le",

    "leaky_relu",

    "lerp",

    "lift",

    "linalg_cross",

    "linalg_matrix_norm",

    "linalg_norm",

    "linalg_vector_norm",

    "linear",

    "linspace",

    "log",

    "log10",

    "log1p",

    "log2",

    "log_sigmoid",

    "log_softmax",

    "logical_and",

    "logical_not",

    "logical_or",

    "logical_xor",

    "logit",

    "logsumexp",

    "lstm",

    "lstm_cell",

    "lt",

    "masked_fill",

    "masked_fill_",

    "matmul",

    "max",

    "max_pool1d",

    "max_pool1d_with_indices",

    "max_pool2d",

    "max_pool2d_with_indices",

    "max_pool3d",

    "max_pool3d_with_indices",

    "maximum",

    "meshgrid",

    "min",

    "minimum",

    "mish",

    "mm",

    "movedim",

    "mse_loss",

    "mul",

    "multinomial",

    "mv",

    "narrow",

    "native_layer_norm",

    "ne",

    "neg",

    "new_empty",

    "new_full",

    "new_ones",

    "new_zeros",

    "nonzero",

    "nonzero_numpy",

    "noop_complex_operators",

    "norm",

    "numel",

    "numpy_T",

    "one_hot",

    "ones",

    "ones_like",

    "onnx_placeholder",

    "overload_by_arg_count",

    "pad",

    "pairwise_distance",

    "permute",

    "pixel_shuffle",

    "pixel_unshuffle",

    "pow",

    "prelu",

    "prim_constant",

    "prim_constant_chunk",

    "prim_constant_split",

    "prim_data",

    "prim_device",

    "prim_dtype",

    "prim_if",

    "prim_layout",

    "prim_list_construct",

    "prim_list_unpack",

    "prim_loop",

    "prim_max",

    "prim_min",

    "prim_shape",

    "prim_tolist",

    "prim_tuple_construct",

    "prim_type",

    "prim_unchecked_cast",

    "prim_uninitialized",

    "rand",

    "rand_like",

    "randint",

    "randint_like",

    "randn",

    "randn_like",

    "reciprocal",

    "reflection_pad",

    "relu",

    "relu6",

    "remainder",

    "repeat",

    "repeat_interleave",

    "replication_pad",

    "reshape",

    "reshape_as",

    "rnn_relu",

    "rnn_tanh",

    "roll",

    "rrelu",

    "rsqrt",

    "rsub",

    "scalar_tensor",

    "scatter",

    "scatter_add",

    "select",

    "selu",

    "sigmoid",

    "sign",

    "silu",

    "sin",

    "size",

    "slice",

    "softmax",

    "softplus",

    "softshrink",

    "sort",

    "split",

    "split_with_sizes",

    "sqrt",

    "square",

    "squeeze",

    "stack",

    "std",

    "std_mean",

    "sub",

    "t",

    "take",

    "tan",

    "tanh",

    "tanhshrink",

    "tensor",

    "threshold",

    "to",

    "topk",

    "transpose",

    "true_divide",

    "type_as",

    "unbind",

    "unfold",

    "unsafe_chunk",

    "unsafe_split",

    "unsafe_split_with_sizes",

    "unsqueeze",

    "unsupported_complex_operators",

    "unused",

    "upsample_bilinear2d",

    "upsample_linear1d",

    "upsample_nearest1d",

    "upsample_nearest2d",

    "upsample_nearest3d",

    "upsample_trilinear3d",

    "var",

    "var_mean",

    "view",

    "view_as",

    "where",

    "wrap_logical_op_with_cast_to",

    "wrap_logical_op_with_negation",

    "zero",

    "zeros",

    "zeros_like",

                      

    "disable_apex_o2_state_dict_hook",

    "export",

    "export_to_pretty_string",

    "exporter_context",

    "is_in_onnx_export",

    "model_signature",

    "register_custom_op_symbolic",

    "select_model_mode_for_export",

    "setup_onnx_logging",

    "unconvertible_ops",

    "unpack_quantized_tensor",

    "warn_on_static_input_change",

                             

    "check_export_model_diff",

    "verify",

    "verify_aten_graph",

                           

    "register_optimizer_step_post_hook",

    "register_optimizer_step_pre_hook",

                     

    "enable_reentrant_dispatch",

                                                            

    "find_first_use_of_broken_modules",

                                           

    "is_from_package",

                                              

    "trace_dependencies",

                        

    "range",

                             

    "schedule",

    "supported_activities",

    "tensorboard_trace_handler",

                        

    "pytree_register_structseq",

                         

    "check_module_version_greater_or_equal",

    "default_restore_location",

    "load",

    "location_tag",

    "mkdtemp",

    "normalize_storage_type",

    "save",

    "storage_to_tensor_type",

    "validate_cuda_device",

    "validate_hpu_device",

                                  

    "bartlett",

    "blackman",

    "cosine",

    "exponential",

    "gaussian",

    "general_cosine",

    "general_hamming",

    "hamming",

    "hann",

    "kaiser",

    "nuttall",

                                  

    "to_sparse_semi_structured",

                                      

    "generate_methods_for_privateuse1_backend",

    "rename_privateuse1_backend",

                                                 

    "assert_dicts_equal",

                                               

    "power_range",

                                        

    "ordered_unique",

    "select_unit",

    "set_torch_threads",

    "trim_sigfig",

    "unit_to_english",

                                         

    "optional_min",

                                         

    "bench_all",

    "bench_loop",

    "benchmark_compile",

                                         

    "compile_callgrind_template",

    "compile_timeit_template",

    "get_compat_bindings",

                                        

    "dtype_size",

    "prod",

                                       

    "timer",

                                                                  

    "wrapper_singleton",

                                

    "augment_many_model_functions_with_bundled_inputs",

    "augment_model_with_bundled_inputs",

    "bundle_inputs",

    "bundle_large_tensor",

    "bundle_randn",

                            

    "check_backward_validity",

    "detach_variable",

    "get_device_states",

    "noop_context_fn",

    "set_checkpoint_early_stop",

    "set_device_states",

                             

    "check_release_file",

    "get_cachingallocator_config",

    "get_clang_version",

    "get_cmake_version",

    "get_conda_packages",

    "get_cpu_info",

    "get_cuda_module_loading_config",

    "get_cudnn_version",

    "get_env_info",

    "get_gcc_version",

    "get_gpu_info",

    "get_libc_version",

    "get_lsb_version",

    "get_mac_version",

    "get_nvidia_driver_version",

    "get_nvidia_smi",

    "get_os",

    "get_pip_packages",

    "get_platform",

    "get_pretty_env_info",

    "get_python_platform",

    "get_running_cuda_version",

    "get_windows_version",

    "is_xnnpack_available",

    "pretty_str",

                               

    "get_cpp_backtrace",

                               

    "check_compiler_is_gcc",

    "check_compiler_ok_for_platform",

    "get_cxx_compiler",

    "get_default_build_root",

    "library_paths",

    "remove_extension_h_precompiler_headers",

                                             

    "worker_init_fn",

                                                            

    "concat",

    "create_dataframe",

    "get_columns",

    "get_df_wrapper",

    "get_item",

    "get_len",

    "is_column",

    "is_dataframe",

    "iterate",

    "set_df_wrapper",

                                                     

    "disable_capture",

    "get_val",

                                        

    "extract_class_name",

    "extract_method_name",

    "find_file_paths",

    "gen_from_template",

    "get_method_definitions",

    "materialize_lines",

    "parse_datapipe_file",

    "parse_datapipe_files",

    "process_signature",

    "split_outside_bracket",

                                             

    "default_fn",

                                             

    "get_file_binaries_from_pathnames",

    "get_file_pathnames_from_root",

    "match_masks",

    "validate_input_col",

    "validate_pathname_binary_tuple",

                                              

    "audiohandler",

    "basichandlers",

    "extension_extract_fn",

    "handle_extension",

    "imagehandler",

    "mathandler",

    "videohandler",

                              

    "random_split",

                            

    "traverse",

    "traverse_dps",

                                     

    "apply_random_seed",

    "apply_sharding",

    "apply_shuffle_seed",

    "apply_shuffle_settings",

    "get_all_graph_pipes",

                              

    "addmm_flop",

    "baddbmm_flop",

    "bmm_flop",

    "conv_backward_flop",

    "conv_flop",

    "conv_flop_count",

    "convert_num_with_suffix",

    "get_shape",

    "get_suffix_str",

    "mm_flop",

    "normalize_tuple",

    "register_flop_formula",

    "sdpa_backward_flop",

    "sdpa_backward_flop_count",

    "sdpa_flop",

    "sdpa_flop_count",

    "shape_wrapper",

    "transpose_shape",

                                      

    "add_dim3",

    "compute_stats",

    "extract_arguments",

    "file_add_header",

    "file_specific_replacement",

    "find_bracket_group",

    "find_closure_group",

    "find_parentheses_group",

    "fix_static_global_kernels",

    "get_hip_file_path",

    "hip_header_magic",

    "hipify",

    "is_caffe2_gpu_file",

    "is_cusparse_file",

    "is_out_of_place",

    "is_pytorch_file",

    "is_special_file",

    "match_extensions",

    "matched_files_iter",

    "openf",

    "preprocess_file_and_save_result",

    "preprocessor",

    "processKernelLaunches",

    "replace_extern_shared",

    "replace_math_functions",

    "str2bool",

                       

    "unserializable_hook",

    "warn_if_has_hooks",

                                 

    "extract_ir",

    "load_graph_and_inputs",

    "make_tensor_from_type",

    "no_fuser",

    "time_cpu",

    "time_cuda",

                        

    "to_mkldnn",

                                  

    "generate_mobile_module_lints",

                                     

    "audio",

    "compute_curve",

    "custom_scalars",

    "draw_boxes",

    "half_to_int",

    "histogram",

    "histogram_raw",

    "hparams",

    "image",

    "image_boxes",

    "int_to_half",

    "make_histogram",

    "make_image",

    "make_video",

    "mesh",

    "pr_curve",

    "pr_curve_raw",

    "scalar",

    "tensor_proto",

    "text",

    "video",

                                      

    "format_time",

]



coverage_ignore_classes = [

           

    "FatalError",

    "QUInt2x4Storage",

    "Size",

    "Storage",

    "Stream",

    "Tensor",

    "finfo",

    "iinfo",

    "qscheme",

    "AggregationType",

    "AliasDb",

    "AnyType",

    "Argument",

    "ArgumentSpec",

    "AwaitType",

    "BenchmarkConfig",

    "BenchmarkExecutionStats",

    "Block",

    "BoolType",

    "BufferDict",

    "CallStack",

    "Capsule",

    "ClassType",

    "Code",

    "CompleteArgumentSpec",

    "ComplexType",

    "ConcreteModuleType",

    "ConcreteModuleTypeBuilder",

    "DeepCopyMemoTable",

    "DeserializationStorageContext",

    "DeviceObjType",

    "DictType",

    "DispatchKey",

    "DispatchKeySet",

    "EnumType",

    "ExcludeDispatchKeyGuard",

    "ExecutionPlan",

    "FileCheck",

    "FloatType",

    "FunctionSchema",

    "Gradient",

    "Graph",

    "GraphExecutorState",

    "IODescriptor",

    "InferredType",

    "IntType",

    "InterfaceType",

    "ListType",

    "LockingLogger",

    "MobileOptimizerType",

    "ModuleDict",

    "Node",

    "NoneType",

    "NoopLogger",

    "NumberType",

    "OperatorInfo",

    "OptionalType",

    "ParameterDict",

    "PyObjectType",

    "PyTorchFileReader",

    "PyTorchFileWriter",

    "RRefType",

    "ScriptClass",

    "ScriptClassFunction",

    "ScriptDict",

    "ScriptDictIterator",

    "ScriptDictKeyIterator",

    "ScriptList",

    "ScriptListIterator",

    "ScriptMethod",

    "ScriptModule",

    "ScriptModuleSerializer",

    "ScriptObject",

    "ScriptObjectProperty",

    "SerializationStorageContext",

    "StaticModule",

    "StringType",

    "SymIntType",

    "SymBoolType",

    "ThroughputBenchmark",

    "TracingState",

    "TupleType",

    "Type",

    "UnionType",

    "Use",

    "Value",

                

    "BFloat16Storage",

    "BFloat16Tensor",

    "BoolStorage",

    "BoolTensor",

    "ByteStorage",

    "ByteTensor",

    "CharStorage",

    "CharTensor",

    "ComplexDoubleStorage",

    "ComplexFloatStorage",

    "CudaError",

    "DeferredCudaCallError",

    "DoubleStorage",

    "DoubleTensor",

    "FloatStorage",

    "FloatTensor",

    "HalfStorage",

    "HalfTensor",

    "IntStorage",

    "IntTensor",

    "LongStorage",

    "LongTensor",

    "ShortStorage",

    "ShortTensor",

    "cudaStatus",

                           

    "Access",

    "AccessType",

    "Await",

    "CUDASanitizer",

    "CUDASanitizerDispatchMode",

    "CUDASanitizerErrors",

    "EventHandler",

    "SynchronizationError",

    "UnsynchronizedAccessError",

                       

    "MemPool",

                                                      

    "ChildFailedError",

    "ProcessFailure",

                                     

    "cat",

    "greater_than",

    "greater_than_eq",

    "half_open_interval",

    "independent",

    "integer_interval",

    "interval",

    "less_than",

    "multinomial",

    "stack",

                                    

    "AffineTransform",

    "CatTransform",

    "ComposeTransform",

    "CorrCholeskyTransform",

    "CumulativeDistributionTransform",

    "ExpTransform",

    "IndependentTransform",

    "PowerTransform",

    "ReshapeTransform",

    "SigmoidTransform",

    "SoftmaxTransform",

    "SoftplusTransform",

    "StackTransform",

    "StickBreakingTransform",

    "TanhTransform",

    "Transform",

               

    "CompilationUnit",

    "Error",

    "Future",

    "ScriptFunction",

                

    "CheckerError",

    "ExportTypes",

                    

    "ContextProp",

    "PropModule",

                         

    "cuBLASModule",

    "cuFFTPlanCache",

    "cuFFTPlanCacheAttrContextProp",

    "cuFFTPlanCacheManager",

                                                 

    "DDPCommHookType",

                      

    "LiteScriptModule",

                                   

    "DeQuantize",

    "Quantize",

                            

    "Warning",

                                         

    "ConvAdd2d",

    "ConvAddReLU2d",

    "LinearBn1d",

    "LinearLeakyReLU",

    "LinearTanh",

                                                  

    "ConvBnReLU1d",

    "ConvBnReLU2d",

    "ConvBnReLU3d",

    "ConvReLU1d",

    "ConvReLU2d",

    "ConvReLU3d",

                                                    

    "LinearBn1d",

                                                   

    "LinearReLU",

                                                                 

    "LinearReLU",

                                                     

    "BNReLU2d",

    "BNReLU3d",

                                                      

    "ConvAdd2d",

    "ConvAddReLU2d",

                                                       

    "ConvReLU1d",

    "ConvReLU2d",

    "ConvReLU3d",

                                                         

    "LinearLeakyReLU",

    "LinearReLU",

    "LinearTanh",

                                  

    "Conv1d",

    "Conv2d",

    "Conv3d",

                                           

    "Embedding",

    "EmbeddingBag",

                                    

    "Linear",

                                                

    "MultiheadAttention",

                                         

    "LSTM",

    "LSTMCell",

                                                

    "Conv1d",

    "Conv2d",

    "Conv3d",

    "ConvTranspose1d",

    "ConvTranspose2d",

    "ConvTranspose3d",

                                                  

    "Linear",

                                               

    "GRU",

    "GRUCell",

    "LSTM",

    "LSTMCell",

    "PackedParameter",

    "RNNBase",

    "RNNCell",

    "RNNCellBase",

                                              

    "ELU",

    "Hardswish",

    "LeakyReLU",

    "MultiheadAttention",

    "PReLU",

    "ReLU6",

    "Sigmoid",

    "Softmax",

                                             

    "BatchNorm2d",

    "BatchNorm3d",

                                        

    "Conv1d",

    "Conv2d",

    "Conv3d",

    "ConvTranspose1d",

    "ConvTranspose2d",

    "ConvTranspose3d",

                                           

    "Dropout",

                                                 

    "Embedding",

    "EmbeddingBag",

    "EmbeddingPackedParams",

                                                      

    "FXFloatFunctional",

    "FloatFunctional",

    "QFunctional",

                                          

    "Linear",

    "LinearPackedParams",

                                                 

    "GroupNorm",

    "InstanceNorm1d",

    "InstanceNorm2d",

    "InstanceNorm3d",

    "LayerNorm",

                                       

    "LSTM",

                                         

    "WeightedQuantizedModule",

                                                  

    "Conv1d",

    "Conv2d",

    "Conv3d",

    "ConvTranspose1d",

    "ConvTranspose2d",

    "ConvTranspose3d",

                                                    

    "Linear",

                                                 

    "GRU",

    "GRUCell",

    "LSTM",

    "LSTMCell",

    "RNNBase",

    "RNNCell",

    "RNNCellBase",

                                                    

    "Embedding",

    "EmbeddingBag",

                                                   

    "ReferenceQuantizedModule",

                                                 

    "Linear",

                                         

    "Linear",

    "LinearPackedParams",

                                        

    "LinearBlockSparsePattern",

                                  

    "SubgraphTypeRelationship",

                                    

    "OutputProp",

                             

    "NSSingleResultValuesType",

    "NSSubgraph",

                                          

    "QConfigMultiMapping",

                                               

    "BaseScheduler",

                                                

    "CubicSL",

                                                 

    "LambdaSL",

                                                 

    "BaseSparsifier",

                                                            

    "NearlyDiagonalSparsifier",

                                       

    "FakeSparsity",

                                                        

    "WeightNormSparsifier",

                                                         

    "BackendConfig",

    "BackendPatternConfig",

    "DTypeConfig",

                                         

    "FakeQuantize",

    "FakeQuantizeBase",

    "FixedQParamsFakeQuantize",

    "FusedMovingAvgObsFakeQuantize",

                                           

    "DefaultFuseHandler",

    "FuseHandler",

                                           

    "FusedGraphModule",

    "ObservedGraphModule",

    "ObservedStandaloneGraphModule",

                                               

    "BatchNormQuantizeHandler",

    "BinaryOpQuantizeHandler",

    "CatQuantizeHandler",

    "ConvReluQuantizeHandler",

    "CopyNodeQuantizeHandler",

    "CustomModuleQuantizeHandler",

    "DefaultNodeQuantizeHandler",

    "EmbeddingQuantizeHandler",

    "FixedQParamsOpQuantizeHandler",

    "GeneralTensorShapeOpQuantizeHandler",

    "LinearReLUQuantizeHandler",

    "RNNDynamicQuantizeHandler",

    "StandaloneModuleQuantizeHandler",

                                     

    "QuantizationTracer",

    "ScopeContextManager",

                                    

    "ObservedGraphModuleAttrs",

                                    

    "FixedQParamsObserver",

    "HistogramObserver",

    "MinMaxObserver",

    "MovingAverageMinMaxObserver",

    "MovingAveragePerChannelMinMaxObserver",

    "NoopObserver",

    "ObserverBase",

    "PerChannelMinMaxObserver",

    "PlaceholderObserver",

    "RecordingObserver",

    "ReuseInputObserver",

    "UniformQuantizationObserverBase",

    "default_debug_observer",

    "default_placeholder_observer",

    "default_reuse_input_observer",

                                                  

    "DuplicateDQPass",

                                                   

    "PortNodeMetaForQDQ",

                                   

    "QConfigDynamic",

                                      

    "QuantType",

                                                          

    "ComposableQuantizer",

                                                         

    "EmbeddingQuantizer",

                                               

    "DerivedQuantizationSpec",

    "FixedQParamsQuantizationSpec",

    "QuantizationAnnotation",

    "QuantizationSpec",

    "QuantizationSpecBase",

    "SharedQuantizationSpec",

                                                            

    "X86InductorQuantizer",

                                                            

    "XPUInductorQuantizer",

                                                       

    "XNNPACKQuantizer",

                                                             

    "OperatorConfig",

    "QuantizationConfig",

                                 

    "DeQuantStub",

    "QuantStub",

    "QuantWrapper",

                                 

    "MatchAllNode",

                              

    "Unserializable",

                           

    "GradScaler",

    "OptState",

                       

    "CUDAGraph",

                        

    "Event",

                                                                    

    "PostLocalSGDState",

                                                               

    "PowerSGDState",

                                       

    "Join",

    "JoinHook",

    "Joinable",

                                                            

    "ModelAverager",

    "PeriodicModelAverager",

                                                                              

    "HierarchicalModelAverager",

                                     

    "check_env",

    "env",

                                      

    "CheckpointException",

                                                  

    "DefaultLoadPlanner",

    "DefaultSavePlanner",

                                             

    "FileSystemReader",

    "FileSystemWriter",

                                             

    "HuggingFaceStorageReader",

    "HuggingFaceStorageWriter",

                                           

    "BytesStorageMetadata",

    "ChunkStorageMetadata",

    "Metadata",

    "MetadataIndex",

                                          

    "LoadItemType",

    "LoadPlanner",

    "SavePlanner",

    "WriteItemType",

                                             

    "DistributedStateDictOptions",

                                          

    "WriteResult",

                                        

    "SyncPayload",

                                        

    "AllToAllOptions",

    "AllreduceCoalescedOptions",

    "AllreduceOptions",

    "Backend",

    "BackendConfig",

    "BarrierOptions",

    "BroadcastOptions",

    "DebugLevel",

    "GatherOptions",

    "GroupMember",

    "ProcessGroup",

    "ProcessGroupGloo",

    "ProcessGroupNCCL",

    "ReduceOptions",

    "ReduceScatterOptions",

    "ScatterOptions",

    "Work",

    "group",

                                                

    "ElasticAgent",

    "RunResult",

    "SimpleElasticAgent",

    "WorkerSpec",

                                          

    "Event",

    "RdzvEvent",

                                           

    "ConsoleMetricHandler",

    "MetricData",

    "MetricHandler",

    "MetricStream",

    "MetricsConfig",

    "NullMetricHandler",

                                                   

    "MultiprocessContext",

    "PContext",

    "RunProcsResult",

    "SignalException",

    "Std",

    "SubprocessContext",

    "SubprocessHandler",

                                                        

    "TailLog",

                                              

    "RendezvousHandler",

    "RendezvousHandlerRegistry",

    "RendezvousParameters",

                                                             

    "DynamicRendezvousHandler",

    "RendezvousSettings",

                                                          

    "EtcdRendezvous",

    "EtcdRendezvousHandler",

    "EtcdRendezvousRetryImmediately",

    "EtcdRendezvousRetryableFailure",

                                                      

    "EtcdServer",

                                                                

    "StaticTCPRendezvous",

                                         

    "RequestQueue",

    "TimerClient",

    "TimerServer",

                                                            

    "FileTimerClient",

    "FileTimerRequest",

    "FileTimerServer",

                                                 

    "LocalTimerClient",

    "LocalTimerServer",

    "MultiprocessingRequestQueue",

                                         

    "macros",

                                                           

    "CyclingIterator",

                                                                      

    "ElasticDistributedSampler",

                                

    "StateDictType",

                                                        

    "FullyShardedDataParallel",

    "OptimStateKeyType",

                                                

    "ShardedGradScaler",

                                 

    "CustomPolicy",

    "ModuleWrapPolicy",

                                    

    "LaunchConfig",

    "elastic_launch",

                                       

    "DistributedOptimizer",

                                                     

    "PostLocalSGDOptimizer",

                                                       

    "ZeroRedundancyOptimizer",

                               

    "AllGatherStates",

    "RRef",

                                            

    "BackendValue",

                                    

    "PythonUDF",

    "RPCExecMode",

    "RemoteException",

                                      

    "RRefProxy",

                                            

    "DTensorExtensions",

                                             

    "ParallelStyle",

                                         

    "LogisticNormal",

                                             

    "OneHotCategoricalStraightThrough",

                                             

    "ExpRelaxedCategorical",

                               

    "lazy_property",

                            

    "UnflattenedModule",

                                   

    "ConstantArgument",

    "ExportedProgram",

                                                   

    "DAG",

    "DAGNode",

    "PartitionResult",

    "Partitioner",

                                      

    "FoldedGraphModule",

                                                     

    "Refine",

                                       

    "MetaAttribute",

    "MetaDeviceAttribute",

    "MetaProxy",

    "MetaTracer",

                                                            

    "ApplyBroadcasting",

    "BVar",

    "BinConstraintD",

    "BinConstraintT",

    "BinaryConstraint",

    "CalcConv",

    "CalcMaxPool",

    "CalcProduct",

    "CanReshape",

    "Conj",

    "Constraint",

    "DGreatestUpperBound",

    "DVar",

    "Disj",

    "F",

    "GetItem",

    "GetItemTensor",

    "IndexSelect",

    "Prod",

    "T",

    "TGreatestUpperBound",

    "TVar",

    "Transpose",

                                                                      

    "ConstraintGenerator",

                                     

    "NormalizeArgs",

    "NormalizeOperators",

                                        

    "MklSubgraph",

    "UnionFind",

                                             

    "Device",

    "Partition",

    "PartitionLatency",

    "PartitionMode",

    "PartitionerConfig",

                                        

    "DecompositionInterpreter",

    "PreDispatchTorchFunctionMode",

    "ProxySymDispatchMode",

    "ProxyTorchDispatchMode",

    "PythonKeyTracer",

                                     

    "FakeTensorMeta",

    "NotEqualError",

    "ShapeEnvEvent",

                                            

    "Equality",

                                    

    "AST_Rewriter",

    "RewritingTracer",

                                                  

    "AnnotateTypesWithSchema",

                                    

    "SymNode",

                                           

    "Constraint",

    "ConstraintViolationError",

    "DynamicDimConstraintPrinter",

    "GuardOnDataDependentSymNode",

    "PendingUnbackedSymbolNotFound",

    "LoggingShapeGuardPrinter",

    "SymExprPrinter",

    "RelaxedUnspecConstraint",

    "RuntimeAssert",

    "ShapeGuardPrinter",

    "ShapeGuardPythonPrinter",

    "SymDispatchMode",

    "SymbolicContext",

                                             

    "Dispatcher",

    "VarDispatcher",

                                                                 

    "AmbiguityWarning",

                                                                   

    "Dispatcher",

    "MDNotImplementedError",

    "MethodDispatcher",

                                                                 

    "Variadic",

    "VariadicSignatureMeta",

    "VariadicSignatureType",

                                                

    "Var",

                                     

    "BisectValidationException",

    "PopulateValidator",

    "SympyToZ3",

    "ValidationException",

                    

    "PythonCode",

                                    

    "immutable_dict",

    "immutable_list",

                          

    "Interpreter",

                               

    "ArgsKwargsPair",

                                         

    "CudaGraphsSupport",

                                             

    "CSEPass",

                                      

    "FakeTensorProp",

                                  

    "FxGraphDrawer",

                                        

    "size_bytes",

                                       

    "CapabilityBasedPartitioner",

    "Partition",

                                     

    "PassBase",

    "PassResult",

                                        

    "PassManager",

                                  

    "FxNetMinimizerBadModuleError",

    "FxNetMinimizerResultMismatchError",

    "FxNetMinimizerRunFuncError",

                                      

    "OpSupports",

    "OperatorSupport",

    "OperatorSupportBase",

                                  

    "PassManager",

                                

    "ShapeProp",

                                  

    "Partition",

                                 

    "Component",

                                   

    "FxNetAccNodesFinder",

    "FxNetSplitterInternalError",

    "SplitResult",

    "Subgraph",

                                             

    "TestPassManager",

                                  

    "FxNetAccFusionsFinder",

                                  

    "HolderModule",

                                         

    "InternalMatch",

    "SubgraphMatcher",

                                                

    "SourcePartition",

                    

    "Attribute",

    "ParameterProxy",

    "Proxy",

    "Scope",

    "ScopeContextManager",

    "TraceError",

    "TracerBase",

                                

    "Match",

    "ReplacedPatterns",

                           

    "EvalEnv",

    "Module",

                        

    "Builder",

    "ExprBuilder",

    "FrontendError",

    "FrontendTypeError",

    "NotSupportedError",

    "StmtBuilder",

    "UnsupportedNodeError",

    "WithItemBuilder",

                                    

    "MaskedTensor",

                                

    "Pool",

                                 

    "ConnectionWrapper",

    "Queue",

    "SimpleQueue",

                                      

    "SharedCache",

                                 

    "ProcessContext",

    "ProcessException",

    "ProcessExitedException",

    "ProcessRaisedException",

    "SpawnContext",

                  

    "ModuleWrapper",

    "OrderedDictWrapper",

                                

    "Container",              

                             

    "NonDynamicallyQuantizableLinear",

                             

                                           

                                                                      

    "Module",

                           

    "NLLLoss2d",              

                                    

    "CrossMapLRN2d",

                                     

    "DataParallel",

                                   

    "DistributedDataParallel",

                        

    "UninitializedTensorMixin",

                                

    "ParametrizationList",

                          

    "CustomFromMask",

    "Identity",

    "L1Unstructured",

    "RandomUnstructured",

                        

    "PackedSequence",

    "PackedSequence_",

                                  

    "SpectralNorm",

    "SpectralNormLoadStateDictPreHook",

    "SpectralNormStateDictHook",

                                

    "WeightNorm",

                       

    "OnnxExporterError",

    "OnnxExporterWarning",

    "SymbolicValueError",

    "UnsupportedOperatorError",

                             

    "OnnxBackend",

    "OnnxTestCaseRepro",

                           

    "Optimizer",

                     

    "BaseTorchFunctionMode",

    "TorchFunctionMode",

                                                 

    "Directory",

                              

    "GlobGroup",

                            

    "Importer",

    "ObjMismatchError",

    "ObjNotFoundError",

    "OrderedImporter",

                                    

    "PackageExporter",

    "PackagingErrorReason",

                                    

    "PackageImporter",

                             

    "ExecutionTraceObserver",

    "profile",

                        

    "aminmax",

    "aminmax_out",

    "cummax",

    "cummax_out",

    "cummin",

    "cummin_out",

    "frexp",

    "frexp_out",

    "geqrf",

    "geqrf_out",

    "histogram",

    "histogram_out",

    "histogramdd",

    "kthvalue",

    "kthvalue_out",

    "linalg_cholesky_ex",

    "linalg_cholesky_ex_out",

    "linalg_eig",

    "linalg_eig_out",

    "linalg_eigh",

    "linalg_eigh_out",

    "linalg_inv_ex",

    "linalg_inv_ex_out",

    "linalg_ldl_factor",

    "linalg_ldl_factor_ex",

    "linalg_ldl_factor_ex_out",

    "linalg_ldl_factor_out",

    "linalg_lstsq",

    "linalg_lstsq_out",

    "linalg_lu",

    "linalg_lu_factor",

    "linalg_lu_factor_ex",

    "linalg_lu_factor_ex_out",

    "linalg_lu_factor_out",

    "linalg_lu_out",

    "linalg_qr",

    "linalg_qr_out",

    "linalg_slogdet",

    "linalg_slogdet_out",

    "linalg_solve_ex",

    "linalg_solve_ex_out",

    "linalg_svd",

    "linalg_svd_out",

    "lu_unpack",

    "lu_unpack_out",

    "max",

    "max_out",

    "median",

    "median_out",

    "min",

    "min_out",

    "mode",

    "mode_out",

    "nanmedian",

    "nanmedian_out",

    "qr",

    "qr_out",

    "slogdet",

    "slogdet_out",

    "sort",

    "sort_out",

    "svd",

    "svd_out",

    "topk",

    "topk_out",

    "triangular_solve",

    "triangular_solve_out",

                         

    "LoadEndianness",

    "SourceChangeWarning",

                                  

    "SparseSemiStructuredTensor",

                   

    "UntypedStorage",

                         

    "TorchVersion",

                 

    "SymInt",

                                            

    "FauxTorch",

                                                           

    "Benchmark",

                                             

    "BinaryOpFuzzer",

                                                    

    "BinaryOpSparseFuzzer",

                                                   

    "UnaryOpSparseFuzzer",

                                               

    "SpectralOpFuzzer",

                                            

    "UnaryOpFuzzer",

                                        

    "Measurement",

    "TaskSpec",

                                         

    "Colorize",

    "Compare",

    "Table",

                                        

    "FuzzedParameter",

    "FuzzedTensor",

    "Fuzzer",

    "ParameterAlias",

                                               

    "FuzzedSparseTensor",

                                       

    "CPPTimer",

    "Language",

    "Timer",

                                                                  

    "CallgrindStats",

    "CopyIfCallgrind",

    "FunctionCount",

    "FunctionCounts",

    "GlobalsBridge",

    "Serialization",

                                

    "InflatableArg",

                            

    "CheckpointError",

    "CheckpointFunction",

    "DefaultDeviceType",

                             

    "SystemEnv",

                               

    "BuildExtension",

                                 

    "DataLoader",

                                                            

    "PandasWrapper",

    "default_wrapper",

                                                     

    "Capture",

    "CaptureA",

    "CaptureAdd",

    "CaptureCall",

    "CaptureControl",

    "CaptureDataFrame",

    "CaptureDataFrameWithDataPipeOps",

    "CaptureF",

    "CaptureGetAttr",

    "CaptureGetItem",

    "CaptureInitial",

    "CaptureLikeMock",

    "CaptureMul",

    "CaptureSetItem",

    "CaptureSub",

    "CaptureVariable",

    "CaptureVariableAssign",

    "DataFrameTracedOps",

    "DataFrameTracer",

                                                    

    "ConcatDataFramesPipe",

    "DataFramesAsTuplesPipe",

    "ExampleAggregateAsDataFrames",

    "FilterDataFramesPipe",

    "PerRowDataFramesPipe",

    "ShuffleDataFramesPipe",

                                                     

    "DataChunkDF",

                                         

    "DFIterDataPipe",

    "DataChunk",

    "IterDataPipe",

    "MapDataPipe",

                                              

    "CollatorIterDataPipe",

    "MapperIterDataPipe",

                                                   

    "SamplerIterDataPipe",

    "ShufflerIterDataPipe",

                                               

    "ConcaterIterDataPipe",

    "DemultiplexerIterDataPipe",

    "ForkerIterDataPipe",

    "MultiplexerIterDataPipe",

    "ZipperIterDataPipe",

                                                

    "FileListerIterDataPipe",

                                                

    "FileOpenerIterDataPipe",

                                              

    "BatcherIterDataPipe",

    "GrouperIterDataPipe",

    "UnBatcherIterDataPipe",

                                                   

    "RoutedDecoderIterDataPipe",

                                               

    "FilterIterDataPipe",

                                              

    "SHARDING_PRIORITIES",

    "ShardingFilterIterDataPipe",

                                           

    "IterableWrapperIterDataPipe",

                                             

    "MapperMapDataPipe",

                                                  

    "ShufflerIterDataPipe",

                                              

    "ConcaterMapDataPipe",

    "ZipperMapDataPipe",

                                             

    "BatcherMapDataPipe",

                                          

    "SequenceWrapperMapDataPipe",

                                              

    "Decoder",

    "ImageHandler",

    "MatHandler",

                              

    "ConcatDataset",

                                  

    "DistributedSampler",

                        

    "DLDeviceType",

                            

    "FileBaton",

                              

    "FlopCounterMode",

                                      

    "CurrentState",

    "GeneratedFileCleaner",

    "HipifyResult",

    "InputError",

    "Trie",

    "bcolors",

                       

    "BackwardHook",

    "RemovableHandle",

                        

    "MkldnnBatchNorm",

    "MkldnnConv1d",

    "MkldnnConv2d",

    "MkldnnConv3d",

    "MkldnnLinear",

    "MkldnnPrelu",

                                  

    "LintCode",

                             

    "DumpUnpickler",

    "FakeClass",

    "FakeObject",

                                    

    "FileWriter",

    "SummaryWriter",

                                      

    "ExecutionStats",

                      

    "WeakIdKeyDictionary",

    "WeakIdRef",

    "WeakTensorKeyDictionary",

]



                                     

                                                      

 

                                 

source_suffix = ".rst"



                              

master_doc = "index"





                                                                

                                                              

                

def linkcode_resolve(domain, info):

    if domain != "py":

        return None

    if not info["module"]:

        return None



    try:

        module = __import__(info["module"], fromlist=[""])

        obj = module

        for part in info["fullname"].split("."):

            obj = getattr(obj, part)

                                             

        obj = inspect.unwrap(obj)

        fn = inspect.getsourcefile(obj)

        source, lineno = inspect.getsourcelines(obj)

    except Exception:

        return None



                                                  

    if RELEASE:

        version_parts = torch_version.split(

            "."

        )                                                                     

        patch_version = (

            version_parts[2].split("+")[0].split("a")[0]

        )                                                                  

        version_path = f"v{version_parts[0]}.{version_parts[1]}.{patch_version}"

    else:

        version_path = torch.version.git_version

    fn = os.path.relpath(fn, start=os.path.dirname(torch.__file__))

    return (

        f"https://github.com/pytorch/pytorch/blob/{version_path}/torch/{fn}#L{lineno}"

    )





                                                                          

                                    

 

                                                                       

                                                                   

language = "en"



                                                                      

                                                      

                                                                   

exclude_patterns = []



                                                              

pygments_style = "sphinx"



                                                                           

                               

autodoc_inherit_docstrings = False



                                    

autodoc_typehints = "description"



                                                                     

autodoc_typehints_description_target = "documented_params"



                               

                                                                         

                                                                               

                                                                            

                                                                               

                                                                              

                                                         

autodoc_type_aliases = {

    "_size_1_t": "int or tuple[int]",

    "_size_2_t": "int or tuple[int, int]",

    "_size_3_t": "int or tuple[int, int, int]",

    "_size_4_t": "int or tuple[int, int, int, int]",

    "_size_5_t": "int or tuple[int, int, int, int, int]",

    "_size_6_t": "int or tuple[int, int, int, int, int, int]",

    "_size_any_opt_t": "int or None or tuple",

    "_size_2_opt_t": "int or None or 2-tuple",

    "_size_3_opt_t": "int or None or 3-tuple",

    "_ratio_2_t": "float or tuple[float, float]",

    "_ratio_3_t": "float or tuple[float, float, float]",

    "_ratio_any_t": "float or tuple",

    "_tensor_list_t": "Tensor or tuple[Tensor]",

}



                                                                              

autodoc_docstring_signature = True



                               

 

                    

                                                                                           





                                                                           

 

                                                                           

                           

 

 

 





                                                                             

                                                                   

                



                                                                             

                                                                             

                                                                         



html_css_files = [

    "css/jit.css",

    "css/custom.css",

    "https://cdn.jsdelivr.net/npm/katex@0.10.0-beta/dist/katex.min.css",

]



html_js_files = ["js/runllm-widget.js"]



from sphinx.ext.coverage import CoverageBuilder





                                                                          

                                                                  

ignore_duplicated_modules = {

    "torch.nn.utils.weight_norm",

    "torch.nn.utils.spectral_norm",

    "torch.nn.parallel.data_parallel",

    "torch.ao.quantization.quantize",

}





def coverage_post_process(app, exception):

    if exception is not None:

        return



                                               

    if not isinstance(app.builder, CoverageBuilder):

        return



    if not torch.distributed.is_available():

        raise RuntimeError(

            "The coverage tool cannot run with a version "

            "of PyTorch that was built with USE_DISTRIBUTED=0 "

            "as this module's API changes."

        )



                                                                     

                                                              

                                                                 

    modules = app.env.domaindata["py"]["modules"]



                                                                   

                     

    missing = set()



    def is_not_internal(modname):

        split_name = modname.split(".")

        for name in split_name:

            if name[0] == "_":

                return False

        return True



                                                      

    if "torch" not in modules:

        missing.add("torch")



    for _, modname, ispkg in pkgutil.walk_packages(

        path=torch.__path__, prefix=torch.__name__ + "."

    ):

        if is_not_internal(modname):

            if modname not in modules and modname not in ignore_duplicated_modules:

                missing.add(modname)



    output = []



    if missing:

        mods = ", ".join(missing)

        output.append(

            f"\nYou added the following module(s) to the PyTorch namespace '{mods}' "

            "but they have no corresponding entry in a doc .rst file. You should "

            "either make sure that the .rst file that contains the module's documentation "

            "properly contains either '.. automodule:: mod_name' (if you do not want "

            "the paragraph added by the automodule, you can simply use '.. py:module:: mod_name') "

            " or make the module private (by appending an '_' at the beginning of its name)."

        )



                                                        

                                                               

    output_file = path.join(app.outdir, "python.txt")



    if output:

        with open(output_file, "a") as f:

            for o in output:

                f.write(o)





def process_docstring(app, what_, name, obj, options, lines):

    

    import re



    remove_directives = [

                                        

        re.compile(r"\s*>>>\s*#\s*x?doctest:\s*.*"),

        re.compile(r"\s*>>>\s*#\s*x?doc:\s*.*"),

    ]

    filtered_lines = [

        line for line in lines if not any(pat.match(line) for pat in remove_directives)

    ]

                              

    lines[:] = filtered_lines



                                                

    if lines and lines[-1].strip():

        lines.append("")





def setup(app):

    app.connect("build-finished", coverage_post_process)

    app.connect("autodoc-process-docstring", process_docstring)

    app.connect("html-page-context", hide_edit_button_for_pages)

    app.config.add_last_updated = True

    return {"version": "0.1", "parallel_read_safe": True}





def hide_edit_button_for_pages(app, pagename, templatename, context, doctree):

    if pagename.startswith("generated/"):

        context["theme_use_edit_page_button"] = False





                                                                          

                                               

                                                       

          

                                                           

                                                                            

                                                                      

                                                                         

                                                           



from sphinx.writers import html, html5





def replace(Klass):

    old_call = Klass.visit_reference



    def visit_reference(self, node):

        if "refuri" in node and "generated" in node.get("refuri"):

            ref = node.get("refuri")

            ref_anchor = ref.split("#")

            if len(ref_anchor) > 1:

                                                                      

                                                                             

                                                                               

                                          

                anchor = ref_anchor[1]

                txt = node.parent.astext()

                if txt == anchor or txt == anchor.split(".")[-1]:

                    self.body.append(f'<p id="{ref_anchor[1]}"/>')

        return old_call(self, node)



    Klass.visit_reference = visit_reference





replace(html.HTMLTranslator)

replace(html5.HTML5Translator)



                                                                           



                                              

htmlhelp_basename = "PyTorchdoc"





                                                                           



latex_engine = "lualatex"

latex_show_urls = "footnote"



latex_elements = {

    "papersize": "letterpaper",

    "pointsize": "10pt",

    "tableofcontents": r"\pdfbookmark[0]{Contents}{toc}\tableofcontents",

    "preamble": r"""
       \usepackage{tocloft}
       \setcounter{tocdepth}{3}
       \setcounter{secnumdepth}{3}
       % Fix table column widths
       \renewenvironment{tabulary}{\begin{longtable}{p{0.3\linewidth}p{0.7\linewidth}}}{\end{longtable}}

       % Ensure tables don't overflow
       \AtBeginEnvironment{tabular}{\sloppy}
    """,

    "fncychap": r"\usepackage[Bjornstrup]{fncychap}",

    "extraclassoptions": "oneside",

}



                                                             

                                         

                                                        





latex_documents = [

    (

        master_doc,

        "pytorch.tex",

        "PyTorch Documentation",

        "Torch Contributors",

        "manual",

    ),

]

latex_use_xindy = False





                                                                           



                                           

                                                                  

man_pages = [(master_doc, "PyTorch", "PyTorch Documentation", [author], 1)]





                                                                           



                                                               

                                                 

                                         

texinfo_documents = [

    (

        master_doc,

        "PyTorch",

        "PyTorch Documentation",

        author,

        "PyTorch",

        "One line description of project.",

        "Miscellaneous",

    ),

]





                                                                              

intersphinx_mapping = {

    "python": ("https://docs.python.org/3", None),

    "numpy": ("https://numpy.org/doc/stable", None),

}



import sphinx.ext.doctest



                                                                          

                                                 

from docutils import nodes

from sphinx import addnodes

from sphinx.util.docfields import TypedField





                                                               

doctest_test_doctest_blocks = ""

doctest_default_flags = sphinx.ext.doctest.doctest.ELLIPSIS

doctest_global_setup = """
import torch
try:
    import torchvision
except ImportError:
    torchvision = None
"""





def patched_make_field(self, types, domain, items, **kw):

                                                                       

                                                              



                                                 

    def handle_item(fieldarg, content):

        par = nodes.paragraph()

        par += addnodes.literal_strong("", fieldarg)                          

                                                                     

                                                             

        if fieldarg in types:

            par += nodes.Text(" (")

                                                                         

                                                             

                                                                

            fieldtype = types.pop(fieldarg)

            if len(fieldtype) == 1 and isinstance(fieldtype[0], nodes.Text):

                typename = fieldtype[0].astext()

                builtin_types = ["int", "long", "float", "bool", "type"]

                for builtin_type in builtin_types:

                    pattern = rf"(?<![\w.]){builtin_type}(?![\w.])"

                    repl = f"python:{builtin_type}"

                    typename = re.sub(pattern, repl, typename)

                par.extend(

                    self.make_xrefs(

                        self.typerolename,

                        domain,

                        typename,

                        addnodes.literal_emphasis,

                        **kw,

                    )

                )

            else:

                par += fieldtype

            par += nodes.Text(")")

        par += nodes.Text(" -- ")

        par += content

        return par



    fieldname = nodes.field_name("", self.label)

    if len(items) == 1 and self.can_collapse:

        fieldarg, content = items[0]

        bodynode = handle_item(fieldarg, content)

    else:

        bodynode = self.list_type()

        for fieldarg, content in items:

            bodynode += nodes.list_item("", handle_item(fieldarg, content))

    fieldbody = nodes.field_body("", bodynode)

    return nodes.field("", fieldname, fieldbody)





TypedField.make_field = patched_make_field



copybutton_prompt_text = r">>> |\.\.\. "

copybutton_prompt_is_regexp = True

