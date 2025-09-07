import ast

import copy

import csv

import functools

import json

import os

import timeit

from collections import namedtuple

from dataclasses import asdict, dataclass

from typing import Any, Optional



import benchmark_utils



import numpy as np



import torch



                                  

import torch.utils.cpp_extension as cpp_extension              





"""Performance microbenchmarks.

This module contains core functionalities for performance microbenchmark tests.
"""



"""
This is used to store configs of tests
An example input is:
TestConfig(test_name='add_M8_N2_K1', input_config='M: 8, N: 2, K: 1',
    tag='long', run_backward=False)
"""

TestConfig = namedtuple("TestConfig", "test_name input_config tag run_backward")





BENCHMARK_TESTER = []



SKIP_OP_LISTS = ["weight_norm_sparsifier_step"]





def _register_test(*test_metainfo):

    

    BENCHMARK_TESTER.append(test_metainfo)





def _create_test(

    bench_op_obj, orig_test_attrs, tags, OperatorTestCase, run_backward, bwd_input

):

    

    test_attrs = copy.deepcopy(orig_test_attrs)

    test_attrs = {k: str(v) for k, v in test_attrs.items()}

    ascii_test_attrs = ast.literal_eval(json.dumps(test_attrs))

    input_config = str(ascii_test_attrs)[1:-1].replace("'", "")

    if bwd_input:

                                                                      

        test_attrs.update({"bwd": bwd_input})

    test_name = bench_op_obj.test_name(**test_attrs)

    test_config = TestConfig(test_name, input_config, tags, run_backward)

    return OperatorTestCase(bench_op_obj, test_config)





def _build_test(

    configs, bench_op, OperatorTestCase, run_backward, op_name_function=None

):

    

    for config in configs:

        test_attrs = {}

        tags = None

        keep_config = True

        for attr in config:

                                                                            

                                                                                      

                                               

                                                                          

                                     

            if "tags" in attr:

                tags = attr["tags"]

                continue



                                                                                    

                                              

            if "cuda" in attr.values():

                if not torch.cuda.is_available():

                    keep_config = False

                    break



            test_attrs.update(attr)



        if not keep_config:

            continue



        if tags is None:

            raise ValueError("Missing tags in configs")



        op = bench_op()

        assert op is not None, "Can't create test"

                                                                             

                                            

                                                        

                                                                                          

                                                           

        init_dict = copy.deepcopy(test_attrs)

        if op_name_function is not None:

            op_name = op_name_function["op_name"]

            init_dict.update({"op_func": op_name_function["op_func"]})

            op.set_module_name(op_name)



        op._set_backward_test(run_backward)

        op.init(**init_dict)

        op.extract_inputs_tuple()



        if not run_backward:

            for attr in vars(op).values():

                if isinstance(attr, torch.nn.Module):

                    for param in attr.parameters():

                        param.requires_grad = False



        input_name = None



                                                                          

                               

        if op._num_inputs_require_grads > 0:

            input_name = "all"

        yield _create_test(

            op, test_attrs, tags, OperatorTestCase, run_backward, input_name

        )



                                                           

                                                                 

                                                          

        for i in range(op._num_inputs_require_grads):

            op._pass_count += 1

            op._auto_set_counter = 0



                                                                        

                                

            new_op = copy.deepcopy(op)

            new_op.init(**init_dict)

                                                     

            input_name = i + 1

            yield _create_test(

                new_op, test_attrs, tags, OperatorTestCase, run_backward, input_name

            )





class BenchmarkRunner:

    



    def __init__(self, args):

                                                        

        self.args = args

        self.iters = 100

        self.has_explicit_iteration_count = False

        self.multiplier = 2

        self.predefined_minimum_secs = 1

        self.max_iters = 1e6

        self.use_jit = args.use_jit

        self.num_runs = args.num_runs

        self.print_per_iter = False

        self.output_csv = args.output_csv

        self.operator_range = benchmark_utils.get_operator_range(args.operator_range)

                                              

        if self.args.warmup_iterations == -1:

            self.args.warmup_iterations = 100

        if self.args.iterations and self.args.iterations != -1:

            self.has_explicit_iteration_count = True

            self.iters = self.args.iterations

                                                                   

                                  

        if self.args.test_name is not None:

            self.args.tag_filter = None



    def _print_header(self):

        DASH_LINE = "-" * 40

        print(

            f"# {DASH_LINE}\n"

            "# PyTorch/Caffe2 Operator Micro-benchmarks\n"

            f"# {DASH_LINE}\n"

            f"# Tag : {self.args.tag_filter}\n"

        )

        if self.args.list_tests:

            print("# List of tests:")

        elif self.args.list_ops:

            print("# List of Operators to run:")

            self.printed_ops_list = set()

            if self.args.operators:

                print(f"# {self.args.operators}")



    def _print_perf_result(self, reported_run_time_us, test_case):

        if self.args.report_aibench:

                                

                                                                        

            return

            test_name = "_".join([test_case.framework, test_case.test_config.test_name])

            for run in range(self.num_runs):

                print(

                    f"{test_case.framework}Observer "

                    + json.dumps(

                        {

                            "type": test_name,

                            "metric": "latency",

                            "unit": "us",

                            "value": str(reported_run_time_us[run]),

                        }

                    )

                )

        else:

            print(f"# Mode: {'JIT' if self.use_jit else 'Eager'}")

            print(

                f"# Name: {test_case.test_config.test_name}\n# Input: {test_case.test_config.input_config}"

            )



            mode = "Backward" if test_case.test_config.run_backward else "Forward"

            if self.num_runs > 1:

                for run in range(self.num_runs):

                    print(

                        f"Run: {run}, {mode} Execution Time (us) : {reported_run_time_us[run]:.3f}"

                    )

                print()

            else:

                print(f"{mode} Execution Time (us) : {reported_run_time_us[0]:.3f}\n")



    def _perf_result_to_dict(self, reported_run_time_us, test_case):

        

        if self.args.report_aibench:

            return {}

        out = {

            "test_name": test_case.test_config.test_name,

            "input_config": test_case.test_config.input_config,

            "mode": "JIT" if self.use_jit else "Eager",

            "run": "Backward" if test_case.test_config.run_backward else "Forward",

            "latency": round(reported_run_time_us[0], 3),

            "latency unit": "us",

        }



                                                                                                  

                                                

                                                              

                                                 

        def split(s):

            open_to_close = {"{": "}", "(": ")", "[": "]"}

            break_idxs = [-1]

            curr_brackets = []

            for i, c in enumerate(s):

                if c in open_to_close.keys():

                    curr_brackets.append(c)

                elif c in open_to_close.values():

                    assert curr_brackets and open_to_close[curr_brackets[-1]] == c, (

                        "ERROR: not able to parse the string!"

                    )

                    curr_brackets.pop()

                elif c == "," and (not curr_brackets):

                    break_idxs.append(i)

            break_idxs.append(len(s))

            out = []

            for i in range(len(break_idxs) - 1):

                start, end = break_idxs[i], break_idxs[i + 1]

                out.append(s[start + 1 : end])

            return out



        key_vals = split(

            test_case.test_config.input_config

        )                                                                              

        key_vals = [

            (key.strip(), value.strip())

            for key, value in map(lambda str: str.split(":"), key_vals)              

        ]                                                                  

        out.update(key_vals)



        return out



    def _predict_num_iter_needed(self, i):

        return i * self.multiplier



    def _iteration_result_is_significant(

        self, iters, run_time_sec, curr_test_total_time, has_explicit_iteration_count

    ):

        

        return (

            iters > self.max_iters

            or run_time_sec > self.predefined_minimum_secs

            or has_explicit_iteration_count

        ) and curr_test_total_time > self.args.min_time_per_test



    def _launch_forward(self, test_case, iters, print_per_iter):

        

        cuda_sync = "cuda" in test_case.test_config.test_name

        func = test_case.run_forward

        if self.use_jit:

            func = test_case.run_jit_forward

        forward_time = timeit.timeit(

            functools.partial(func, iters, print_per_iter, cuda_sync), number=1

        )

        return forward_time



    def _launch_backward(self, test_case, iters, print_per_iter=False):

        

        test_case.run_forward(num_runs=1, print_per_iter=False, cuda_sync=False)

        test_case._output_mean()

        backward_time = timeit.timeit(

            functools.partial(test_case.run_backward, iters, print_per_iter), number=1

        )

        return backward_time



    def _measure_time(self, launch_test, test_case, iters, print_per_iter):

        

        curr_test_total_time = 0

        time_trace = []

        while True:

            run_time_sec = launch_test(test_case, iters, print_per_iter)

            curr_test_total_time += run_time_sec

                                                                           

            results_are_significant = self._iteration_result_is_significant(

                iters,

                run_time_sec,

                curr_test_total_time,

                self.has_explicit_iteration_count,

            )



            report_run_time = 1e6 * run_time_sec / iters

            time_trace.append(report_run_time)

                                                          

            if self.args.report_aibench:

                mode = "JIT" if self.use_jit else "Eager"

                test_name = "_".join(

                    [test_case.framework, test_case.test_config.test_name, mode]

                )

                print(

                    "PyTorchObserver "

                    + json.dumps(

                        {

                            "type": test_name,

                            "metric": "latency",

                            "unit": "ms",

                            "value": str(report_run_time / 1e3),

                        }

                    )

                )

            if results_are_significant:

                break



                                                  

                                                             

            iters = self._predict_num_iter_needed(iters)

        reported_run_time_us = np.percentile(np.array(time_trace), 50)

        return reported_run_time_us



    def _check_keep(self, test_flag, cmd_flag):

        return cmd_flag is None or test_flag == cmd_flag



    def _check_operator_first_char(self, test_flag, cmd_flag):

        return cmd_flag is None or test_flag[:1].lower() in cmd_flag



    def _check_keep_list(self, test_flag, cmd_flag_list):

        return cmd_flag_list is None or any(

            test_flag == cmd_flag for cmd_flag in cmd_flag_list

        )



    def _check_skip(self, test_module, cmd_flag):

        return cmd_flag is None or (test_module not in cmd_flag)



    def _keep_test(self, test_case):

                                                           

                                                   

        op_test_config = test_case.test_config



        operators = (

            benchmark_utils.process_arg_list(self.args.operators)

            if self.args.operators

            else None

        )



                                                                  

        return (

            self._check_keep(op_test_config.test_name, self.args.test_name)

            and self._check_keep_list(test_case.op_bench.module_name(), operators)

            and self._check_skip(test_case.op_bench.module_name(), SKIP_OP_LISTS)

            and self._check_operator_first_char(

                test_case.op_bench.module_name(), self.operator_range

            )

            and (

                self.args.tag_filter == "all"

                or self._check_keep(op_test_config.tag, self.args.tag_filter)

            )

            and (

                not self.args.forward_only

                or op_test_config.run_backward != self.args.forward_only

            )

            and (

                self.args.device == "None"

                or "device" not in test_case.test_config.input_config

                or self.args.device in op_test_config.test_name

            )

        )



    def _print_test_case_info(self, test_case):

                                                             

        if self.args.list_tests:

            print(f"# {test_case.test_config.test_name}")

            return True

        elif self.args.list_ops:

            if self.args.operators is None:

                op_name = test_case.op_bench.module_name()



                if op_name not in self.printed_ops_list:

                    print(f"# {op_name}")

                    self.printed_ops_list.add(op_name)

            return True



        return False



    def _output_csv(self, filename, headers, row):

        if os.path.exists(filename):

            with open(filename) as fd:

                lines = list(csv.reader(fd)) or [[]]

                if headers and len(headers) > len(lines[0]):

                                                                                   

                    lines[0] = headers

                else:

                    headers = lines[0]

        else:

            lines = [headers]

        lines.append([(f"{x:.6f}" if isinstance(x, float) else x) for x in row])

        with open(filename, "w") as fd:

            writer = csv.writer(fd, lineterminator="\n")

            for line in lines:

                writer.writerow(list(line) + ["0"] * (len(headers) - len(line)))



    def _output_json(

        self,

        perf_list,

        output_file,

    ):

        

        if not perf_list:

            return



                                                     

        records = []

        for perf_item in perf_list:

                                         

            test_name = perf_item.get("test_name", "unknown")

            input_config = perf_item.get("input_config", "")

            run_type = perf_item.get("run")

            latency = perf_item.get("latency", 0)



            dtype = "float32"           



                                            

            mode = None

            if run_type == "Forward":

                mode = "inference"

            elif run_type == "Backward":

                mode = "training"



                               

            @dataclass

            class BenchmarkInfo:

                name: str

                mode: Optional[str]

                dtype: str

                extra_info: dict[str, Any]



            @dataclass

            class ModelInfo:

                name: str

                type: str

                origins: list[str]



            @dataclass

            class MetricInfo:

                name: str

                unit: str

                benchmark_values: list[float]

                target_value: Optional[float]



            @dataclass

            class BenchmarkRecord:

                benchmark: BenchmarkInfo

                model: ModelInfo

                metric: MetricInfo



            record = BenchmarkRecord(

                benchmark=BenchmarkInfo(

                    name="PyTorch operator benchmark",

                    mode=mode,

                    dtype=dtype,

                    extra_info={"input_config": input_config},

                ),

                model=ModelInfo(

                    name=test_name, type="micro-benchmark", origins=["pytorch"]

                ),

                metric=MetricInfo(

                    name="latency",

                    unit="us",

                    benchmark_values=[latency],

                    target_value=None,

                ),

            )



            records.append(asdict(record))



                                              

        with open(output_file, "w", encoding="utf-8") as f:

            json.dump(records, f, indent=2)



    def run(self):

        self._print_header()

        output_csv_filename = self.args.output_csv

        headers = [

            "Benchmarking Framework",

            "Benchmarking Module Name",

            "Case Name",

            "tag",

            "run_backward",

            "Execution Time",

        ]



        if self.args.output_json or self.args.output_json_for_dashboard:

            perf_list = []



        for test_metainfo in BENCHMARK_TESTER:

            for test in _build_test(*test_metainfo):

                full_test_id, test_case = test

                op_test_config = test_case.test_config



                if self._print_test_case_info(test_case):

                    continue



                if not self._keep_test(test_case):

                    continue



                                                                            

                                                                         

                                          

                                                                       

                              

                np.random.seed(seed=hash(full_test_id) & ((1 << 32) - 1))



                print(

                    f"# Benchmarking {test_case.framework}: {test_case.op_bench.module_name()}"

                )



                if op_test_config.run_backward:

                    launch_func = self._launch_backward

                else:

                    launch_func = self._launch_forward



                        

                launch_func(

                    test_case, self.args.warmup_iterations, print_per_iter=False

                )

                                  

                reported_time = [

                    self._measure_time(

                        launch_func, test_case, self.iters, self.print_per_iter

                    )

                    for _ in range(self.num_runs)

                ]

                self._print_perf_result(reported_time, test_case)



                                       

                self._output_csv(

                    output_csv_filename,

                    headers,

                    [

                        test_case.framework,

                        test_case.op_bench.module_name(),

                        (

                            test_case.test_config.test_name + "_BACKWARD"

                            if test_case.test_config.run_backward is True

                            else test_case.test_config.test_name

                        ),

                        test_case.test_config.tag,

                        test_case.test_config.run_backward,

                        reported_time[0],

                    ],

                )

                if self.args.output_json or self.args.output_json_for_dashboard:

                    perf_list.append(

                        self._perf_result_to_dict(reported_time, test_case)

                    )



        if self.args.output_json_for_dashboard:

            self._output_json(perf_list, self.args.output_json_for_dashboard)



        if self.args.output_json:

            with open(self.args.output_json, "w") as f:

                json.dump(perf_list, f)

