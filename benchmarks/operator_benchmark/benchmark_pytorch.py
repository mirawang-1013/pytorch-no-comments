import json

import time



import torch





"""PyTorch performance microbenchmarks.

This module contains PyTorch-specific functionalities for performance
microbenchmarks.
"""





class TorchBenchmarkBase(torch.nn.Module):

    



    def __init__(self):

        super().__init__()

        self.user_given_name = None

        self._pass_count = 0

        self._num_inputs_require_grads = 0



    def _set_backward_test(self, is_backward):

        self._is_backward = is_backward



    def auto_set(self):

        

        if not self._is_backward:

            return False



        if self._pass_count == 0:

            self._num_inputs_require_grads += 1

            return True

        else:

            self._auto_set_counter += 1

            return self._pass_count == self._auto_set_counter



    def extract_inputs_tuple(self):

        self.inputs_tuple = tuple(self.inputs.values())



    @torch.jit.export

    def get_inputs(self):

                                                                    

                                               

        return self.inputs_tuple



    @torch.jit.export

    def forward_impl(self):

                                                                    

                                                                     

        return self.forward(*self.get_inputs())



    @torch.jit.export

    def forward_consume(self, iters: int):

                                                                           

        for _ in range(iters):

            torch.ops.operator_benchmark._consume(self.forward_impl())



    def module_name(self):

        

        if self.user_given_name:

            return self.user_given_name

        return self.__class__.__name__



    def set_module_name(self, name):

        self.user_given_name = name



    def test_name(self, **kargs):

        



                                                                 

                           

        skip_key_list = ["device"]



        test_name_str = []

        for key in kargs:

            value = kargs[key]

            test_name_str.append(

                ("" if key in skip_key_list else key)

                + str(value if type(value) != bool else int(value))

            )

        name = (self.module_name() + "_" + "_".join(test_name_str)).replace(" ", "")

        return name





class PyTorchOperatorTestCase:

    



    def __init__(self, op_bench, test_config):

        self.test_config = test_config

        self.op_bench = op_bench

        self.place_holder_tensor = torch.ones(1)

        self.framework = "PyTorch"

        self.time_series = []

        self._jit_forward_graph = None



    def _generate_jit_forward_graph(self):

        

        scripted_op_bench = torch.jit.script(self.op_bench)

        return scripted_op_bench.forward_consume



    def run_jit_forward(self, num_runs, print_per_iter=False, cuda_sync=False):

        

        if self._jit_forward_graph is None:

            self._jit_forward_graph = self._generate_jit_forward_graph()

        self._jit_forward_graph(num_runs)



    def _print_per_iter(self):

                              

        length = min(len(self.time_series), 50)

        for i in range(length):

            print(

                "PyTorchObserver "

                + json.dumps(

                    {

                        "type": self.test_config.test_name,

                        "metric": "latency",

                        "unit": "ms",

                        "value": str(self.time_series[length - i - 1]),

                    }

                )

            )



    def run_forward(self, num_runs, print_per_iter, cuda_sync):

        

        if print_per_iter:

            for _ in range(num_runs):

                start_time = time.time()

                self.output = self.op_bench.forward_impl()

                if cuda_sync:

                    torch.cuda.synchronize(torch.cuda.current_device())

                end_time = time.time()

                self.time_series.append((end_time - start_time) * 1e3)

        else:

            for _ in range(num_runs):

                self.output = self.op_bench.forward_impl()

            if cuda_sync:

                torch.cuda.synchronize(torch.cuda.current_device())



    def _output_mean(self):

        

        self.mean = self.output.mean()



    def run_backward(self, num_runs, print_per_iter=False):

        

                                                              

        for _ in range(num_runs):

            self.mean.backward(retain_graph=True)





def create_pytorch_op_test_case(op_bench, test_config):

    

    test_case = PyTorchOperatorTestCase(op_bench, test_config)

    test_config = test_case.test_config

    op = test_case.op_bench

    func_name = f"{op.module_name()}{test_case.framework}{str(test_config)}"

    return (func_name, test_case)

