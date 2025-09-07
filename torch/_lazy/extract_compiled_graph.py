                          

import copy

import dataclasses

import itertools

import os

from typing import Any, Callable



import torch

import torch._lazy as lazy

import torch._lazy.metrics as metrics

from torch import fx

from torch._lazy import computation, debug as lazy_debug

from torch._lazy.tensor_factory_functions import tensor_factory_functions





debug = os.environ.get("debug_extract_compiled_graph") is not None





@dataclasses.dataclass

class GraphInputMatcher:

    



    tensor_id_to_arg_idx: dict[int, int]

    graph_input_tensor_ids: list[int]

                                                    

                                                                                 

                                                                                   

                                                                                 

                                       

    graph_input_ivalues: list[Any]



                                      

    def __call__(self, args):

        real_input = []

        for tensor_id, traced_ivalue in zip(

            self.graph_input_tensor_ids, self.graph_input_ivalues

        ):

            arg_idx = self.tensor_id_to_arg_idx.get(tensor_id, None)

            if arg_idx is None:

                inp = traced_ivalue

            else:

                inp = args[arg_idx]

            real_input.append(inp)

        return real_input





class ReturnValueHandler:

    



    def __init__(self, lazy_out_list):

        self.index: list[list[int]] = []

        self.total_count = len(lazy_out_list)



        tensor_id_to_idx: dict[int, int] = {}

        for dup_idx, lazy_tensor in enumerate(lazy_out_list):

            uniq_idx = tensor_id_to_idx.get(id(lazy_tensor), None)

            if uniq_idx is not None:

                self.index[uniq_idx].append(dup_idx)

            else:

                uniq_idx = len(self.index)

                self.index.append([dup_idx])

                tensor_id_to_idx[id(lazy_tensor)] = uniq_idx



    def duplicate_eager_tensors(self, eager_tensor_list):

        duplicated_list = [None] * self.total_count

        assert len(eager_tensor_list) == len(self.index)



        for uniq_idx, eager_tensor in enumerate(eager_tensor_list):

            for dup_idx in self.index[uniq_idx]:

                duplicated_list[dup_idx] = eager_tensor

        return duplicated_list





def force_lazy_device(model: fx.GraphModule):

    



    def tolazydevice(dev):

        if isinstance(dev, torch.device):

            return torch.device("lazy", index=dev.index)

        return dev



    def hasDeviceArg(args, kwargs):

        return any(

            isinstance(arg, torch.device)

            for arg in itertools.chain(args, kwargs.values())

        )



    for nd in model.graph.nodes:

        nd.args = tuple(tolazydevice(arg) for arg in nd.args)

        nd.kwargs = {k: tolazydevice(v) for k, v in nd.kwargs.items()}



                                                                                    

                                             

                                                                                                 

                                                                                                

                                                                               

                                                                         

                                                                                   

                                                   

         

                                                                                           

                                                                         

        if nd.target in tensor_factory_functions and not hasDeviceArg(

            nd.args, nd.kwargs

        ):

            kwargs = dict(nd.kwargs)                                                

            kwargs["device"] = torch.device("lazy")

            nd.kwargs = kwargs



    model.recompile()





def get_fallback_ops():

    fallback_ops = []

    for opname in metrics.counter_names():

        if "aten::" not in opname:

            continue

        val = int(metrics.counter_value(opname))

        if val > 0:

            fallback_ops.append(f"{opname}={val}")



    return fallback_ops





def extract_compiled_graph(model: fx.GraphModule, example_inputs) -> Callable:

    

    lazy_args = [arg.to(device="lazy") for arg in example_inputs]

    args_tensor_ids = [lazy.get_tensor_id(lazy_arg) for lazy_arg in lazy_args]

    tensor_id_to_arg_idx = {tensor_id: i for i, tensor_id in enumerate(args_tensor_ids)}

    lazy_model = copy.deepcopy(model).to(device=torch.device("lazy"))

    force_lazy_device(lazy_model)



                                                                                   

    metrics.reset()

    lazy_out = lazy_model(*lazy_args)

    fallback_ops = get_fallback_ops()

    metrics.reset()



    if len(fallback_ops) > 0:

        raise RuntimeError(

            f"Fail to extract the compiled graph because of fallback: {','.join(fallback_ops)}"

        )



    if not isinstance(lazy_out, (tuple, list)):

        lazy_out = (lazy_out,)



    args_and_out = tuple(lazy_args) + tuple(lazy_out)

    return_value_handler = ReturnValueHandler(args_and_out)

    if debug:

        print("Fx code:\n", model.code)

        print("LTC IR:", lazy_debug.dump_ir(args_and_out, "text"))



                                                                               

                 

    (

        graph_input_tensor_ids,

        graph_input_ivalues,

    ) = computation.get_tensors_ts_device_data_node(args_and_out)

    assert len(graph_input_tensor_ids) == len(graph_input_ivalues)

    graph_input_matcher = GraphInputMatcher(

        tensor_id_to_arg_idx, graph_input_tensor_ids, graph_input_ivalues

    )



    graph_hash = computation.get_graph_hash(args_and_out)



    if debug:

        print("graph_hash", graph_hash)

        print(f"args_tensor_ids {args_tensor_ids}")

        print("tensor ids from device data:", graph_input_tensor_ids)



                                                                        

                                                                       

                          

    lazy.sync_multi(args_and_out, [])



    def optimized_mod(*args):

        if len(args_and_out) == 0:

            return ()

        graph_input = graph_input_matcher(args)

        res = return_value_handler.duplicate_eager_tensors(

            computation.run_cached_graph(graph_hash, graph_input)

        )



        assert len(res) == len(args_and_out)

        for i, arg in enumerate(args):

                                                              

            if arg is not res[i]:

                arg.copy_(res[i])



                       

        return res[len(args) :]



    return optimized_mod

