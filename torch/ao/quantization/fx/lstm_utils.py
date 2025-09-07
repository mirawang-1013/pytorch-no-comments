import copy

import operator

from typing import Any, Callable, Optional



import torch

from torch.ao.quantization import (

    default_weight_fake_quant,

    default_weight_observer,

    FakeQuantizeBase,

    QConfig,

    QConfigMapping,

)

from torch.ao.quantization.backend_config import BackendConfig

from torch.ao.quantization.observer import _PartialWrapper

from torch.ao.quantization.quantize_fx import convert_to_reference_fx, prepare_fx





                                                                  

def _get_lstm_with_individually_observed_parts(

    float_lstm: torch.nn.LSTM,

    example_inputs: tuple[Any, ...],

    backend_config: Optional[BackendConfig] = None,

    linear_output_obs_ctr: Optional[_PartialWrapper] = None,

    sigmoid_obs_ctr: Optional[_PartialWrapper] = None,

    tanh_obs_ctr: Optional[_PartialWrapper] = None,

    cell_state_obs_ctr: Optional[_PartialWrapper] = None,

    hidden_state_obs_ctr: Optional[_PartialWrapper] = None,

    split_gates: bool = False,

) -> torch.ao.nn.quantizable.LSTM:

    



    def make_qconfig(obs_ctr: _PartialWrapper) -> QConfig:

        

        if isinstance(obs_ctr(), FakeQuantizeBase):

            weight = default_weight_fake_quant

        else:

            weight = default_weight_observer

        return QConfig(activation=obs_ctr, weight=weight)



    quantizable_lstm = torch.ao.nn.quantizable.LSTM(

        float_lstm.input_size,

        float_lstm.hidden_size,

        float_lstm.num_layers,

        float_lstm.bias,

        float_lstm.batch_first,

        float_lstm.dropout,

        float_lstm.bidirectional,

        split_gates=split_gates,

    )

    quantizable_lstm.qconfig = float_lstm.qconfig



    for idx in range(float_lstm.num_layers):

        quantizable_lstm.layers[idx] = (

            torch.ao.nn.quantizable.modules.rnn._LSTMLayer.from_float(

                float_lstm,

                idx,

                float_lstm.qconfig,

                batch_first=False,

                split_gates=split_gates,

            )

        )



                                            

                                                                        

    cell_qm = QConfigMapping().set_global(float_lstm.qconfig)                          

    if sigmoid_obs_ctr is not None:

        cell_qm.set_module_name("input_gate", make_qconfig(sigmoid_obs_ctr))

        cell_qm.set_module_name("forget_gate", make_qconfig(sigmoid_obs_ctr))

        cell_qm.set_module_name("output_gate", make_qconfig(sigmoid_obs_ctr))

    if tanh_obs_ctr is not None:

        cell_qm.set_module_name("cell_gate", make_qconfig(tanh_obs_ctr))



                                          

                                                     

    for layer in quantizable_lstm.layers:

        cell = layer.layer_fw.cell                            

        assert isinstance(cell, torch.nn.Module), "cell should be a nn.Module"

        cell = prepare_fx(cell, cell_qm, example_inputs, backend_config=backend_config)

                                                                                 

                                                                                  

                                                                                     

                                                                                    

                                                                                     

        if not split_gates:

            op_index_to_activation_post_process_ctr = {

                (torch.add, 0): linear_output_obs_ctr,             

                (torch.mul, 0): cell_state_obs_ctr,                

                (torch.mul, 1): cell_state_obs_ctr,                   

                (torch.add, 1): cell_state_obs_ctr,                            

                (torch.mul, 2): hidden_state_obs_ctr,                

            }

        else:

            op_index_to_activation_post_process_ctr = {

                (torch.add, 0): linear_output_obs_ctr,                     

                (torch.add, 1): linear_output_obs_ctr,                      

                (torch.add, 2): linear_output_obs_ctr,                    

                (torch.add, 3): linear_output_obs_ctr,                      

                (torch.mul, 0): cell_state_obs_ctr,                

                (torch.mul, 1): cell_state_obs_ctr,                   

                (torch.add, 4): cell_state_obs_ctr,                            

                (torch.mul, 2): hidden_state_obs_ctr,                

            }

        add_count = 0

        mul_count = 0

        for node in cell.graph.nodes:

            op_index: Optional[tuple[Callable, int]] = None                       

            if node.target == torch.add:

                op_index = (torch.add, add_count)

                add_count += 1

            elif node.target == torch.mul:

                op_index = (torch.mul, mul_count)

                mul_count += 1

            else:

                                                 

                continue

            if op_index not in op_index_to_activation_post_process_ctr:

                continue

            assert len(node.users) == 1

            activation_post_process_name = next(iter(node.users.keys())).name

            activation_post_process_ctr = op_index_to_activation_post_process_ctr[

                op_index

            ]

            if activation_post_process_ctr is not None:

                setattr(

                    cell, activation_post_process_name, activation_post_process_ctr()

                )

        layer.layer_fw.cell = cell                            

    return quantizable_lstm





def _get_reference_quantized_lstm_module(

    observed_lstm: torch.ao.nn.quantizable.LSTM,

    backend_config: Optional[BackendConfig] = None,

) -> torch.ao.nn.quantized.LSTM:

    

    quantized_lstm = torch.ao.nn.quantized.LSTM(

        observed_lstm.input_size,

        observed_lstm.hidden_size,

        observed_lstm.num_layers,

        observed_lstm.bias,

        observed_lstm.batch_first,

        observed_lstm.dropout,

        observed_lstm.bidirectional,

    )



    for i, layer in enumerate(quantized_lstm.layers):

        cell = copy.deepcopy(observed_lstm.layers.get_submodule(str(i)).layer_fw.cell)                            

        cell = convert_to_reference_fx(cell, backend_config=backend_config)                          

        assert isinstance(cell, torch.fx.GraphModule)

                                                                                 

                                                                                  

                                                                                

                                                                                    

                                                                                 

                                                                                  

                                                                                  

                                  

        for node in cell.graph.nodes:

            if node.target == torch.quantize_per_tensor:

                arg = node.args[0]

                                                                                  

                if arg.target == "x" or (

                    arg.target == operator.getitem and arg.args[0].target == "hidden"

                ):

                    with cell.graph.inserting_before(node):

                        node.replace_all_uses_with(arg)

                        cell.graph.erase_node(node)

            if node.target == "output":

                                                                 

                for arg in node.args[0]:

                    with cell.graph.inserting_before(node):

                        node.replace_input_with(arg, arg.args[0])

        cell.graph.eliminate_dead_code()

        cell.recompile()

        layer.layer_fw.cell = cell                            

    return quantized_lstm

