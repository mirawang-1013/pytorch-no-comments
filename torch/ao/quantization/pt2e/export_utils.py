                          

import types



import torch

import torch.nn.functional as F

from torch.ao.quantization.utils import _assert_and_get_unique_device





__all__ = [

    "model_is_exported",

]



_EXPORTED_TRAINING_ATTR = "_exported_training"





class _WrapperModule(torch.nn.Module):

    



    def __init__(self, fn):

        super().__init__()

        self.fn = fn



    def forward(self, *args, **kwargs):

        

        return self.fn(*args, **kwargs)





def model_is_exported(m: torch.nn.Module) -> bool:

    

    return isinstance(m, torch.fx.GraphModule) and any(

        "val" in n.meta for n in m.graph.nodes

    )





def _replace_dropout(m: torch.fx.GraphModule, train_to_eval: bool):

    

                                 

    from .utils import _get_aten_graph_module_for_pattern



                                                          

    m.graph.eliminate_dead_code()

    m.recompile()



    for inplace in [False, True]:



        def dropout_train(x):

            return F.dropout(x, p=0.5, training=True, inplace=inplace)



        def dropout_eval(x):

            return F.dropout(x, p=0.5, training=False, inplace=inplace)



        example_inputs = (torch.randn(1),)

        if train_to_eval:

            match_pattern = _get_aten_graph_module_for_pattern(

                _WrapperModule(dropout_train),

                example_inputs,

            )

            replacement_pattern = _get_aten_graph_module_for_pattern(

                _WrapperModule(dropout_eval),

                example_inputs,

            )

        else:

            match_pattern = _get_aten_graph_module_for_pattern(

                _WrapperModule(dropout_eval),

                example_inputs,

            )

            replacement_pattern = _get_aten_graph_module_for_pattern(

                _WrapperModule(dropout_train),

                example_inputs,

            )



        from torch.fx.subgraph_rewriter import replace_pattern_with_filters



        replace_pattern_with_filters(

            m,

            match_pattern,

            replacement_pattern,

            match_filters=[],

            ignore_literals=True,

        )

        m.recompile()





def _replace_batchnorm(m: torch.fx.GraphModule, train_to_eval: bool):

    

                                                                                       

                                            



                                 

    from .utils import _get_aten_graph_module_for_pattern



                                                          

    m.graph.eliminate_dead_code()

    m.recompile()



    def bn_train(

        x: torch.Tensor,

        bn_weight: torch.Tensor,

        bn_bias: torch.Tensor,

        bn_running_mean: torch.Tensor,

        bn_running_var: torch.Tensor,

    ):

        return F.batch_norm(

            x, bn_running_mean, bn_running_var, bn_weight, bn_bias, training=True

        )



    def bn_eval(

        x: torch.Tensor,

        bn_weight: torch.Tensor,

        bn_bias: torch.Tensor,

        bn_running_mean: torch.Tensor,

        bn_running_var: torch.Tensor,

    ):

        return F.batch_norm(

            x, bn_running_mean, bn_running_var, bn_weight, bn_bias, training=False

        )



    example_inputs = (

        torch.randn(1, 1, 3, 3),     

        torch.randn(1),             

        torch.randn(1),           

        torch.randn(1),                   

        torch.randn(1),                  

    )



    device = _assert_and_get_unique_device(m)

    is_cuda = device is not None and device.type == "cuda"

    bn_train_aten = _get_aten_graph_module_for_pattern(

        _WrapperModule(bn_train),

        example_inputs,

        is_cuda,

    )

    bn_eval_aten = _get_aten_graph_module_for_pattern(

        _WrapperModule(bn_eval),

        example_inputs,

        is_cuda,

    )



    if train_to_eval:

        match_pattern = bn_train_aten

        replacement_pattern = bn_eval_aten

    else:

        match_pattern = bn_eval_aten

        replacement_pattern = bn_train_aten



    from torch.fx.subgraph_rewriter import replace_pattern_with_filters



    replace_pattern_with_filters(

        m,

        match_pattern,

        replacement_pattern,

        match_filters=[],

        ignore_literals=True,

    )

    m.recompile()





                                          

def _move_exported_model_to_eval(model: torch.fx.GraphModule):

    

    is_training = getattr(model, _EXPORTED_TRAINING_ATTR, True)

    if not is_training:

        return model

    setattr(model, _EXPORTED_TRAINING_ATTR, False)

    _replace_dropout(model, train_to_eval=True)

    _replace_batchnorm(model, train_to_eval=True)

    return model





def _move_exported_model_to_train(model: torch.fx.GraphModule):

    

    is_training = getattr(model, _EXPORTED_TRAINING_ATTR, False)

    if is_training:

        return model

    setattr(model, _EXPORTED_TRAINING_ATTR, True)

    _replace_dropout(model, train_to_eval=False)

    _replace_batchnorm(model, train_to_eval=False)

    return model





def _allow_exported_model_train_eval(model: torch.fx.GraphModule):

    



    def _train(self, mode: bool = True):

        if mode:

            _move_exported_model_to_train(self)

        else:

            _move_exported_model_to_eval(self)



    def _eval(self):

        _move_exported_model_to_eval(self)



    model.train = types.MethodType(_train, model)                               

    model.eval = types.MethodType(_eval, model)                               

    return model

