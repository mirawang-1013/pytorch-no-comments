                          

                                                  

                      

 

                                                                       

                                                         



import copy

from collections.abc import Iterable, Sequence

from typing import Any, Callable, NoReturn, Union



import torch

import torch.nn as nn

from torch import Tensor

from torch.nn.utils._named_member_accessor import NamedMemberAccessor





                                          

                                                                                

                                                               





def raise_parameter_tying_error() -> NoReturn:

    raise RuntimeError(

        "make_functional(module): we don't yet support models that "

        "do parameter tying (also sometimes known as weight sharing). "

        "Please try to rewrite your model by replacing all instances of the "

        "tied parameter with another and/or comment your support in "

        "https://github.com/pytorch/functorch/issues/446"

    )





def create_names_map(

    named_params: Union[dict[str, Tensor], Iterable[tuple[str, Tensor]]],

    tied_named_params: Union[dict[str, Tensor], Iterable[tuple[str, Tensor]]],

) -> dict[str, list[str]]:

    

    named_params = dict(named_params)

    tied_named_params = dict(tied_named_params)



    tensors_dict_keys = set(named_params.keys())

    tied_tensors_dict_keys = set(tied_named_params.keys())

    assert tensors_dict_keys.issubset(tied_tensors_dict_keys)



    tensor_to_mapping: dict[Tensor, tuple[str, list[str]]] = {}

    for key, tensor in named_params.items():

        tensor_to_mapping[tensor] = (key, [])

    for key, tensor in tied_named_params.items():

        assert tensor in tensor_to_mapping

        tensor_to_mapping[tensor][1].append(key)

    return dict(tensor_to_mapping.values())





def _extract_members(

    mod: nn.Module,

    named_members: Callable[..., Iterable[tuple[str, Tensor]]],

    subclass: Callable[[Tensor], Tensor],

) -> tuple[tuple[Tensor, ...], tuple[str, ...], dict[str, list[str]]]:

    all_named_members = tuple(named_members(remove_duplicate=False))

    unique_named_members = tuple(named_members(remove_duplicate=True))

    names_map = create_names_map(unique_named_members, all_named_members)



                                         

    memo = {}

    accessor = NamedMemberAccessor(mod)

    for name, p in all_named_members:

        if p not in memo:

            memo[p] = subclass(torch.empty_like(p, device="meta"))

        replacement = memo[p]

        accessor.set_tensor(name, replacement)



    if len(unique_named_members) == 0:

        names, params = (), ()

    else:

        names, params = zip(*unique_named_members)                            

    return params, names, names_map





def extract_weights(

    mod: nn.Module,

) -> tuple[tuple[Tensor, ...], tuple[str, ...], dict[str, list[str]]]:

    

    return _extract_members(mod, mod.named_parameters, nn.Parameter)





def extract_buffers(

    mod: nn.Module,

) -> tuple[tuple[Tensor, ...], tuple[str, ...], dict[str, list[str]]]:

    return _extract_members(mod, mod.named_buffers, lambda x: x)





def load_weights(

    mod: nn.Module,

    names: Sequence[str],

    params: Sequence[Tensor],

    as_params: bool = False,

) -> None:

    

    accessor = NamedMemberAccessor(mod)

    if as_params:

        params = [nn.Parameter(p) for p in params]

    accessor.set_tensors(names, params)





def _swap_state(

    mod: nn.Module, names_map: dict[str, list[str]], elems: Iterable[Tensor]

) -> list[Tensor]:

    result: list[Tensor] = []

    accessor = NamedMemberAccessor(mod)

    for (_, attr_names), elem in zip(names_map.items(), elems):

        for i, attr_name in enumerate(attr_names):

            if i == 0:

                result.append(accessor.swap_tensor(attr_name, elem))

            else:

                accessor.set_tensor(attr_name, elem)

    return result





def load_buffers(

    mod: nn.Module,

    names: Sequence[str],

    buffers: Sequence[Tensor],

    as_params: bool = False,

) -> None:

    accessor = NamedMemberAccessor(mod)

    accessor.set_tensors(names, buffers)





def load_state(

    model: nn.Module,

    weights: Sequence[Tensor],

    weight_names: Sequence[str],

    buffers: Sequence[Tensor] = (),

    buffer_names: Sequence[str] = (),

) -> nn.Module:

    

    assert len(weight_names) == len(weights)

    load_weights(model, weight_names, weights)

    if len(buffers) > 0:

        assert len(buffer_names) == len(buffers)

        load_buffers(model, buffer_names, buffers)

    return model





def make_functional_deprecated_v1(model: nn.Module):

    

    buffers = list(model.buffers())

    if len(buffers) > 0:

        raise RuntimeError(

            "make_functional_deprecated_v1(model): `model` has buffers. Please use "

            "make_functional_with_buffers_deprecated_v1(model) instead."

        )

    weights, descriptors, _ = extract_weights(model)



    def fun(weights, data):

        mutable_model = copy.deepcopy(model)

        load_weights(mutable_model, descriptors, weights)

        return mutable_model(*data)



    return weights, fun, descriptors





def make_functional_with_buffers_deprecated_v1(model: nn.Module):

    

    weights, weight_descriptors, _ = extract_weights(model)

    buffers, buf_descriptors, _ = extract_buffers(model)



    def fun(weights, buffers, data):

        mutable_model = copy.deepcopy(model)

        load_weights(mutable_model, weight_descriptors, weights)

        load_buffers(mutable_model, buf_descriptors, buffers)

        return mutable_model(*data)



    return weights, buffers, fun, weight_descriptors, buf_descriptors





class FunctionalModuleWithBuffers(nn.Module):

    



    def __init__(

        self,

        stateless_model: nn.Module,

        param_names: tuple[str, ...],

        buffer_names: tuple[str, ...],

        param_names_map: dict[str, list[str]],

        buffer_names_map: dict[str, list[str]],

    ) -> None:

        super().__init__()

        self.stateless_model = stateless_model

        self.param_names = param_names

        self.buffer_names = buffer_names



        self.all_names_map = dict(param_names_map)

        self.all_names_map.update(buffer_names_map)



    @staticmethod

    def _create_from(

        model: nn.Module, disable_autograd_tracking: bool = False

    ) -> tuple["FunctionalModuleWithBuffers", tuple[Tensor, ...], tuple[Tensor, ...]]:

                                                                          

        model_copy = copy.deepcopy(model)

        params, param_names, param_names_map = extract_weights(model_copy)

        buffers, buffer_names, buffer_names_map = extract_buffers(model_copy)

        if disable_autograd_tracking:

            for param in params:

                param.requires_grad_(False)

        return (

            FunctionalModuleWithBuffers(

                model_copy, param_names, buffer_names, param_names_map, buffer_names_map

            ),

            params,

            buffers,

        )



    def forward(

        self, params: Iterable[Tensor], buffers: Iterable[Tensor], *args, **kwargs

    ) -> Any:

                                                                   

        old_state = _swap_state(

            self.stateless_model,

            self.all_names_map,

            tuple(params) + tuple(buffers),

        )

        try:

            return self.stateless_model(*args, **kwargs)

        finally:

                                                             

            _swap_state(self.stateless_model, self.all_names_map, old_state)





class FunctionalModule(nn.Module):

    



    def __init__(

        self,

        stateless_model: nn.Module,

        param_names: tuple[str, ...],

        names_map: dict[str, list[str]],

    ) -> None:

        super().__init__()

        self.stateless_model = stateless_model

        self.param_names = param_names

        self.names_map = names_map



    @staticmethod

    def _create_from(

        model: nn.Module, disable_autograd_tracking: bool = False

    ) -> tuple["FunctionalModule", tuple[Tensor, ...]]:

                                                                          

        model_copy = copy.deepcopy(model)

        params, param_names, names_map = extract_weights(model_copy)

        if disable_autograd_tracking:

            for param in params:

                param.requires_grad_(False)

        return FunctionalModule(model_copy, param_names, names_map), params



    def forward(self, params: Iterable[Tensor], *args, **kwargs) -> Any:

                                                                   

        old_state = _swap_state(self.stateless_model, self.names_map, params)

        try:

            return self.stateless_model(*args, **kwargs)

        finally:

                                                             

            _swap_state(self.stateless_model, self.names_map, old_state)





def make_functional(

    model: nn.Module, disable_autograd_tracking: bool = False

) -> tuple[FunctionalModule, tuple[Tensor, ...]]:

    

    buffers = list(model.buffers())

    if len(buffers) > 0:

        raise RuntimeError(

            "make_functional(model): `model` has buffers. Please use "

            "make_functional_with_buffers(model) instead."

        )

    return FunctionalModule._create_from(

        model, disable_autograd_tracking=disable_autograd_tracking

    )





def make_functional_with_buffers(

    model: nn.Module, disable_autograd_tracking: bool = False

) -> tuple[FunctionalModuleWithBuffers, tuple[Tensor, ...], tuple[Tensor, ...]]:

    

    return FunctionalModuleWithBuffers._create_from(

        model, disable_autograd_tracking=disable_autograd_tracking

    )





def transpose_stack(

    tuple_of_tuple_of_tensors: tuple[tuple[Tensor, ...], ...],

) -> tuple[Tensor, ...]:

    tuple_of_tuple_of_tensors = tuple(zip(*tuple_of_tuple_of_tensors))

    results = tuple(

        torch.stack(shards).detach() for shards in tuple_of_tuple_of_tensors

    )

    return results





def combine_state_for_ensemble(

    models: Sequence[nn.Module],

) -> tuple[FunctionalModuleWithBuffers, tuple[Tensor, ...], tuple[Tensor, ...]]:

    

    if len(models) == 0:

        raise RuntimeError(

            "combine_state_for_ensemble: Expected at least one model, got 0."

        )

    if not (all(m.training for m in models) or all(not m.training for m in models)):

        raise RuntimeError(

            "combine_state_for_ensemble: Expected all models to "

            "have the same training/eval mode."

        )

    model0_typ = type(models[0])

    if not all(type(m) == model0_typ for m in models):

        raise RuntimeError(

            "combine_state_for_ensemble: Expected all models to be of the same class."

        )

    funcs, params, buffers = zip(

        *[make_functional_with_buffers(model) for model in models]

    )

    params = transpose_stack(params)

    buffers = transpose_stack(buffers)

    return funcs[0], params, buffers





def functional_init(

    model_class: type[nn.Module],

    ensemble_shape: Union[tuple[()], tuple[int]] = (),

    device: torch.types.Device = "cpu",

):

    def wrapped(*args, **kwargs):

        if len(ensemble_shape) >= 2:

            raise ValueError("NYI: ensemble_shape with more than 1 element")

        if len(ensemble_shape) == 0:

            model = model_class(*args, **kwargs).to(device)

            return make_functional_deprecated_v1(model)

        num_models = ensemble_shape[0]                      

        if num_models <= 0:

            raise ValueError(f"num_models {num_models} should be > 0")

                                               

        models = tuple(

            model_class(*args, **kwargs).to(device) for _ in range(num_models)

        )

        _, fn, names = make_functional_deprecated_v1(model_class(*args, **kwargs))

        weights = tuple(make_functional_deprecated_v1(model)[0] for model in models)

        weights = tuple(zip(*weights))

        weights = tuple(torch.stack(shards).detach() for shards in weights)

        return weights, fn, names



    return wrapped





def functional_init_with_buffers(

    model_class: type[nn.Module],

    ensemble_shape: Union[tuple[()], tuple[int]] = (),

    device: torch.types.Device = "cpu",

):

    def wrapped(*args, **kwargs):

        if len(ensemble_shape) >= 2:

            raise ValueError("NYI: ensemble_shape with more than 1 element")

        if len(ensemble_shape) == 0:

            model = model_class(*args, **kwargs).to(device)

            return make_functional_deprecated_v1(model)

        num_models = ensemble_shape[0]                      

        if num_models <= 0:

            raise ValueError(f"num_models {num_models} should be > 0")

                                               

        models = tuple(

            model_class(*args, **kwargs).to(device) for _ in range(num_models)

        )

        (

            _,

            _,

            fn,

            weight_names,

            buffer_names,

        ) = make_functional_with_buffers_deprecated_v1(model_class(*args, **kwargs))

        weights, buffers = zip(

            *tuple(

                make_functional_with_buffers_deprecated_v1(model)[:2]

                for model in models

            )

        )

        weights = tuple(zip(*weights))

        weights = tuple(torch.stack(shards).detach() for shards in weights)

        buffers = tuple(zip(*buffers))

        buffers = tuple(torch.stack(shards).detach() for shards in buffers)

        return weights, buffers, fn, weight_names, buffer_names



    return wrapped

