                          

import copy

import warnings

from collections import defaultdict

from typing import Any, Optional



import torch

from torch import nn

from torch.ao.pruning.sparsifier.utils import fqn_to_module, module_to_fqn





__all__ = ["ActivationSparsifier"]





class ActivationSparsifier:

    



    def __init__(

        self,

        model: nn.Module,

        aggregate_fn=None,

        reduce_fn=None,

        mask_fn=None,

        features=None,

        feature_dim=None,

        **sparse_config,

    ):

        self.model = model

        self.defaults: dict[str, Any] = defaultdict()

        self.defaults["sparse_config"] = sparse_config



                   

        self.defaults["aggregate_fn"] = aggregate_fn

        self.defaults["reduce_fn"] = reduce_fn

        self.defaults["mask_fn"] = mask_fn



                                         

        self.defaults["features"] = features

        self.defaults["feature_dim"] = feature_dim



        self.data_groups: dict[str, dict] = defaultdict(

            dict

        )                                                          



        self.state: dict[str, Any] = defaultdict(dict)                      



    @staticmethod

    def _safe_rail_checks(args):

        



                                                                     

        features, feature_dim = args["features"], args["feature_dim"]

        if features is not None:

            assert feature_dim is not None, "need feature dim to select features"



                                          

        fn_keys = ["aggregate_fn", "reduce_fn", "mask_fn"]

        for key in fn_keys:

            fn = args[key]

            assert callable(fn), "function should be callable"



    def _aggregate_hook(self, name):

        



                          

        feature_dim = self.data_groups[name]["feature_dim"]

        features = self.data_groups[name]["features"]

        agg_fn = self.data_groups[name]["aggregate_fn"]



        def hook(module, input) -> None:

            input_data = input[0]



            data = self.data_groups[name].get("data")                   

            if features is None:

                                                                   

                if data is None:

                    data = torch.zeros_like(input_data)

                    self.state[name]["mask"] = torch.ones_like(input_data)

                out_data = agg_fn(data, input_data)

            else:

                                                                           

                if data is None:

                    out_data = [

                        0 for _ in range(0, len(features))

                    ]                                     

                    self.state[name]["mask"] = [0 for _ in range(0, len(features))]

                else:

                    out_data = data          



                                                     

                for feature_idx in range(len(features)):

                                                                                         

                    feature_tensor = (

                        torch.Tensor([features[feature_idx]])

                        .long()

                        .to(input_data.device)

                    )

                    data_feature = torch.index_select(

                        input_data, feature_dim, feature_tensor

                    )

                    if data is None:

                        curr_data = torch.zeros_like(data_feature)

                        self.state[name]["mask"][feature_idx] = torch.ones_like(

                            data_feature

                        )

                    else:

                        curr_data = data[feature_idx]

                    out_data[feature_idx] = agg_fn(curr_data, data_feature)

            self.data_groups[name]["data"] = out_data



        return hook



    def register_layer(

        self,

        layer: nn.Module,

        aggregate_fn=None,

        reduce_fn=None,

        mask_fn=None,

        features=None,

        feature_dim=None,

        **sparse_config,

    ):

        

        name = module_to_fqn(self.model, layer)

        assert name is not None, "layer not found in the model"                



        if name in self.data_groups:                                       

            warnings.warn(

                "layer already attached to the sparsifier, deregistering the layer and registering with new config"

            )

            self.unregister_layer(name=name)



        local_args = copy.deepcopy(self.defaults)

        update_dict = {

            "aggregate_fn": aggregate_fn,

            "reduce_fn": reduce_fn,

            "mask_fn": mask_fn,

            "features": features,

            "feature_dim": feature_dim,

            "layer": layer,

        }

        local_args.update(

            (arg, val) for arg, val in update_dict.items() if val is not None

        )

        local_args["sparse_config"].update(sparse_config)



        self._safe_rail_checks(local_args)



        self.data_groups[name] = local_args

        agg_hook = layer.register_forward_pre_hook(self._aggregate_hook(name=name))



        self.state[name]["mask"] = (

            None                                                      

        )



                         

        self.data_groups[name]["hook"] = agg_hook



                                                                                

                            

        self.data_groups[name]["hook_state"] = "aggregate"                              



    def get_mask(self, name: Optional[str] = None, layer: Optional[nn.Module] = None):

        

        assert name is not None or layer is not None, (

            "Need at least name or layer obj to retrieve mask"

        )



        if name is None:

            assert layer is not None

            name = module_to_fqn(self.model, layer)

            assert name is not None, "layer not found in the specified model"



        if name not in self.state:

            raise ValueError("Error: layer with the given name not found")



        mask = self.state[name].get("mask", None)



        if mask is None:

            raise ValueError(

                "Error: shape unknown, call layer() routine at least once to infer mask"

            )

        return mask



    def unregister_layer(self, name):

        



                                   

        self.data_groups[name]["hook"].remove()



                                 

        self.state.pop(name)



                                  

        self.data_groups.pop(name)



    def step(self):

        

        with torch.no_grad():

            for name, configs in self.data_groups.items():

                data = configs["data"]

                self.update_mask(name, data, configs)



                self.data_groups[name].pop("data")                              



    def update_mask(self, name, data, configs):

        

        mask = self.get_mask(name)

        sparse_config = configs["sparse_config"]

        features = configs["features"]

        reduce_fn = configs["reduce_fn"]

        mask_fn = configs["mask_fn"]

        if features is None:

            data = reduce_fn(data)

            mask.data = mask_fn(data, **sparse_config)

        else:

            for feature_idx in range(len(features)):

                data_feature = reduce_fn(data[feature_idx])

                mask[feature_idx].data = mask_fn(data_feature, **sparse_config)



    def _sparsify_hook(self, name):

        

        mask = self.get_mask(name)

        features = self.data_groups[name]["features"]

        feature_dim = self.data_groups[name]["feature_dim"]



        def hook(module, input):

            input_data = input[0]

            if features is None:

                                           

                return input_data * mask

            else:

                                                

                for feature_idx in range(0, len(features)):

                    feature = (

                        torch.Tensor([features[feature_idx]])

                        .long()

                        .to(input_data.device)

                    )

                    sparsified = (

                        torch.index_select(input_data, feature_dim, feature)

                        * mask[feature_idx]

                    )

                    input_data.index_copy_(feature_dim, feature, sparsified)

                return input_data



        return hook



    def squash_mask(self, attach_sparsify_hook=True, **kwargs):

        

        for name, configs in self.data_groups.items():

                             

            configs["hook"].remove()

            configs.pop("hook")

            self.data_groups[name]["hook_state"] = "None"

            if attach_sparsify_hook:

                configs["hook"] = configs["layer"].register_forward_pre_hook(

                    self._sparsify_hook(name)

                )

            configs["hook_state"] = (

                "sparsify"                                              

            )



    def _get_serializable_data_groups(self):

        

        data_groups: dict[str, Any] = defaultdict()

        for name, config in self.data_groups.items():

            new_config = {

                key: value

                for key, value in config.items()

                if key not in ["hook", "layer"]

            }

            data_groups[name] = new_config

        return data_groups



    def _convert_mask(self, states_dict, sparse_coo=True):

        

        states = copy.deepcopy(states_dict)

        for state in states.values():

            if state["mask"] is not None:

                if isinstance(state["mask"], list):

                    for idx in range(len(state["mask"])):

                        if sparse_coo:

                            state["mask"][idx] = state["mask"][idx].to_sparse_coo()

                        else:

                            state["mask"][idx] = state["mask"][idx].to_dense()

                else:

                    if sparse_coo:

                        state["mask"] = state["mask"].to_sparse_coo()

                    else:

                        state["mask"] = state["mask"].to_dense()

        return states



    def state_dict(self) -> dict[str, Any]:

        

        data_groups = self._get_serializable_data_groups()

        state = self._convert_mask(self.state)

        return {"state": state, "data_groups": data_groups, "defaults": self.defaults}



    def load_state_dict(self, state_dict: dict[str, Any]) -> None:

        

        state = state_dict["state"]

        data_groups, defaults = state_dict["data_groups"], state_dict["defaults"]



        self.__set_state__(

            {"state": state, "data_groups": data_groups, "defaults": defaults}

        )



    def __get_state__(self) -> dict[str, Any]:

        data_groups = self._get_serializable_data_groups()

        state = self._convert_mask(self.state)

        return {

            "defaults": self.defaults,

            "state": state,

            "data_groups": data_groups,

        }



    def __set_state__(self, state: dict[str, Any]) -> None:

        state["state"] = self._convert_mask(

            state["state"], sparse_coo=False

        )                                

        self.__dict__.update(state)



                                                                 

        for name, config in self.data_groups.items():

                         

            layer = fqn_to_module(self.model, name)

            assert layer is not None                



                                                               

            if "hook_state" in config and config["hook_state"] == "aggregate":

                hook = layer.register_forward_pre_hook(self._aggregate_hook(name))



            elif "hook_state" in config and config["hook_state"] == "sparsify":

                hook = layer.register_forward_pre_hook(self._sparsify_hook(name))



            config["layer"] = layer

            config["hook"] = hook                                    



    def __repr__(self):

        format_string = self.__class__.__name__ + " ("

        for name, config in self.data_groups.items():

            format_string += "\n"

            format_string += "\tData Group\n"

            format_string += f"\t    name: {name}\n"

            for key in sorted(config.keys()):

                if key in ["data", "hook", "reduce_fn", "mask_fn", "aggregate_fn"]:

                    continue

                format_string += f"\t    {key}: {config[key]}\n"

        format_string += ")"

        return format_string

