                          

import importlib

import math

import unittest

import warnings



import torch

import torch.nn as nn

from torch.ao.pruning._experimental.data_scheduler.base_data_scheduler import (

    BaseDataScheduler,

)

from torch.ao.pruning._experimental.data_sparsifier.base_data_sparsifier import (

    SUPPORTED_TYPES,

)

from torch.ao.pruning._experimental.data_sparsifier.data_norm_sparsifier import (

    DataNormSparsifier,

)

from torch.ao.pruning._experimental.data_sparsifier.lightning.callbacks._data_sparstity_utils import (

    _get_valid_name,

)

from torch.ao.pruning._experimental.data_sparsifier.lightning.callbacks.data_sparsity import (

    PostTrainingDataSparsity,

    TrainingAwareDataSparsity,

)

from torch.nn.utils.parametrize import is_parametrized

from torch.testing._internal.common_utils import run_tests, TestCase





class DummyModel(nn.Module):

    def __init__(self, iC: int, oC: list[int]):

        super().__init__()

        self.linears = nn.Sequential()

        i = iC

        for idx, c in enumerate(oC):

            self.linears.append(nn.Linear(i, c, bias=False))

            if idx < len(oC) - 1:

                self.linears.append(nn.ReLU())

            i = c





def _make_lightning_module(iC: int, oC: list[int]):

    import pytorch_lightning as pl                        



    class DummyLightningModule(pl.LightningModule):

        def __init__(self, ic: int, oC: list[int]):

            super().__init__()

            self.model = DummyModel(iC, oC)



        def forward(self):

            pass



    return DummyLightningModule(iC, oC)





class StepSLScheduler(BaseDataScheduler):

    



    def __init__(

        self,

        data_sparsifier,

        schedule_param="sparsity_level",

        step_size=1,

        gamma=2,

        last_epoch=-1,

        verbose=False,

    ):

        self.gamma = gamma

        self.step_size = step_size

        super().__init__(data_sparsifier, schedule_param, last_epoch, verbose)



    def get_schedule_param(self):

        if not self._get_sp_called_within_step:

            warnings.warn(

                "To get the last learning rate computed by the scheduler, "

                "please use `get_last_lr()`.",

                UserWarning,

            )

        data_groups = self.data_sparsifier.data_groups

        if (self.last_epoch == 0) or (self.last_epoch % self.step_size != 0):

            return {

                name: config[self.schedule_param]

                for name, config in data_groups.items()

            }



        return {

            name: config[self.schedule_param] * self.gamma

            for name, config in data_groups.items()

        }





class TestPostTrainingCallback(TestCase):

    def _check_on_fit_end(self, pl_module, callback, sparsifier_args):

        

        callback.on_fit_end(42, pl_module)                       



                                 

        for key, value in sparsifier_args.items():

            assert callback.data_sparsifier.defaults[key] == value



                                                                       

        for name, param in pl_module.model.named_parameters():

            valid_name = _get_valid_name(name)

            if type(param) not in SUPPORTED_TYPES:

                assert valid_name not in callback.data_sparsifier.state

                assert valid_name not in callback.data_sparsifier.data_groups

                continue

            assert valid_name in callback.data_sparsifier.data_groups

            assert valid_name in callback.data_sparsifier.state



            mask = callback.data_sparsifier.get_mask(name=valid_name)



                                                            

            assert (1.0 - mask.float().mean()) > 0.0



                                                                                                   

            sparsified_data = callback.data_sparsifier.get_data(

                name=valid_name, return_original=False

            )

            assert torch.all(

                sparsified_data[sparsified_data != 0] == param[sparsified_data != 0]

            )



    @unittest.skipIf(

        not importlib.util.find_spec("pytorch_lightning"), "No pytorch_lightning"

    )

    def test_post_training_callback(self):

        sparsifier_args = {

            "sparsity_level": 0.5,

            "sparse_block_shape": (1, 4),

            "zeros_per_block": 4,

        }

        callback = PostTrainingDataSparsity(DataNormSparsifier, sparsifier_args)

        pl_module = _make_lightning_module(100, [128, 256, 16])



        self._check_on_fit_end(pl_module, callback, sparsifier_args)





class TestTrainingAwareCallback(TestCase):

    



    def _check_on_train_start(

        self, pl_module, callback, sparsifier_args, scheduler_args

    ):

        



        callback.on_train_start(42, pl_module)                       



                                               

        assert (

            callback.data_scheduler is not None and callback.data_sparsifier is not None

        )



                                          

        for key, value in sparsifier_args.items():

            assert callback.data_sparsifier.defaults[key] == value



                                         

        for key, value in scheduler_args.items():

            assert getattr(callback.data_scheduler, key) == value



    def _simulate_update_param_model(self, pl_module):

        

        for _, param in pl_module.model.named_parameters():

            param.data = param + 1



    def _check_on_train_epoch_start(self, pl_module, callback):

        

                                                                         

        callback.on_train_epoch_start(42, pl_module)

        if callback.data_sparsifier_state_dict is None:

            return



        data_sparsifier_state_dict = callback.data_sparsifier.state_dict()



                                   

        container_obj1 = data_sparsifier_state_dict["_container"]

        container_obj2 = callback.data_sparsifier_state_dict["_container"]

        assert len(container_obj1) == len(container_obj2)

        for key, value in container_obj2.items():

            assert key in container_obj1

            assert torch.all(value == container_obj1[key])



                               

        state_obj1 = data_sparsifier_state_dict["state"]

        state_obj2 = callback.data_sparsifier_state_dict["state"]

        assert len(state_obj1) == len(state_obj2)

        for key, value in state_obj2.items():

            assert key in state_obj1

            assert "mask" in value and "mask" in state_obj1[key]

            assert torch.all(value["mask"] == state_obj1[key]["mask"])



                                  

        data_grp1 = data_sparsifier_state_dict["data_groups"]

        data_grp2 = callback.data_sparsifier_state_dict["data_groups"]

        assert len(data_grp1) == len(data_grp2)

        for key, value in data_grp2.items():

            assert key in data_grp1

            assert value == data_grp1[key]



    def _check_on_train_epoch_end(self, pl_module, callback):

        

        callback.on_train_epoch_end(42, pl_module)

        data_scheduler = callback.data_scheduler

        base_sl = data_scheduler.base_param



        for name, _ in pl_module.model.named_parameters():

            valid_name = _get_valid_name(name)

            mask = callback.data_sparsifier.get_mask(name=valid_name)



                                   

            assert (1.0 - mask.float().mean()) > 0                                



            last_sl = data_scheduler.get_last_param()

            last_epoch = data_scheduler.last_epoch



                                                

            log_last_sl = math.log(last_sl[valid_name])

            log_actual_sl = math.log(

                base_sl[valid_name] * (data_scheduler.gamma**last_epoch)

            )

            assert log_last_sl == log_actual_sl



    def _check_on_train_end(self, pl_module, callback):

        

        callback.on_train_end(42, pl_module)



                                                 

        for name, _ in pl_module.model.named_parameters():

            valid_name = _get_valid_name(name)

            assert not is_parametrized(callback.data_sparsifier._continer, valid_name)



    @unittest.skipIf(

        not importlib.util.find_spec("pytorch_lightning"), "No pytorch_lightning"

    )

    def test_train_aware_callback(self):

        sparsifier_args = {

            "sparsity_level": 0.5,

            "sparse_block_shape": (1, 4),

            "zeros_per_block": 4,

        }

        scheduler_args = {"gamma": 2, "step_size": 1}



        callback = TrainingAwareDataSparsity(

            data_sparsifier_class=DataNormSparsifier,

            data_sparsifier_args=sparsifier_args,

            data_scheduler_class=StepSLScheduler,

            data_scheduler_args=scheduler_args,

        )



        pl_module = _make_lightning_module(100, [128, 256, 16])



                                                           

        self._check_on_train_start(pl_module, callback, sparsifier_args, scheduler_args)



        num_epochs = 5

        for _ in range(0, num_epochs):

            self._check_on_train_epoch_start(pl_module, callback)

            self._simulate_update_param_model(pl_module)

            self._check_on_train_epoch_end(pl_module, callback)





if __name__ == "__main__":

    run_tests()

