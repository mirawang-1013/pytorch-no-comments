                          

from collections import defaultdict

from copy import deepcopy

from typing import Any, Optional, TYPE_CHECKING



import pytorch_lightning as pl                        



from ._data_sparstity_utils import (

    _attach_model_to_data_sparsifier,

    _get_valid_name,

    _log_sparsified_level,

)





if TYPE_CHECKING:

    import torch





class PostTrainingDataSparsity(pl.callbacks.Callback):

    



    def __init__(self, data_sparsifier_class, data_sparsifier_args):

        super().__init__()

        self.data_sparsifier_class = data_sparsifier_class

        self.data_sparsifier_args = data_sparsifier_args

        self.data_sparsifier: Any = None

        self.sparsified: Optional[torch.nn.Module] = None



    def on_fit_end(self, trainer, pl_module) -> None:

        self.sparsified = deepcopy(pl_module.model).eval()

        self.data_sparsifier = self.data_sparsifier_class(**self.data_sparsifier_args)



        _attach_model_to_data_sparsifier(self.sparsified, self.data_sparsifier)



        self.data_sparsifier.step()



        self.data_sparsifier.squash_mask()                                          



        _log_sparsified_level(self.sparsified, self.data_sparsifier)





class TrainingAwareDataSparsity(pl.callbacks.Callback):

    



    def __init__(

        self,

        data_sparsifier_class,

        data_sparsifier_args,

        data_scheduler_class,

        data_scheduler_args,

    ):

        super().__init__()

                                 

        self.data_sparsifier_class = data_sparsifier_class

        self.data_sparsifier_args = data_sparsifier_args



                           

        self.data_scheduler_class = data_scheduler_class

        self.data_scheduler_args = data_scheduler_args



                

        self.data_sparsifier: Any = None

        self.data_scheduler: Any = None

        self.sparsified: Optional[torch.nn.Module] = None



        self.data_sparsifier_state_dict: Any = None



    def on_train_start(self, trainer, pl_module) -> None:

                           

        self.data_sparsifier = self.data_sparsifier_class(**self.data_sparsifier_args)

        self.sparsified = deepcopy(pl_module.model)



        _attach_model_to_data_sparsifier(

            self.sparsified, self.data_sparsifier

        )                                                 



                          

        args = deepcopy(self.data_scheduler_args)

        args["data_sparsifier"] = self.data_sparsifier

        self.data_scheduler = self.data_scheduler_class(**args)



    def on_train_epoch_start(self, trainer, pl_module):

        if self.data_sparsifier_state_dict is None:

            return                        



                                                

        self.data_sparsifier.load_state_dict(self.data_sparsifier_state_dict)



    def __create_config_based_on_state(self, pl_module):

        config: dict = defaultdict()

        if self.data_sparsifier_state_dict is None:

            return config

        for name, _ in pl_module.model.named_parameters():

            valid_name = _get_valid_name(name)

            config[valid_name] = self.data_sparsifier.data_groups[valid_name]



        return config



    def on_train_epoch_end(self, trainer, pl_module):

        self.sparsified = deepcopy(pl_module.model)

        config = self.__create_config_based_on_state(pl_module)



                                             

        _attach_model_to_data_sparsifier(

            self.sparsified, self.data_sparsifier, config=config

        )

        self.data_sparsifier.step()

        self.data_scheduler.step()



        self.data_sparsifier_state_dict = self.data_sparsifier.state_dict()



    def on_train_end(self, trainer, pl_module):

        self.data_sparsifier.squash_mask()

