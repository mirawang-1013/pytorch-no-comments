                          

import abc

import warnings

import weakref

from functools import wraps



from torch.ao.pruning._experimental.data_sparsifier import BaseDataSparsifier





__all__ = ["BaseDataScheduler"]





class BaseDataScheduler:

    



    def __init__(

        self, data_sparsifier, schedule_param: str, last_epoch=-1, verbose=False

    ):

                           

        if not isinstance(data_sparsifier, BaseDataSparsifier):

            raise TypeError(

                f"{type(data_sparsifier).__name__} is not an instance of torch.ao.pruning.BaseDataSparsifier"

            )

        self.data_sparsifier = data_sparsifier

        self.schedule_param = schedule_param



                                                

        self.base_param = {

            name: config.get(schedule_param, None)

            for name, config in self.data_sparsifier.data_groups.items()

        }



        self.last_epoch = last_epoch



                                                                   

                                                                         

                             

        def with_counter(method):

            if getattr(method, "_with_counter", False):

                                                                        

                return method



                                                                         

                                

            instance_ref = weakref.ref(method.__self__)

                                                          

            func = method.__func__

            cls = instance_ref().__class__

            del method



            @wraps(func)

            def wrapper(*args, **kwargs):

                instance = instance_ref()

                instance._step_count += 1                            

                wrapped = func.__get__(instance, cls)

                return wrapped(*args, **kwargs)



                                                                               

                                                                           

            wrapper._with_counter = True                              

            return wrapper



        self.data_sparsifier.step = with_counter(self.data_sparsifier.step)                            

        self.data_sparsifier._step_count = 0                              

        self._step_count: int = 0

        self.verbose = verbose



                      

        self._get_sp_called_within_step: bool = False                            

        self.step()



    @abc.abstractmethod

    def get_schedule_param(self):

        

        raise NotImplementedError



    def __repr__(self):

        format_string = self.__class__.__name__ + " ("

        format_string += "\n"

        format_string += f"Data Sparsifier {self.data_sparsifier}\n"

        format_string += f"    {self.schedule_param}: {self.base_param}\n"

        format_string += ")"

        return format_string



    def state_dict(self):

        

        return {

            key: value

            for key, value in self.__dict__.items()

            if key != "data_sparsifier"

        }



    def load_state_dict(self, state_dict):

        

        self.__dict__.update(state_dict)



    def get_last_param(self):

        return self._last_param



    def step(self):

                                                                               

                                                         

        if self._step_count == 1:

            if not hasattr(self.data_sparsifier.step, "_with_counter"):

                warnings.warn(

                    "Seems like `data_sparsifier.step()` has been overridden after sparsity scheduler "

                    "initialization. Please, make sure to call `data_sparsifier.step()` before "

                    "`scheduler.step()`.",

                    UserWarning,

                )



                                                                                                

            elif self.data_sparsifier._step_count < 1:                              

                warnings.warn(

                    "Detected call of `scheduler.step()` before `data_sparsifier.step()`. "

                    "You have to make sure you run the data_sparsifier.step() BEFORE any "

                    "calls to the scheduler.step().",

                    UserWarning,

                )

        self._step_count += 1



        class _enable_get_sp_call:

            def __init__(self, o):

                self.o = o



            def __enter__(self):

                self.o._get_sp_called_within_step = True

                return self



            def __exit__(self, type, value, traceback):

                self.o._get_sp_called_within_step = False



        with _enable_get_sp_call(self):

            self.last_epoch += 1

            updated_scheduler_params = self.get_schedule_param()



        for name, param in updated_scheduler_params.items():

            self.data_sparsifier.data_groups[name][self.schedule_param] = param

            if self.verbose:

                print(f"Adjusting {self.schedule_param} for group {name} to {param}")



        self._last_param = {

            name: config.get(self.schedule_param, None)

            for name, config in self.data_sparsifier.data_groups.items()

        }

        self.data_sparsifier.enable_mask_update = True

