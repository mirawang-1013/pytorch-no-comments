                          

import functools

import inspect

from enum import Enum



import torch





class _SnapshotState(Enum):

    



    NotStarted = 0

    Restored = 1

    Iterating = 2





def _simplify_obj_name(obj) -> str:

    

    if inspect.isfunction(obj):

        return obj.__name__

    else:

        return repr(obj)





def _strip_datapipe_from_name(name: str) -> str:

    return name.replace("IterDataPipe", "").replace("MapDataPipe", "")





def _generate_input_args_string(obj):

    

    signature = inspect.signature(obj.__class__)

    input_param_names = set(signature.parameters.keys())

    result = []

    for name, value in inspect.getmembers(obj):

        if name in input_param_names:

            result.append((name, _simplify_obj_name(value)))

    return ", ".join([f"{name}={value}" for name, value in result])





def _generate_iterdatapipe_msg(datapipe, simplify_dp_name: bool = False):

    output_string = (

        f"{datapipe.__class__.__name__}({_generate_input_args_string(datapipe)})"

    )

    if simplify_dp_name:

        output_string = _strip_datapipe_from_name(output_string)

    return output_string





def _gen_invalid_iterdatapipe_msg(datapipe):

    return (

        "This iterator has been invalidated because another iterator has been created "

        f"from the same IterDataPipe: {_generate_iterdatapipe_msg(datapipe)}\n"

        "This may be caused multiple references to the same IterDataPipe. We recommend "

        "using `.fork()` if that is necessary."

    )





_feedback_msg = (

    "\nFor feedback regarding this single iterator per IterDataPipe constraint, feel free "

    "to comment on this issue: https://github.com/pytorch/data/issues/45."

)





def _check_iterator_valid(datapipe, iterator_id, next_method_exists=False) -> None:

    

    if next_method_exists:

                                                                                   

                                                                                             

                                                                           

        if datapipe._valid_iterator_id is not None and datapipe._valid_iterator_id != 0:

            extra_msg = "\nNote that this exception is raised inside your IterDataPipe's a `__next__` method"

            raise RuntimeError(

                _gen_invalid_iterdatapipe_msg(datapipe) + extra_msg + _feedback_msg

            )

    elif (

        hasattr(datapipe, "_is_child_datapipe") and datapipe._is_child_datapipe is True

    ):

        if hasattr(datapipe, "_check_valid_iterator_id"):

            if not datapipe._check_valid_iterator_id(iterator_id):

                raise RuntimeError(

                    "This iterator has been invalidated, because a new iterator has been created "

                    f"from one of the ChildDataPipes of "

                    f"{_generate_iterdatapipe_msg(datapipe.main_datapipe)}."

                    + _feedback_msg

                )

        else:

            raise RuntimeError(

                "ChildDataPipe must have method `_check_valid_iterator_id`."

            )

    elif datapipe._valid_iterator_id != iterator_id:

        raise RuntimeError(_gen_invalid_iterdatapipe_msg(datapipe) + _feedback_msg)





def _set_datapipe_valid_iterator_id(datapipe):

    

    if hasattr(datapipe, "_is_child_datapipe") and datapipe._is_child_datapipe is True:

        if hasattr(datapipe, "_set_main_datapipe_valid_iterator_id"):

            datapipe._set_main_datapipe_valid_iterator_id()                                                         

        else:

            raise RuntimeError(

                "ChildDataPipe must have method `_set_main_datapipe_valid_iterator_id`."

            )

    else:

        if datapipe._valid_iterator_id is None:

            datapipe._valid_iterator_id = 0

        else:

            datapipe._valid_iterator_id += 1

        datapipe.reset()

    return datapipe._valid_iterator_id





def hook_iterator(namespace):

    



    def profiler_record_fn_context(datapipe):

        if not hasattr(datapipe, "_profile_name"):

            datapipe._profile_name = _generate_iterdatapipe_msg(

                datapipe, simplify_dp_name=True

            )

        return torch.autograd.profiler.record_function(datapipe._profile_name)



    class IteratorDecorator:

        



        def __init__(self, iterator, datapipe, iterator_id, has_next_method):

            self.iterator = iterator

            self.datapipe = datapipe

            self.iterator_id = iterator_id

            self._profiler_enabled = torch.autograd._profiler_enabled()

                                                                              

            self.self_and_has_next_method = (

                self.iterator is self.datapipe and has_next_method

            )



        def __iter__(self):

            return self



        def _get_next(self):

            

            _check_iterator_valid(self.datapipe, self.iterator_id)

            result = next(self.iterator)

            if not self.self_and_has_next_method:

                self.datapipe._number_of_samples_yielded += 1

            return result



        def __next__(self):

                                                                                  

                                                             

            if self._profiler_enabled:

                with profiler_record_fn_context(self.datapipe):

                    return self._get_next()

            else:                                                                          

                return self._get_next()



        def __getattr__(self, name):

            return getattr(self.iterator, name)



    func = namespace["__iter__"]



                                                          

    if inspect.isgeneratorfunction(func):



        @functools.wraps(func)

        def wrap_generator(*args, **kwargs):

            gen = func(*args, **kwargs)

            datapipe = args[0]

            if datapipe._fast_forward_iterator:

                it = datapipe._fast_forward_iterator

                datapipe._fast_forward_iterator = None

                datapipe._snapshot_state = _SnapshotState.Iterating

                while True:

                    try:

                        yield next(it)

                    except StopIteration:

                        return

            iterator_id = _set_datapipe_valid_iterator_id(

                datapipe

            )                                            

            _profiler_enabled = torch.autograd._profiler_enabled()

            try:

                if _profiler_enabled:

                    with profiler_record_fn_context(datapipe):

                        response = gen.send(None)

                else:

                    response = gen.send(None)



                while True:

                    datapipe._number_of_samples_yielded += 1

                    request = yield response

                                                                       

                    if _profiler_enabled:

                        with profiler_record_fn_context(datapipe):

                            _check_iterator_valid(datapipe, iterator_id)

                            response = gen.send(request)

                    else:                                                                          

                        _check_iterator_valid(datapipe, iterator_id)

                        response = gen.send(request)

            except StopIteration:

                return

            except Exception as e:

                                                                                               

                                                                          

                datapipe = args[0]

                msg = "thrown by __iter__ of"

                single_iterator_msg = "single iterator per IterDataPipe constraint"

                if hasattr(e.args, "__len__"):

                    full_msg = f"{msg} {datapipe.__class__.__name__}({_generate_input_args_string(datapipe)})"

                    if len(e.args) == 0 or not isinstance(

                        e.args[0], str

                    ):                                         

                        e.args = (f"\nThis exception is {full_msg}",)

                    elif msg not in e.args[0] and single_iterator_msg not in e.args[0]:

                        e.args = (

                            e.args[0] + f"\nThis exception is {full_msg}",

                        ) + e.args[1:]

                raise



        namespace["__iter__"] = wrap_generator

    else:                                                            

                                                                             

                                                       

        if "__next__" in namespace:                                                 

            next_func = namespace["__next__"]



            @functools.wraps(next_func)

            def wrap_next(*args, **kwargs):

                datapipe = args[0]

                if torch.autograd._profiler_enabled():

                    with profiler_record_fn_context(datapipe):

                        result = next_func(*args, **kwargs)

                else:

                    result = next_func(*args, **kwargs)

                datapipe._number_of_samples_yielded += 1

                return result



            namespace["__next__"] = wrap_next



                                                                                                                  

                                                                                

                                                                     

                                                                 



                                                                                                                   

        @functools.wraps(func)

        def wrap_iter(*args, **kwargs):

            iter_ret = func(*args, **kwargs)

            datapipe = args[0]

            datapipe._snapshot_state = _SnapshotState.Iterating

            if datapipe._fast_forward_iterator:

                iter_ret = datapipe._fast_forward_iterator

                datapipe._fast_forward_iterator = None

                return iter_ret

            iterator_id = _set_datapipe_valid_iterator_id(

                datapipe

            )                                            

            return IteratorDecorator(

                iter_ret, datapipe, iterator_id, "__next__" in namespace

            )



        namespace["__iter__"] = wrap_iter

