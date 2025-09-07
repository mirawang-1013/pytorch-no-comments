                          

r"""Contains definitions of the methods used by the _BaseDataLoaderIter to put fetched tensors into pinned memory.

These **needs** to be in global scope since Py2 doesn't support serializing
static methods.
"""



import collections

import copy

import queue



import torch

from torch._utils import ExceptionWrapper



from . import MP_STATUS_CHECK_INTERVAL





def _pin_memory_loop(in_queue, out_queue, device_id, done_event, device):

                                                                            

                              

    torch.set_num_threads(1)



    torch.multiprocessing._set_thread_name("pt_data_pin")

    torch.accelerator.set_device_index(device_id)



    def do_one_step():

        try:

            r = in_queue.get(timeout=MP_STATUS_CHECK_INTERVAL)

        except queue.Empty:

            return

        idx, data = r

        if not done_event.is_set() and not isinstance(data, ExceptionWrapper):

            try:

                data = pin_memory(data, device)

            except Exception:

                data = ExceptionWrapper(

                    where=f"in pin memory thread for device {device_id}"

                )

            r = (idx, data)

        while not done_event.is_set():

            try:

                out_queue.put(r, timeout=MP_STATUS_CHECK_INTERVAL)

                break

            except queue.Full:

                continue



                                                                                

                             

    while not done_event.is_set():

                                                                        

                     

        do_one_step()





def pin_memory(data, device=None):

    if isinstance(data, torch.Tensor):

        return data.pin_memory(device)

    elif isinstance(data, (str, bytes)):

        return data

    elif isinstance(data, collections.abc.Mapping):

        try:

            if isinstance(data, collections.abc.MutableMapping):

                                                                               

                                                                   

                                                                               

                clone = copy.copy(data)

                clone.update(

                    {k: pin_memory(sample, device) for k, sample in data.items()}

                )

                return clone

            else:

                return type(data)(

                    {k: pin_memory(sample, device) for k, sample in data.items()}

                )                          

        except TypeError:

                                                                           

                                      

            return {k: pin_memory(sample, device) for k, sample in data.items()}

    elif isinstance(data, tuple) and hasattr(data, "_fields"):              

        return type(data)(*(pin_memory(sample, device) for sample in data))

    elif isinstance(data, tuple):

        return [

            pin_memory(sample, device) for sample in data

        ]                            

    elif isinstance(data, collections.abc.Sequence):

        try:

            if isinstance(data, collections.abc.MutableSequence):

                                                                               

                                                                   

                                                                               

                clone = copy.copy(data)                          

                for i, item in enumerate(data):

                    clone[i] = pin_memory(item, device)

                return clone

            return type(data)([pin_memory(sample, device) for sample in data])                          

        except TypeError:

                                                                                     

                                                      

            return [pin_memory(sample, device) for sample in data]

    elif hasattr(data, "pin_memory"):

        return data.pin_memory()

    else:

        return data

