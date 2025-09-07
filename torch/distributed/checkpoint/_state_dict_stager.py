                          

import types

import warnings

import weakref

from copyreg import dispatch_table

from typing import Any



import torch

import torch.cuda._pin_memory_utils as pin_memory_utils

from torch.storage import UntypedStorage

from torch.utils.weak import WeakIdKeyDictionary





class StateDictStager:

    



    def __init__(self, pin_memory: bool = False, share_memory: bool = False):

        if pin_memory and not torch.cuda.is_available():

            warnings.warn(

                "Ignoring pin_memory flag for checkpoint staging as pinning memory"

                "requires CUDA, but CUDA is not available. ",

                stacklevel=2,

            )

            self.pin_memory = False

        else:

            self.pin_memory = pin_memory

        self.share_memory = share_memory

                                                                                     

        self._cached_storage_mapping = WeakIdKeyDictionary()



        def _deepcopy_atomic(x, _):

            return x



        def _deepcopy_list(x, memo):

            y: list = []

            memo[id(x)] = y

            append = y.append

            for a in x:

                append(self.deepcopy_with_tensor_offload(a, memo))

            return y



        def _deepcopy_tuple(x, memo):

            y = [self.deepcopy_with_tensor_offload(a, memo) for a in x]

                                                                                       

                                                                                    

            try:

                return memo[id(x)]

            except KeyError:

                pass



                                                           

            for k, j in zip(x, y):

                if k is not j:

                                                                    

                    return tuple(y)



                                                        

            return x



        def _deepcopy_dict(x, memo):

            y: dict = {}

            memo[id(x)] = y

            for key, value in x.items():

                y[self.deepcopy_with_tensor_offload(key, memo)] = (

                    self.deepcopy_with_tensor_offload(value, memo)

                )

            return y



        def _deepcopy_method(x, memo):                         

            return type(x)(

                x.__func__, self.deepcopy_with_tensor_offload(x.__self__, memo)

            )



        d: dict[Any, Any] = {}

        self._deepcopy_dispatch = d

        d[type(None)] = _deepcopy_atomic

        d[int] = _deepcopy_atomic

        d[float] = _deepcopy_atomic

        d[bool] = _deepcopy_atomic

        d[complex] = _deepcopy_atomic

        d[bytes] = _deepcopy_atomic

        d[str] = _deepcopy_atomic

        d[types.CodeType] = _deepcopy_atomic

        d[type] = _deepcopy_atomic

        d[range] = _deepcopy_atomic

        d[types.BuiltinFunctionType] = _deepcopy_atomic

        d[types.FunctionType] = _deepcopy_atomic

        d[weakref.ref] = _deepcopy_atomic

        d[property] = _deepcopy_atomic

        d[types.MethodType] = _deepcopy_method

        d[dict] = _deepcopy_dict

        d[tuple] = _deepcopy_tuple

        d[list] = _deepcopy_list



    def _stage_untyped_storage(

        self, storage: UntypedStorage, non_blocking: bool = False

    ):

        

                                                    

        if storage in self._cached_storage_mapping:

            cached_storage = self._cached_storage_mapping[storage]

            assert cached_storage.size() == storage.size(), (

                "For async checkpointing,  We cache storages in DRAM and reuse them."

                "Cached storage size does not match original storage size."

                "This should never happen as we track the original storage weakref "

                "and clean up the cache storage. Please report this to PyTorch Distributed Checkpointing."

            )

                                                           

            cached_storage.copy_(storage, non_blocking=non_blocking)

            return cached_storage



                                

        if self.share_memory:

            new_storage = type(storage)._new_shared(storage.size(), device="cpu")

        else:

            new_storage = type(storage)(storage.size(), device="cpu")



        if self.pin_memory and new_storage.nbytes() > 0:

            pin_memory_utils.pin_memory(new_storage.data_ptr(), new_storage.nbytes())

                                                                                    

            f = weakref.finalize(

                new_storage, pin_memory_utils.unpin_memory, new_storage.data_ptr()

            )

                                                                    

                                        

            f.atexit = False



        new_storage.copy_(storage, non_blocking=non_blocking)



                                                                                                               

        self._cached_storage_mapping[storage] = new_storage

        return new_storage



    @torch.no_grad()

    def stage(

        self,

        state_dict: dict[str, Any],

        non_blocking: bool = False,

    ) -> dict[str, Any]:

        return self.deepcopy_with_tensor_offload(state_dict, non_blocking=non_blocking)



    def _offload_tensor(self, x, memo, non_blocking=False):

        

                                                                               

                                                 

        y = x.new_empty([] if x.data_ptr() != 0 else x.size(), device="cpu")



                                                                 

        d = id(x)

        memo[d] = y



        if type(x) is torch.Tensor or x.data_ptr() != 0:

                                                            

            untyped_storage = x.untyped_storage()

            copied_storage = self._stage_untyped_storage(

                untyped_storage, non_blocking=non_blocking

            )

                                                             

            y.set_(copied_storage, x.storage_offset(), x.size(), x.stride())



                                                   

        if hasattr(x, "__dict__"):

            for attr_name, attr_value in x.__dict__.items():

                setattr(

                    y,

                    attr_name,

                    self.deepcopy_with_tensor_offload(

                        attr_value, memo, non_blocking=non_blocking

                    ),

                )



        if hasattr(x, "__slots__"):

            for slot in x.__slots__:

                if hasattr(x, slot):

                    setattr(

                        y,

                        slot,

                        self.deepcopy_with_tensor_offload(

                            getattr(x, slot), memo, non_blocking=non_blocking

                        ),

                    )



        return y



    def close(self):

        

        self._cached_storage_mapping.clear()



    @torch.no_grad()

    def deepcopy_with_tensor_offload(self, x, memo=None, _nil=[], non_blocking=False):              

        

        if memo is None:

            memo = {}



        d = id(x)

        y = memo.get(d, _nil)

        if y is not _nil:

            return y



        cls = type(x)



                                                                  

        if isinstance(x, torch.Tensor):

            y = self._offload_tensor(x, memo, non_blocking=non_blocking)



                                                   

        copier = self._deepcopy_dispatch.get(cls)

        if copier is not None:

            y = copier(x, memo)

        else:

            if issubclass(cls, type):

                y = self._deepcopy_dispatch[type](x, memo)

            else:

                copier = getattr(x, "__deepcopy__", None)

                if copier is not None:

                    y = copier(memo)

                else:

                    reductor = dispatch_table.get(cls)

                    if reductor:

                        rv = reductor(x)

                    else:

                        reductor = getattr(x, "__reduce_ex__", None)

                        if reductor is not None:

                            rv = reductor(4)

                        else:

                            reductor = getattr(x, "__reduce__", None)

                            if reductor:

                                rv = reductor()

                            else:

                                raise RuntimeError(

                                    f"un(deep)copyable object of type {cls}"

                                )

                    if isinstance(rv, str):

                        y = x

                    else:

                        y = self._reconstruct(x, memo, *rv)



                                            

        if y is not x:

            memo[d] = y

            self._keep_alive(x, memo)                                           

        return y



    def _keep_alive(self, x, memo):

        

        try:

            memo[id(memo)].append(x)

        except KeyError:

                                            

            memo[id(memo)] = [x]



    def _reconstruct(

        self, x, memo, func, args, state=None, listiter=None, dictiter=None

    ):

        deep = memo is not None

        if deep and args:

            args = (self.deepcopy_with_tensor_offload(arg, memo) for arg in args)

        y = func(*args)

        if deep:

            memo[id(x)] = y



        if state is not None:

            if deep:

                state = self.deepcopy_with_tensor_offload(state, memo)

            if hasattr(y, "__setstate__"):

                y.__setstate__(state)

            else:

                if isinstance(state, tuple) and len(state) == 2:

                    state, slotstate = state

                else:

                    slotstate = None

                if state is not None:

                    y.__dict__.update(state)

                if slotstate is not None:

                    for key, value in slotstate.items():

                        setattr(y, key, value)



        if listiter is not None:

            if deep:

                for item in listiter:

                    item = self.deepcopy_with_tensor_offload(item, memo)

                    y.append(item)

            else:

                for item in listiter:

                    y.append(item)

        if dictiter is not None:

            if deep:

                for key, value in dictiter:

                    key = self.deepcopy_with_tensor_offload(key, memo)

                    value = self.deepcopy_with_tensor_offload(value, memo)

                    y[key] = value

            else:

                for key, value in dictiter:

                    y[key] = value

        return y

