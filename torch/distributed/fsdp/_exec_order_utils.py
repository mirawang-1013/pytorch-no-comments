                          

import itertools

import warnings

from enum import auto, Enum

from typing import Optional, Union



import torch

import torch.distributed as dist

import torch.distributed.fsdp._traversal_utils as traversal_utils

import torch.nn as nn

from torch.distributed.fsdp._common_utils import _FSDPState, _get_param_to_fqns

from torch.distributed.fsdp._flat_param import FlatParamHandle





class _ExecOrderWarnStatus(Enum):

    



    NONE = auto()                    

    WARNING = auto()                                                       

    WARNED = auto()                                    





class _ExecOrderData:

    



    def __init__(

        self,

        debug_level: dist.DebugLevel,

        backward_prefetch_limit: int,

        forward_prefetch_limit: int,

    ) -> None:

                                                                              

                                 

        self.handles_pre_forward_order: list[FlatParamHandle] = []

                                                                    

        self.handles_post_forward_order: list[Optional[FlatParamHandle]] = []

        self._iter = 0



                                                                              

                       

        self._backward_prefetch_limit = backward_prefetch_limit

        self._forward_prefetch_limit = forward_prefetch_limit



                                                        

        self._checking_order: bool = debug_level == dist.DebugLevel.DETAIL

        self.process_group: Optional[dist.ProcessGroup] = None

        self.world_size: Optional[int] = None

        self.all_handles: list[FlatParamHandle] = []

                                                 

        self.param_to_fqn: dict[nn.Parameter, list[str]] = {}

                                                          

        self.current_order_index = 0

        self.warn_status = _ExecOrderWarnStatus.NONE



    def init(

        self,

        state: _FSDPState,

        root_module: nn.Module,

        process_group: dist.ProcessGroup,

    ) -> None:

        

        self.process_group = process_group

        self.rank = process_group.rank()

        self.world_size = process_group.size()

                                                                              

        for handle in traversal_utils._get_fsdp_handles(root_module):

            index = len(self.all_handles)

            self.all_handles.append(handle)

            handle._handle_index = index

        self.param_to_fqn = _get_param_to_fqns(root_module)

                                                                              

                                                                          

                                                         



    @property

    def is_first_iter(self) -> bool:

        return self._iter == 0



    def get_handle_to_backward_prefetch(

        self,

        current_handle: FlatParamHandle,

    ) -> Optional[FlatParamHandle]:

        

        current_index = current_handle._post_forward_index

        if current_index is None:

            return None

        target_index = current_index - 1

        target_handle: Optional[FlatParamHandle] = None

        for _ in range(self._backward_prefetch_limit):

            if target_index < 0:

                break

            target_handle = self.handles_post_forward_order[target_index]

            target_index -= 1

        return target_handle



    def get_handle_to_forward_prefetch(

        self,

        current_handle: FlatParamHandle,

    ) -> Optional[FlatParamHandle]:

        

        current_index = current_handle._pre_forward_order_index

        if current_index is None:

            return None

        target_index = current_index + 1

        target_handle: Optional[FlatParamHandle] = None

        for _ in range(self._forward_prefetch_limit):

            if target_index >= len(self.handles_pre_forward_order):

                break

            target_handle = self.handles_pre_forward_order[target_index]

            target_index += 1

        return target_handle



    def record_post_forward(self, handle: Optional[FlatParamHandle]) -> None:

        

        if not handle:

            return

                                                      

        if handle._post_forward_index:

            self.handles_post_forward_order.append(handle)

            return

        index = len(self.handles_post_forward_order)

        handle._post_forward_index = index

        self.handles_post_forward_order.append(handle)



    def record_pre_forward(

        self, handle: Optional[FlatParamHandle], is_training: bool

    ) -> None:

        

        if not handle:

            return

        self._check_order(handle, is_training)

                                                                           

                                

        if not self.is_first_iter or handle._pre_forward_order_index is not None:

            return

        index = len(self.handles_pre_forward_order)

        handle._pre_forward_order_index = index

        self.handles_pre_forward_order.append(handle)



    def _check_order(self, handle: FlatParamHandle, is_training: bool) -> None:

        

                                                                               

                                                                      

        if not is_training or not self._checking_order:

            return

        if self.is_first_iter:

            msg_prefix = "Forward order differs across ranks:"

            optional_local_indices: tuple[Optional[int], ...] = (

                self._get_handle_indices(handle)

            )

            device = handle.device                            

            num_valid_indices = sum(

                (index is not None) for index in optional_local_indices

            )

            tensor_kwargs: dict[str, Union[torch.dtype, torch.device]] = {

                "dtype": torch.int32,

                "device": device,

            }

            world_num_valid_indices = torch.zeros(self.world_size, **tensor_kwargs)                                         

            local_num_valid_indices = torch.tensor([num_valid_indices], **tensor_kwargs)                                         

            dist.all_gather_into_tensor(

                world_num_valid_indices,

                local_num_valid_indices,

                group=self.process_group,

            )

                                                                              

            world_num_valid_indices = world_num_valid_indices.cpu()

                                                                        

                        

                                                                           

                                                                        

            assert self.world_size is not None        

            if not torch.distributed._functional_collectives.is_torchdynamo_compiling():

                                                                                  

                                                 

                                                                  

                for (r1, n1), (r2, n2) in itertools.combinations(

                    (

                        (rank, world_num_valid_indices[rank])

                        for rank in range(self.world_size)

                    ),

                    2,

                ):

                    if n1 != n2:

                        raise RuntimeError(

                            f"{msg_prefix} rank {r1} is all-gathering {n1} parameters "

                            f"while rank {r2} is all-gathering {n2} parameters"

                        )

            world_indices = torch.zeros(                               

                self.world_size * num_valid_indices, **tensor_kwargs

            )

            local_indices = torch.tensor(optional_local_indices, **tensor_kwargs)                          

            dist.all_gather_into_tensor(

                world_indices, local_indices, group=self.process_group

            )

                                                                              

            world_indices = world_indices.cpu()

                                                                               

            if not torch.distributed._functional_collectives.is_torchdynamo_compiling():

                                                                                  

                                                 

                                                                  

                for (r1, i1), (r2, i2) in itertools.combinations(

                    (

                        (

                            rank,

                            world_indices[

                                rank * num_valid_indices : (rank + 1)

                                * num_valid_indices

                            ],

                        )

                        for rank in range(self.world_size)

                    ),

                    2,

                ):

                    if i1 != i2:

                        r1_param_names = self._get_names_from_handle_indices(i1)

                        r2_param_names = self._get_names_from_handle_indices(i2)

                        raise RuntimeError(

                            f"{msg_prefix} rank {r1} is all-gathering parameters "

                            f"for {r1_param_names} while rank {r2} is all-gathering "

                            f"parameters for {r2_param_names}"

                        )

        else:

                                                                           

                                                               

            if self.warn_status == _ExecOrderWarnStatus.WARNED:

                return

            msg_prefix = None                                   

            if self.current_order_index >= len(self.handles_pre_forward_order):

                                                                               

                msg_prefix = (

                    "Expected to not all-gather any more parameters in the "

                    "forward but trying to all-gather parameters for "

                )

            else:

                expected_handle = self.handles_pre_forward_order[

                    self.current_order_index

                ]

                if expected_handle != handle:

                    expected_param_names = self._get_names_from_handles(expected_handle)

                    msg_prefix = (

                        f"Expected to all-gather for {expected_param_names} "

                        "but trying to all-gather parameters for "

                    )

            if msg_prefix is not None:

                param_names = self._get_names_from_handles(handle)

                msg_suffix = (

                    f"{param_names}"

                    if param_names

                    else "a newly-added parameter since construction time"

                )

                warnings.warn(

                    "Forward order differs from that of the first iteration "

                    f"on rank {self.rank}. Collectives are unchecked and may "

                    f"give incorrect results or hang.\n{msg_prefix}{msg_suffix}"

                )

                self.warn_status = _ExecOrderWarnStatus.WARNING

            self.current_order_index += 1



    def _get_handle_indices(

        self,

        handle: FlatParamHandle,

    ) -> tuple[Optional[int], ...]:

        

        indices: list[Optional[int]] = []

        if handle:

            indices.append(handle._handle_index)

        return tuple(indices)



    def _get_names_from_handle_indices(

        self,

        handle_indices: tuple[int, ...],

    ) -> list[list[str]]:

        

        fqns: list[list[str]] = []

        for index in handle_indices:

            if index is None or index < 0 or index >= len(self.all_handles):

                continue

            handle = self.all_handles[index]

            flat_param = handle.flat_param

            fqns.append(self.param_to_fqn[flat_param])

        return fqns



    def _get_names_from_handles(

        self,

        handle: FlatParamHandle,

    ) -> list[list[str]]:

        

        fqns: list[list[str]] = []

        if handle:

            flat_param = handle.flat_param

            if flat_param in self.param_to_fqn:

                fqns.append(self.param_to_fqn[flat_param])

        return fqns



    def next_iter(self):

        

        self._iter += 1

        self.handles_post_forward_order.clear()

        if self._checking_order:

            self.current_order_index = 0

            if self.warn_status == _ExecOrderWarnStatus.WARNING:

                self.warn_status = _ExecOrderWarnStatus.WARNED

