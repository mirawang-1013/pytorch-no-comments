                          

                                                   

import logging

import operator

from abc import ABC, abstractmethod

from typing import Any, Callable, cast, Optional, Union



import torch

import torch.distributed as dist

import torch.fx as fx

import torch.nn as nn

from torch._subclasses.fake_tensor import FakeTensor

from torch.distributed.fsdp import FSDPModule, fully_shard

from torch.fx.node import Argument, map_aggregate

from torch.nn.parallel import DistributedDataParallel

from torch.utils._pytree import tree_map_only



from ._backward import stage_backward, stage_backward_input, stage_backward_weight

from ._debug import map_debug_info

from ._utils import flatten_args, PipeInfo, validate_tensors_metadata





__all__ = [

    "PipelineStage",

    "build_stage",

]



logger = logging.getLogger(__name__)





def _normalize_model_output_as_tuple(output: Any) -> tuple[Any]:

    

    if type(output) is list:

                                                                           

                               

        output = tuple(output)



                                                             

                     

    output_tuple = output if type(output) is tuple else (output,)

    return output_tuple





class _RootArgPlaceholder:

    



    def __init__(self, tensor):

        self.meta = tensor.to("meta")





class _RecvInfo:

    



    def __init__(

        self,

        input_name: str,

        source: int,

        buffer: torch.Tensor,

    ):

                            

        self.input_name = input_name

                                                 

        self.source = source

                                           

        self.buffer = buffer



    def __repr__(self):

        return f"_RecvInfo(input={self.input_name}, source={self.source}, shape={self.buffer.size()})"





                                                               

InputInfo = Union[_RecvInfo, _RootArgPlaceholder]





def _make_tensor_from_meta(

    example: Union[torch.Tensor, FakeTensor],

    device: torch.device,

) -> torch.Tensor:

    

    return torch.empty(

        example.size(),

        dtype=example.dtype,

        layout=example.layout,

        device=device,

    )





class _PipelineStageBase(ABC):

    



    def __init__(

        self,

        submodule: torch.nn.Module,

        stage_index: int,

        num_stages: int,

        device: torch.device,

        group: Optional[dist.ProcessGroup] = None,

        dw_builder: Optional[Callable[[], Callable[..., None]]] = None,

    ):

        

        super().__init__()

        if stage_index >= num_stages:

            raise ValueError(

                f"Stage index {stage_index} is out of range of {num_stages}"

            )



        self.submod = submodule

        self.stage_index = stage_index

        self.num_stages = num_stages

        self.device = device

        self.group = group



        self.dw_builder = dw_builder



                        

        self.backward_state: dict[int, tuple[Any, ...]] = {}



                                           

        self.dw_runner: dict[int, Callable[..., None]] = {}



                                                        

        self.group_rank = dist.get_rank(self.group)

        self.group_size = dist.get_world_size(self.group)

        if self.group_size > self.num_stages:

            raise RuntimeError(

                f"Pipeline group size {self.group_size} cannot be larger than number of stages {self.num_stages}"

            )



                         

        self._outputs_meta: Optional[tuple[torch.Tensor, ...]] = None

                                                          

        self.fwd_cache: dict[int, tuple[Any, list[torch.Tensor]]] = {}

                                                                

        self.bwd_cache: dict[int, tuple[Optional[torch.Tensor], ...]] = {}

                                                                   

        self.output_chunks: list[Any] = []



                                                                            

                                                 

        self.has_backward = False

                    

        self.log_prefix = f"[Stage {self.stage_index}]"



                       

        self.args_recv_info: dict[int, tuple[InputInfo, ...]] = {}

        self.act_send_info: dict[int, list] = {}



                                            

        self.grad_recv_info: dict = {}

        self.grad_send_info: Optional[list] = None



                                               

        self.chunks: Optional[int] = None

        self.stage_index_to_group_rank: dict[int, int] = {

            i: i % self.group_size for i in range(self.num_stages)

        }



    @property

    def has_backward(self) -> bool:

        

        return self._has_backward



    @has_backward.setter

    def has_backward(self, has_backward: bool):

        self._has_backward = has_backward



    @property

    def is_first(self):

        

        return self.stage_index == 0



    @property

    def is_last(self):

        

        return self.stage_index == self.num_stages - 1



    def _check_chunk_id(self, chunk_id: int):

        if self.chunks is None:

            raise RuntimeError(

                "Attempted to access chunk_id before chunks have been configured."

            )

        if chunk_id >= self.chunks:

            raise RuntimeError(

                f"Chunk id {chunk_id} is out of range [0, {self.chunks})"

            )



    def _configure_outputs_meta(self, outputs_meta: tuple[torch.Tensor, ...]):

        

        assert self._outputs_meta is None, (

            "Attempting to reconfigure output_meta, which is not supported"

        )

        self._outputs_meta = tuple(outputs_meta)                            



    def get_outputs_meta(self) -> tuple[torch.Tensor, ...]:

        

        assert self._outputs_meta is not None, (

            "Attempted to get_outputs_meta() without configuring output meta"

        )

        return self._outputs_meta



    def _create_grad_send_info(

        self,

        args_recv_info: tuple,

    ) -> list[Optional[int]]:

        

        grad_send_info: list[Optional[int]] = []



        def map_recv_to_send(a):

                                                                          

                                                                               

                                                                            

            if isinstance(a, _RecvInfo):

                grad_send_info.append(a.source)

                return a.source

            else:

                grad_send_info.append(None)

                return None



        map_aggregate(args_recv_info, map_recv_to_send)



        logger.debug("%s Grad send info: %s", self.log_prefix, grad_send_info)

        return grad_send_info



    @abstractmethod

    def _prepare_forward_infra(

        self,

        num_microbatches: int,

        args: tuple[Any, ...],

        kwargs: Optional[dict[str, Any]] = None,

    ) -> tuple[Any, ...]:

        raise NotImplementedError



    def _prepare_backward_infra(self, num_microbatches: int):

                                                             

        self.chunks = num_microbatches



        for mb_index in range(num_microbatches):

                                                             

            self.grad_recv_info[mb_index] = self._create_grad_recv_info(

                self.act_send_info

            )



    @abstractmethod

    def _create_grad_recv_info(

        self,

        act_send_info: dict,

    ) -> tuple[_RecvInfo, ...]:

        raise NotImplementedError



    def _get_recv_ops(

        self,

        recv_infos: tuple[InputInfo, ...],

    ) -> list[dist.P2POp]:

        

        ops: list[dist.P2POp] = []

        for info in recv_infos:

            if not isinstance(info, _RecvInfo):

                continue



            peer_rank = self.stage_index_to_group_rank[info.source]

            peer_global_rank = (

                peer_rank

                if self.group is None

                else dist.get_global_rank(self.group, peer_rank)

            )

            ops.append(

                dist.P2POp(dist.irecv, info.buffer, peer_global_rank, self.group)

            )



        return ops



    """[Note: V-schedule special case]

    V-Schedules have a special case where 2 stages with adjacent stage_id are on the same rank.

    ex: 2 ranks, 4 stages forms a simple V:
    rank0:  stage 0                   stage 3
    rank1:          stage 1  stage 2

    stage 0,1 and 2,3 communicate activations using send/recv as usual, but stage 1,2 do not need to
    use communication ops.  Instead, they should pass tensor data directly via function call.

    set_local_fwd_input and (get_local_bwd_output + set_local_bwd_input) facilitate this optimization, and
    should be called at the appropriate time during the pipeline schedule (after forward or backward execution).
    """



    def set_local_fwd_input(self, prev_stage_outputs: Any, mb_index: int) -> None:

        

        recv_infos: tuple[InputInfo, ...] = self.args_recv_info[mb_index]



                                                

        prev_stage_outputs = _normalize_model_output_as_tuple(prev_stage_outputs)



        for info, tensor in zip(recv_infos, prev_stage_outputs):

            assert isinstance(tensor, torch.Tensor), (

                f"expected tensor values as outputs from prev stage, got {type(tensor)}"

            )

            assert isinstance(info, _RecvInfo), (

                "set_local_Fwd_input should only be called on non-first stage, which should always have RecvInfo"

            )



                                                                                                                   

                                                                                                                     

                                                                                                              

                                                                                                                    

                                             

            info.buffer = tensor.detach().requires_grad_(True)



    def get_local_bwd_output(self, mb_index):

        

        assert self.has_backward, (

            "can't steal_bwd_input if this stage doesn't have backward"

        )

        assert not self.is_first, "can't get bwd output if this stage is first"



        self._check_chunk_id(mb_index)

        return self.bwd_cache.pop(mb_index)



    def set_local_bwd_input(

        self, next_stage_bwd_outputs: tuple[Optional[torch.Tensor], ...], mb_index: int

    ) -> None:

        

        assert isinstance(next_stage_bwd_outputs, tuple), (

            f"Expected tuple, got {type(next_stage_bwd_outputs)}"

        )



        assert self.has_backward, (

            "can't set bwd input if this stage doesn't have backward"

        )

        assert not self.is_last, "can't set bwd input if this stage is last"

        recv_infos = self.grad_recv_info[mb_index]

        for info, tensor in zip(recv_infos, next_stage_bwd_outputs):

            assert isinstance(tensor, torch.Tensor), (

                f"expected tensor values as outputs from prev stage, got {type(tensor)}"

            )

            assert isinstance(info, _RecvInfo), (

                f"Expected a recv info, got {type(info)}"

            )

            info.buffer = tensor



    def get_fwd_recv_ops(self, fwd_chunk_id: int) -> list[dist.P2POp]:

        

        recv_infos: tuple[InputInfo, ...] = self.args_recv_info[fwd_chunk_id]



        return self._get_recv_ops(recv_infos)



    def get_bwd_recv_ops(self, bwd_chunk_id: int) -> list[dist.P2POp]:

        

        if not self.has_backward or self.is_last:

            return []



        recv_infos = self.grad_recv_info[bwd_chunk_id]

        return self._get_recv_ops(recv_infos)



    def get_fwd_send_ops(self, fwd_chunk_id: int) -> list[dist.P2POp]:

        

        output_tuple, _ = self.fwd_cache[fwd_chunk_id]



        ops: list[dist.P2POp] = []



        for idx, out in enumerate(output_tuple):

            dst_stages = self.act_send_info[idx]

            for dst in dst_stages:

                if dst is None:

                    continue

                logger.debug(

                    "%s Sending tensor to Stage %s: %s",

                    self.log_prefix,

                    dst,

                    out.size(),

                )

                peer_rank = self.stage_index_to_group_rank[dst]

                peer_global_rank = (

                    peer_rank

                    if self.group is None

                    else dist.get_global_rank(self.group, peer_rank)

                )

                ops.append(dist.P2POp(dist.isend, out, peer_global_rank, self.group))



        return ops



    def get_bwd_send_ops(self, bwd_chunk_id: int) -> list[dist.P2POp]:

        

        if not self.has_backward or self.is_first:

            return []



        self._check_chunk_id(bwd_chunk_id)

                                      

        if self.grad_send_info is None:

                                                        

                                                               

                                                 

                                                              

            self.grad_send_info = self._create_grad_send_info(self.args_recv_info[0])



        ops: list[dist.P2POp] = []

        grads_input = self.bwd_cache.pop(bwd_chunk_id)

        for grad, grad_recv_stage in zip(grads_input, self.grad_send_info):

            if isinstance(grad, torch.Tensor) and grad_recv_stage is not None:

                logger.debug(

                    "%s Sending gradient to Stage %s: %s",

                    self.log_prefix,

                    grad_recv_stage,

                    grad.size(),

                )

                peer_rank = self.stage_index_to_group_rank[grad_recv_stage]

                peer_global_rank = (

                    peer_rank

                    if self.group is None

                    else dist.get_global_rank(self.group, peer_rank)

                )

                ops.append(dist.P2POp(dist.isend, grad, peer_global_rank, self.group))

            else:

                if not (grad is None and grad_recv_stage is None):

                    raise RuntimeError(

                        f"[{self.stage_index}] for chunk {bwd_chunk_id} has gradients {grad} "

                        f"and is expecting to send gradients to stage {grad_recv_stage}"

                    )

        return ops



    def clear_runtime_states(self) -> None:

        

                                                          

        self.fwd_cache.clear()

                                                                   

        self.output_chunks.clear()



                                                                                

                                                                         

                                                                               

                                       

        for recv_tuple in self.args_recv_info.values():                           

            for a in recv_tuple:                               

                if isinstance(a, _RecvInfo):

                                                                                                         

                                                                       

                    a.buffer.grad = None



    def _map_tensor_from_recv_info(

        self,

        recv_infos: tuple[InputInfo, ...],

    ):

        



        def get_recv_tensor(info):

            if isinstance(info, _RecvInfo):

                return info.buffer

            else:

                raise AssertionError(f"Expected _RecvInfo but got {type(info)}")



        return map_aggregate(cast(Argument, recv_infos), get_recv_tensor)



    def _retrieve_recv_activations(self, fwd_chunk_id: int):

        

        recv_infos = self.args_recv_info[fwd_chunk_id]

        activations = self._map_tensor_from_recv_info(recv_infos)

        return activations



    def _retrieve_recv_grads(

        self,

        bwd_chunk_id: int,

    ):

        

        recv_infos = self.grad_recv_info[bwd_chunk_id]

        grads = self._map_tensor_from_recv_info(recv_infos)

        return grads



    def forward_maybe_with_nosync(self, *args, **kwargs):

                                                                                

                                                  

        if isinstance(self.submod, DistributedDataParallel):

            with self.submod.no_sync():                          

                out_val = self.submod(*args, **kwargs)

        else:

            out_val = self.submod(*args, **kwargs)

        return out_val



    def scale_grads(self, grad_scale_factor: int) -> None:

        



                                                                                                   

                        

        if grad_scale_factor != 1:

            for p in self.submod.parameters():

                if p.grad is not None:

                    p.grad.div_(grad_scale_factor)



    def backward_maybe_with_nosync(

        self,

        backward_type,

        bwd_kwargs: dict,

        last_backward: bool = False,

    ) -> tuple[tuple[Optional[torch.Tensor], ...], Optional[list[dict[str, Any]]]]:

        



        def perform_backward(

            backward_type,

        ) -> Callable[

            [],

            tuple[tuple[Optional[torch.Tensor], ...], Optional[list[dict[str, Any]]]],

        ]:

            if backward_type == "full":

                return lambda: (

                    stage_backward(

                        bwd_kwargs["stage_output"],

                        bwd_kwargs["output_grads"],

                        bwd_kwargs["input_values"],

                    ),

                    None,

                )

            elif backward_type == "input":

                return lambda: stage_backward_input(

                    bwd_kwargs["stage_output"],

                    bwd_kwargs["output_grads"],

                    bwd_kwargs["input_values"],

                    self.submod.parameters(),

                )

            elif backward_type == "weight":

                return lambda: (

                    stage_backward_weight(

                        self.submod.parameters(), bwd_kwargs["param_groups"]

                    ),

                    None,

                )

            else:

                raise RuntimeError(f"Unknown backward type: {backward_type}")



                                     

        if isinstance(self.submod, DistributedDataParallel):

            if last_backward:

                                                            

                                                                                             

                self.submod.reducer.prepare_for_backward(                                      

                    list(

                        torch.nn.parallel.distributed._find_tensors(                              

                            bwd_kwargs["stage_output"]

                        )

                    )

                )

                result = perform_backward(backward_type)()

            else:

                with self.submod.no_sync():                          

                    result = perform_backward(backward_type)()

                                    

        elif isinstance(self.submod, FSDPModule):

            self.submod.set_is_last_backward(False)

            self.submod.set_reshard_after_backward(False)

            self.submod.set_requires_gradient_sync(False)

            result = perform_backward(backward_type)()

            if last_backward:

                                                      

                def run_post_backward(fsdp_module: FSDPModule) -> None:

                    fsdp_module.set_is_last_backward(True)

                    fsdp_module.set_reshard_after_backward(True)

                    fsdp_module.set_requires_gradient_sync(True)

                    fsdp_state = fully_shard.state(fsdp_module)                              

                    for state in fsdp_state._state_ctx.all_states:

                        if state._fsdp_param_group:

                            state._fsdp_param_group.post_backward()



                                                                                                        

                                                                                                                    

                                                                                                                      

                    fsdp_state._root_post_backward_final_callback()



                run_post_backward(self.submod)



        else:

                                                

            result = perform_backward(backward_type)()



        grads, param_groups = result

        return grads, param_groups



    def forward_one_chunk(

        self,

        fwd_chunk_id: int,

        args: tuple[Any, ...],

        kwargs: Optional[dict[str, Any]] = None,

    ):

        



        if self.is_first:

                                                          

            composite_args = args

        else:

                                                

                                                

            composite_args = self._retrieve_recv_activations(fwd_chunk_id)



        composite_kwargs = kwargs or {}



        self._validate_fwd_input(args, kwargs)



                         

        try:

            output = self.forward_maybe_with_nosync(*composite_args, **composite_kwargs)



        except Exception as e:

            exc_msg = f"""
            {self.log_prefix} failed to run forward:
            args: {map_debug_info(composite_args)}
            kwargs: {map_debug_info(composite_kwargs)}
            """

            raise RuntimeError(exc_msg) from e



                                                

        output_tuple = _normalize_model_output_as_tuple(output)



                                                     

                                                                                                        

        if self.is_last:

            self.output_chunks.append(output)



                                                  

        flat_args = flatten_args(composite_args)

        flat_kwargs = flatten_args(composite_kwargs)

        flatten_input_tensors = flat_args + flat_kwargs

        self.fwd_cache[fwd_chunk_id] = (

            output_tuple,                

            flatten_input_tensors,                

        )



        logger.debug(

            "%s Forwarded chunk %s, outputs: %s",

            self.log_prefix,

            fwd_chunk_id,

            map_debug_info(output),

        )

        self._validate_fwd_outputs(output_tuple)



                                                                              

                                                

        return output



    def backward_one_chunk(

        self,

        bwd_chunk_id: int,

        loss=None,

        full_backward: bool = True,

        last_backward=False,

    ):

        

                                                              

        if not self.has_backward:

            return



        self._check_chunk_id(bwd_chunk_id)



        (

            stage_output,

            input_values,

        ) = self.fwd_cache.pop(bwd_chunk_id)



                          

        if self.is_last:

                                                                               

                        

            bwd_kwargs = {

                "stage_output": loss,

                "output_grads": None,

                "input_values": input_values,

            }

        else:

                                                          

            grads_output = self._retrieve_recv_grads(bwd_chunk_id)

                                                            

                                                                             

                                         

            bwd_kwargs = {

                "stage_output": stage_output,

                "output_grads": grads_output,

                "input_values": input_values,

            }



        grads_input: tuple[Optional[torch.Tensor], ...] = ()



                                  

        if self.dw_builder:

                                                                                   

                                                                                             

            grads_input, _ = self.backward_maybe_with_nosync(

                "full",

                bwd_kwargs,

                last_backward=last_backward,

            )

            if full_backward:

                self.dw_builder()()

            else:

                self.dw_runner[bwd_chunk_id] = self.dw_builder()

        else:

            if full_backward:

                grads_input, _ = self.backward_maybe_with_nosync(

                    "full", bwd_kwargs, last_backward=last_backward

                )

            else:

                param_groups: list[dict[str, Any]] | None = None

                                                                                                    

                                                                

                if not self.is_first:

                    if isinstance(bwd_kwargs["stage_output"], torch.Tensor):

                        bwd_kwargs["stage_output"] = (bwd_kwargs["stage_output"],)



                                                                                                  

                                                                                                               

                    grads_input, param_groups = self.backward_maybe_with_nosync(

                        "input", bwd_kwargs, last_backward=last_backward

                    )



                                                                    

                self.backward_state[bwd_chunk_id] = (

                    bwd_kwargs["input_values"],

                    param_groups,

                    bwd_kwargs["stage_output"],

                    bwd_kwargs["output_grads"],

                )

                                                      

                self.dw_runner[bwd_chunk_id] = lambda: None



        self.bwd_cache[bwd_chunk_id] = grads_input



        if self.is_last and not self.is_first:

                                    

                                                               

                                                                                           

                                                                     

                                                                                               

            for t in stage_output:

                if not t._is_view():                                     

                    t.detach_()



        logger.debug("%s Backwarded chunk %s", self.log_prefix, bwd_chunk_id)



    def backward_weight_one_chunk(self, bwd_chunk_id: int, last_backward=False):

                                                              

        if not self.has_backward:

            return



        assert bwd_chunk_id in self.dw_runner, (

            f"{self.log_prefix} Attempted to run backward_weight_one_chunk for chunk {bwd_chunk_id}"

            " without first calling `backward_one_chunk(full_backward=False)`"

        )



        if self.dw_builder is not None:

            self.dw_runner.pop(bwd_chunk_id)()

        else:

            (

                input_values,

                param_groups,

                stage_output,

                output_grads,

            ) = self.backward_state.pop(bwd_chunk_id)



            if self.stage_index != 0:

                bwd_kwargs = {

                    "stage_output": stage_output,

                    "param_groups": param_groups,

                }

                self.backward_maybe_with_nosync(

                    "weight", bwd_kwargs, last_backward=last_backward

                )

            else:

                                                           

                                                      

                                                                                                 

                                                                            

                                                                                                  

                bwd_kwargs = {

                    "stage_output": stage_output,

                    "output_grads": output_grads,

                    "input_values": input_values,

                }

                self.backward_maybe_with_nosync(

                    "full", bwd_kwargs, last_backward=last_backward

                )



    def _validate_fwd_input(self, args, kwargs):

        



        if self.is_first:

                                                                             

                                                                              

                                                        

            expected_args = self.args_recv_info[0]

        else:

                                                                               

                                                         

            return



        if len(kwargs):

                                                                              

                                                                        

                            

            return



                                                                          

                                                                          

                                                           

                                                                                               

        expected_tensors_meta = [

            e.meta if isinstance(e, _RootArgPlaceholder) else e.buffer

            for e in expected_args

        ]

        validate_tensors_metadata(

            f"Stage {self.stage_index} forward inputs", expected_tensors_meta, args

        )



    def _validate_fwd_outputs(self, outputs: tuple[torch.Tensor, ...]):

        

        expected_tensors_meta = self.get_outputs_meta()

        validate_tensors_metadata(

            f"Stage {self.stage_index} forward outputs", expected_tensors_meta, outputs

        )



    def _get_init_p2p_neighbors_ops(self) -> list[dist.P2POp]:

        

        ops: list[dist.P2POp] = []

        next_stage_peer_rank = self.stage_index_to_group_rank.get(self.stage_index + 1)

        prev_stage_peer_rank = self.stage_index_to_group_rank.get(self.stage_index - 1)



        recv_tensor = torch.zeros(1, device=self.device)

        send_tensor = torch.tensor(self.stage_index, device=self.device)

                 

        if not self.is_first:

            ops.append(

                dist.P2POp(

                    dist.irecv,

                    recv_tensor,

                    group_peer=prev_stage_peer_rank,

                    group=self.group,

                )

            )

        if not self.is_last:

            ops.append(

                dist.P2POp(

                    dist.isend,

                    send_tensor,

                    group_peer=next_stage_peer_rank,

                    group=self.group,

                )

            )



                  

        if not self.is_first:

            ops.append(

                dist.P2POp(

                    dist.isend,

                    send_tensor,

                    group_peer=prev_stage_peer_rank,

                    group=self.group,

                )

            )

        if not self.is_last:

            ops.append(

                dist.P2POp(

                    dist.irecv,

                    recv_tensor,

                    group_peer=next_stage_peer_rank,

                    group=self.group,

                )

            )



        return ops





class _PipelineStage(_PipelineStageBase):

    def __init__(

        self,

        stage_module: torch.nn.Module,

        stage_index: int,

        pipe_info: PipeInfo,

        device: torch.device,

        group: Optional[dist.ProcessGroup] = None,

    ):

        

        _PipelineStageBase.__init__(

            self,

            stage_module,

            stage_index,

            pipe_info.num_stages,

            device,

            group,

        )

        self.pipe_info = pipe_info



                                   

        submod_nodes = [

            node for node in pipe_info.graph.nodes if node.op == "call_module"

        ]

        if len(submod_nodes) != self.num_stages:

            raise AssertionError(

                f"Number of submodules in pipe graph {len(submod_nodes)} does not match number of stages {self.num_stages}"

            )



                                     

        self.node = submod_nodes[self.stage_index]

        self.name = self.node.name

        logger.info(

            "[%s] Creating PipelineStage %s for %s",

            self.group_rank,

            stage_index,

            self.name,

        )



                                                       

        self.submod_to_stage_index: dict[str, int] = {}

        for i, node in enumerate(submod_nodes):

            self.submod_to_stage_index.setdefault(node.name, i)



                                  

        self._move_submod_to_device()



    def _move_submod_to_device(self):

                                                        

                                                                               

                                                                                

                    

        has_meta_param = any(

            isinstance(p, FakeTensor) or p.is_meta for p in self.submod.parameters()

        )

        if has_meta_param:

            logger.debug("%s Found meta parameters!", self.log_prefix)

        else:

            self.submod.to(self.device)



    def _prepare_forward_infra(

        self,

        num_microbatches: int,

        args: tuple[Any, ...],

        kwargs: Optional[dict[str, Any]] = None,

    ) -> tuple[Any, ...]:

        

                   

                                                                                  

                                                                                          

        for chunk in range(num_microbatches):

            self.args_recv_info[chunk] = self._create_act_recv_info()



                                                      

        self.act_send_info = self._create_act_send_info()

        return tuple()



    def get_stage_index_of_submod(

        self,

        submod_name: str,

    ):

        

        if submod_name not in self.submod_to_stage_index:

            raise AssertionError(f"Stage id of {submod_name} not found")



        return self.submod_to_stage_index[submod_name]



    def _create_act_recv_info(

        self,

    ):

        



        def create_recv_tensor(placeholder, arg_node):

            

            example_value = placeholder.meta["val"]

            if arg_node.op == "placeholder":

                                                                                               

                                                                                     

                return _RootArgPlaceholder(example_value)



                                                       

            while arg_node.target is operator.getitem:

                                                                 

                arg_node = arg_node.args[0]



            assert arg_node.op == "call_module", (

                f"Expecting call_module, got {arg_node.op}"

            )

            src_stage = self.get_stage_index_of_submod(arg_node.name)



                                                          

            logger.debug(

                "%s Creating recv buffer for input '%s' : %s, %s",

                self.log_prefix,

                placeholder.name,

                example_value.shape,

                example_value.dtype,

            )

            buffer = _make_tensor_from_meta(example_value, self.device)

                                                                                   

                                  

            if self.has_backward:

                buffer.requires_grad_(True)



            return _RecvInfo(

                arg_node.name,

                src_stage,

                buffer,

            )



        args_recv_info: list[InputInfo] = []

                                                                         

        placeholders = filter(                               

            lambda node: node.op == "placeholder",                          

            self.submod.graph.nodes,                                     

        )

                                                      

                                                                   

                          

        for placeholder, arg_node in zip(placeholders, self.node.args):

                                                          

            recv_info = create_recv_tensor(placeholder, arg_node)

            args_recv_info.append(recv_info)



        logger.debug(

            "%s Activation recv / args info: %s", self.log_prefix, args_recv_info

        )

                                                                    

        return tuple(args_recv_info)



    def find_dst_rank(

        self,

        user: fx.Node,

    ) -> Optional[int]:

        

        if user.op == "call_module":

                                             

            return self.get_stage_index_of_submod(user.name)

        else:

                                       

                                              

                                                 

                                                                           

                                                                          

            return None



    def _create_act_send_info(self):

        

                                              

        act_send_info: dict[int, list] = {}

        out_idx = 0



        for user in self.node.users:

            if user.target is operator.getitem:

                                                       

                gi_dsts = act_send_info.setdefault(out_idx, [])

                for gi_user in user.users:

                    dst_rank = self.find_dst_rank(gi_user)

                    if dst_rank is not None:

                        gi_dsts.append(dst_rank)

                                                                    

                out_idx += 1

            else:

                                                                             

                dsts = act_send_info.setdefault(out_idx, [])

                dst_rank = self.find_dst_rank(user)

                if dst_rank is not None:

                    dsts.append(dst_rank)



        output_node = self._get_output_node()

        output_vals: tuple[torch.Tensor] = tuple(

            v.meta["val"] for v in flatten_args(output_node.args)

        )

        self._configure_outputs_meta(output_vals)



        logger.debug("%s Send info: %s", self.log_prefix, act_send_info)

        return act_send_info



    def _get_output_node(self):

        output_nodes = [node for node in self.submod.graph.nodes if node.op == "output"]                            

        assert len(output_nodes) == 1

        output_node = output_nodes[0]

        return output_node



    def _create_grad_recv_info(

        self,

        act_send_info: dict,

    ) -> tuple[_RecvInfo, ...]:

        

                                       

        grad_recv_info: dict[int, _RecvInfo] = {}

        output_node = self._get_output_node()



                                                                                                   

        output_vals = flatten_args(output_node.args)



        for out_idx, dst_list in act_send_info.items():

            if not dst_list:

                                                                          

                continue



            output = output_vals[out_idx]

            example_value = output.meta["val"]

            logger.debug(

                f"{self.log_prefix} Creating grad recv buffer for output {output.name} "              

                f": {example_value.shape}, {example_value.dtype}"

            )



                                                     

            assert len(dst_list) == 1, "Backward of skip connections not supported yet"

            grad_src = dst_list[0]

            grad_recv_info[out_idx] = _RecvInfo(

                f"{grad_src}",              

                grad_src,

                _make_tensor_from_meta(example_value, self.device),

            )



                                                                         

        grad_recv_info_tuple = tuple(grad_recv_info.values())

        logger.debug("%s Grad recv info: %s", self.log_prefix, grad_recv_info_tuple)

        return grad_recv_info_tuple





                                                                                   

def build_stage(

    stage_module: torch.nn.Module,

    stage_index: int,

    pipe_info: PipeInfo,

    device: torch.device,

    group: Optional[dist.ProcessGroup] = None,

) -> _PipelineStage:

    

    return _PipelineStage(

        stage_module,

        stage_index,

        pipe_info,

        device,

        group,

    )





class PipelineStage(_PipelineStageBase):

    



    def __init__(

        self,

        submodule: nn.Module,

        stage_index: int,

        num_stages: int,

        device: torch.device,

        input_args: Optional[Union[torch.Tensor, tuple[torch.Tensor, ...]]] = None,

        output_args: Optional[Union[torch.Tensor, tuple[torch.Tensor, ...]]] = None,

        group: Optional[dist.ProcessGroup] = None,

        dw_builder: Optional[Callable[[], Callable[..., None]]] = None,

    ):

        super().__init__(submodule, stage_index, num_stages, device, group, dw_builder)

        self.inputs: Optional[list[torch.Tensor]] = None

        self.inputs_meta: Optional[tuple[torch.Tensor, ...]] = None

                                                                                                                  

                                               

        if input_args is None:

            assert output_args is None, (

                "If specifying output_args, input_args must also be specified. "

                "Otherwise, shape inference will be performed at runtime"

            )

        else:

            self.inputs_meta = (

                (input_args,) if isinstance(input_args, torch.Tensor) else input_args

            )

            if output_args is None:

                logger.warning(

                    "Deprecation warning: passing input_args and performing init-time shape inference is deprecated. "

                    "PipelineStage now supports runtime shape inference using the real inputs provided to schedule step(). "

                    "Either delete `input_args` arg to `PipelineStage` to opt-into runtime shape inference, "

                    "or additionally pass `output_args` to `PipelineStage` to fully override shape inference. "

                )

                try:

                    with torch.no_grad():

                        output_args = submodule(*self.inputs_meta)

                    output_args = tree_map_only(

                        torch.Tensor, lambda x: x.to("meta"), output_args

                    )

                except Exception as e:

                    raise RuntimeError(

                        "Failed to perform pipeline shape inference- are your inputs on the same device as your module?"

                    ) from e

            assert output_args is not None, (

                "If passing input_args, also pass output_args to override shape inference"

            )

            self._configure_outputs_meta(

                (output_args,) if isinstance(output_args, torch.Tensor) else output_args

            )



                                                                                     

        self.outputs_grad: list[torch.Tensor] = []



        dbg_str = (

            f"Finished pipeline stage init, {self.stage_index=}, {self.is_first=}, "              

            f"{self.is_last=}, {self.num_stages=}, "

        )

        if self.inputs_meta is not None:

            dbg_str += (

                f"inputs: {[inp.shape for inp in self.inputs_meta]}, "

                f"output: {[output.shape for output in self.get_outputs_meta()]}"

            )

        else:

            dbg_str += " running shape-inference at runtime"



        logger.debug(dbg_str)



    def _shape_inference(

        self,

        args: tuple[Any, ...],

        kwargs: Optional[dict[str, Any]] = None,

    ):

        if kwargs is None:

            kwargs = {}

        assert args is not None, "Args may be an empty tuple but not None"



                                                                                                                 

                                                                               

        if (

            self.is_first

                                                                              

            or self.stage_index_to_group_rank[self.stage_index - 1] == self.group_rank

        ):

            logger.debug(

                "Shape inference: stage %s skipping recv, because shape info passed in via `args`",

                self.stage_index,

            )

            args = tree_map_only(torch.Tensor, lambda x: x.to("meta"), args)

        else:

            assert len(args) == 0, (

                "Can't supply input args for shape inference on non-first stage"

            )

            objects = [None]

            logger.debug(

                "Shape inference: stage %s receiving from stage %s",

                self.stage_index,

                self.stage_index - 1,

            )

            dist.recv_object_list(

                objects,

                src=dist.get_global_rank(

                    self.group or dist.distributed_c10d._get_default_group(),

                    self.stage_index_to_group_rank[self.stage_index - 1],

                ),

                group=self.group,

                device=self.device,

                use_batch=True,

            )

            recv_args = objects[0]

            assert isinstance(recv_args, tuple), type(recv_args)

            args = recv_args



                                                                  

        self.inputs_meta = args

        args = tree_map_only(

            torch.Tensor, lambda x: torch.zeros_like(x, device=self.device), args

        )



                                           

        with torch.no_grad():

            outputs = self.submod(*args, **kwargs)



                                                          

        if isinstance(outputs, torch.Tensor):

            outputs = [outputs]



                                                                   

                                                                   

                                                                                               

        outputs_meta = tuple(

            tree_map_only(torch.Tensor, lambda x: x.to("meta"), outputs)

        )

        logger.debug(

            "Shape inference: stage %s inputs %s, outputs %s",

            self.stage_index,

            self.inputs_meta,

            outputs_meta,

        )

        self._configure_outputs_meta(outputs_meta)



                                            

                    

                                                                    

                                                                                                        

                                                                                            

        if (

            self.is_last

                                                                             

            or self.stage_index_to_group_rank[self.stage_index + 1] == self.group_rank

        ):

                                                                                                           

                                   

            logger.debug(

                "Shape inference: stage %s skipping send to next stage",

                self.stage_index,

            )



        else:

                                                                                                 

            logger.debug(

                "Shape inference: stage %s sending to stage %s",

                self.stage_index,

                self.stage_index + 1,

            )

            dist.send_object_list(

                [outputs_meta],

                dst=dist.get_global_rank(

                    self.group or dist.distributed_c10d._get_default_group(),

                    self.stage_index_to_group_rank[self.stage_index + 1],

                ),

                group=self.group,

                device=self.device,

                use_batch=True,

            )

            outputs_meta = tuple()



        return outputs_meta



    def _prepare_forward_infra(

        self,

        num_microbatches: int,

        args: tuple[Any, ...],

        kwargs: Optional[dict[str, Any]] = None,

    ) -> tuple[Any, ...]:

                                                                                      

        assert num_microbatches is not None, "TODO fix num_microbatches"



        outputs: tuple[Any, ...] = tuple()

        if self.inputs_meta is None:

            outputs = self._shape_inference(args, kwargs)



        assert self.inputs_meta is not None

                                     

                                                                             

        for chunk_id in range(num_microbatches):

            if not self.is_first:

                                                                 

                recv_infos = tuple(

                    [

                        _RecvInfo(

                            f"recv_for_{self.stage_index}_from_{self.stage_index - 1}",

                            self.stage_index - 1,

                            _make_tensor_from_meta(inp, self.device),

                        )

                        for inp in self.inputs_meta

                    ]

                )

                                                                                       

                if self.has_backward:

                    for r in recv_infos:

                        r.buffer.requires_grad_(True)



                self.args_recv_info[chunk_id] = recv_infos

            else:

                self.args_recv_info[chunk_id] = tuple(

                    [_RootArgPlaceholder(i) for i in self.inputs_meta]

                )



                                                      

                                                  

        self.act_send_info: dict[int, list] = {}



        for idx in range(len(self.get_outputs_meta())):

                                                   

            if not self.is_last:

                self.act_send_info[idx] = [self.stage_index + 1]

            else:

                self.act_send_info[idx] = []



        return outputs



    def _create_grad_recv_info(

        self,

        act_send_info: dict,

    ) -> tuple[_RecvInfo, ...]:

        grad_recv_info: tuple[_RecvInfo, ...] = ()

        if not self.is_last:

                                                                        

                                                      

            grad_recv_info = tuple(

                [

                    _RecvInfo(

                        f"recv_grad_for_{self.stage_index}_from_{dst_list[0]}",

                        dst_list[0],

                        _make_tensor_from_meta(

                            self.get_outputs_meta()[idx], self.device

                        ),

                    )

                    for idx, dst_list in act_send_info.items()

                ]

            )

        return grad_recv_info

