                                

                          

import inspect

import logging

import os

import warnings

from typing import Any, cast, Optional, TYPE_CHECKING, Union

from typing_extensions import deprecated



import torch

import torch.distributed as dist

from torch.distributed.checkpoint.default_planner import _EmptyStateDictLoadPlanner

from torch.distributed.checkpoint.logger import _dcp_method_logger

from torch.distributed.checkpoint.stateful import Stateful



from ._storage_utils import _storage_setup

from .default_planner import DefaultLoadPlanner

from .planner import LoadPlan, LoadPlanner

from .storage import StorageReader

from .utils import _api_bc_check, _DistWrapper, _profile





if TYPE_CHECKING:

    from torch.distributed.checkpoint.metadata import Metadata



__all__ = ["load_state_dict", "load"]



logger = logging.getLogger()





@deprecated(

    "`load_state_dict` is deprecated and will be removed in future versions. "

    "Please use `load` instead.",

    category=FutureWarning,

)

def load_state_dict(

    state_dict: dict[str, Any],

    storage_reader: StorageReader,

    process_group: Optional[dist.ProcessGroup] = None,

    coordinator_rank: int = 0,

    no_dist: bool = False,

    planner: Optional[LoadPlanner] = None,

) -> None:

    

    storage_reader.reset()

    with _profile():

                                                   

        return _load_state_dict(

            state_dict,

            storage_reader,

            process_group,

            coordinator_rank,

            no_dist,

            planner,

        )





@_dcp_method_logger(log_exceptions=True)

@_api_bc_check

def load(

    state_dict: dict[str, Any],

    *,

    checkpoint_id: Union[str, os.PathLike, None] = None,

    storage_reader: Optional[StorageReader] = None,

    planner: Optional[LoadPlanner] = None,

    process_group: Optional[dist.ProcessGroup] = None,

    no_dist: bool = False,

) -> None:

    



    no_dist = no_dist or (not dist.is_available()) or (not dist.is_initialized())

    if no_dist:

        warnings.warn(

            "torch.distributed is disabled, unavailable or uninitialized, assuming the intent is to load in a single process."

        )



    with _profile():

        storage_reader = cast(

            StorageReader, _storage_setup(storage_reader, checkpoint_id, reader=True)

        )



                                                                             

                                                        

                                                                              

                         

        keys = sorted(state_dict.keys())



        statetful_sd = {}

        for key in keys:

            if key not in state_dict:

                continue

            elem = state_dict[key]

            statetful_sd[key] = (

                elem.state_dict() if isinstance(elem, Stateful) else elem

            )



        _load_state_dict(

            state_dict=statetful_sd,

            storage_reader=storage_reader,

            process_group=process_group,

            no_dist=no_dist,

            planner=planner,

        )

        for key in keys:

            if key not in state_dict:

                continue

            elem = state_dict[key]

            if isinstance(elem, Stateful):

                                                         

                                                                       

                elem.load_state_dict(statetful_sd[key])

            else:

                                                                               

                state_dict[key] = statetful_sd[key]





def _load_state_dict(

    state_dict: dict[str, Any],

    storage_reader: StorageReader,

    process_group: Optional[dist.ProcessGroup] = None,

    coordinator_rank: int = 0,

    no_dist: bool = False,

    planner: Optional[LoadPlanner] = None,

) -> None:

    torch._C._log_api_usage_once("torch.distributed.checkpoint.load_state_dict")



    distW = _DistWrapper(process_group, not no_dist, coordinator_rank)

    if planner is None:

        planner = DefaultLoadPlanner()



    ckpt_kwargs = {}

    if (ckpt_id := getattr(storage_reader, "checkpoint_id", None)) is not None:

        ckpt_kwargs["checkpoint_id"] = ckpt_id

        ckpt_kwargs["process_group"] = distW.group



    use_collectives = True

    metadata: Optional[Metadata] = None



    @_dcp_method_logger(**ckpt_kwargs)

    def local_step():

        nonlocal use_collectives

        nonlocal metadata



                                                                                     

        try:

            metadata = storage_reader.read_metadata()

        except Exception:

            logger.info(

                "Global metadata is not found. Falling back to rank local metadata."

            )



        if (

            not metadata

            and "kwargs" in inspect.signature(storage_reader.read_metadata).parameters

        ):

            try:

                metadata = storage_reader.read_metadata(rank=distW.rank)              

                use_collectives = False

            except Exception:

                logger.info("Rank local metadata is not found.")



        assert planner is not None

        assert metadata is not None

        planner.set_up_planner(state_dict, metadata, distW.is_coordinator)



        if (

            "kwargs"

            in inspect.signature(storage_reader.set_up_storage_reader).parameters

        ):

            storage_reader.set_up_storage_reader(

                metadata,

                distW.is_coordinator,

                rank=distW.rank,

                use_collectives=use_collectives,

            )

        else:

            storage_reader.set_up_storage_reader(metadata, distW.is_coordinator)



        local_plan = planner.create_local_plan()

        local_plan = storage_reader.prepare_local_plan(local_plan)

        return local_plan



    @_dcp_method_logger(**ckpt_kwargs)

    def global_step(all_local_plans):

        assert planner is not None

        all_local_plans = planner.create_global_plan(all_local_plans)

        all_local_plans = storage_reader.prepare_global_plan(all_local_plans)

        return all_local_plans



    central_plan: Optional[LoadPlan] = None

    if use_collectives:

        central_plan = distW.reduce_scatter("plan", local_step, global_step)

    else:

        local_plan: LoadPlan = local_step()

        global_plan: list[LoadPlan] = global_step([local_plan])

        central_plan = global_plan[0]



    @_dcp_method_logger(**ckpt_kwargs)

    def read_data():

        assert planner is not None

        assert central_plan is not None

        final_local_plan = planner.finish_plan(central_plan)

        all_reads = storage_reader.read_data(final_local_plan, planner)



        all_reads.wait()

        return None



    if use_collectives:

        _ = distW.all_gather("read", read_data)

    else:

        read_data()

        distW.barrier()





def _load_state_dict_from_keys(

    keys: Optional[Union[set[str], str]] = None,

    *,

    checkpoint_id: Union[str, os.PathLike, None] = None,

    storage_reader: Optional[StorageReader] = None,

    process_group: Optional[dist.ProcessGroup] = None,

) -> dict[str, Any]:

    

    torch._C._log_api_usage_once(

        "torch.distributed.checkpoint._load_state_dict_from_keys"

    )



    no_dist = not (dist.is_available() and dist.is_initialized())

    if no_dist:

        warnings.warn(

            "torch.distributed is unavailable or uninitialized, assuming the intent is to load in a single process."

        )



    storage_reader = cast(

        StorageReader, _storage_setup(storage_reader, checkpoint_id, reader=True)

    )



    if isinstance(keys, str):

        keys = {keys}



    sd: dict[str, Any] = {}

    _load_state_dict(

        state_dict=sd,

        storage_reader=storage_reader,

        process_group=process_group,

        no_dist=no_dist,

        planner=_EmptyStateDictLoadPlanner(keys=keys),

    )



    return sd

