                          

                                                   

import contextlib

import warnings

from logging import getLogger

from typing import Optional, Union



import torch

from torch.distributed.device_mesh import _get_device_handle, DeviceMesh

from torch.distributed.tensor._dtensor_spec import DTensorSpec

from torch.distributed.tensor.placement_types import Shard





logger = getLogger(__name__)



__all__ = [

    "is_rng_supported_mesh",

    "manual_seed",

    "OffsetBasedRNGTracker",

]



_rng_tracker: Optional["_RNGStateTracker"] = None





def is_rng_supported_mesh(device_mesh: DeviceMesh) -> bool:

    

    device_handle = _get_device_handle(device_mesh.device_type)

    if device_handle and hasattr(device_handle, "set_rng_state"):

        return True

    else:

                                 

        warnings.warn(

            f"DTensor random operators may not have complete support on {device_mesh.device_type} device mesh"

        )

        return False





def manual_seed(seed: int, device_mesh: DeviceMesh) -> None:

    

    if not is_rng_supported_mesh(device_mesh):

        warnings.warn(

            "DTensor manual_seed() may not have complete support "

            f"on {device_mesh.device_type} device mesh"

        )

        return



                                                                                                              

                                                                                          

                    

                                                                                                                       

                                           

       

                                                                                             



                                                                      

                                                        

    global _rng_tracker

    if not _rng_tracker:

        _rng_tracker = OffsetBasedRNGTracker(device_mesh, run_state_sync=False)



    if device_mesh.get_coordinate() is None:

        raise RuntimeError(

            "manual_seed requires the current rank to be a part of the device mesh "

            "otherwise DTensor RNG state on the rank will not be initialized and "

            "the behavior of DTensor random ops is undefined."

        )



                                                                                               

                              

    torch.manual_seed(seed)





class _PhiloxState:

    



    def __init__(self, state: torch.Tensor):

        self._state = state.to("cpu")



    @property

    def state(self):

        return self._state



    @property

    def offset(self) -> int:

        return int(self._state[8:].view(dtype=torch.int64).item())



    @offset.setter

    def offset(self, offset: int) -> None:

        offset_tensor = torch.tensor([offset], dtype=torch.uint64, device="cpu").view(

            torch.uint8

        )

        self._state[8:] = offset_tensor



    @property

    def seed(self) -> int:

        return int(self._state[:8].view(dtype=torch.int64).item())



    @seed.setter

    def seed(self, seed: int) -> None:

        seed_tensor = torch.tensor([seed], dtype=torch.uint64, device="cpu").view(

            torch.uint8

        )

        self._state[:8] = seed_tensor





class _RNGStateTracker:

    



    def __init__(self, device: torch.device):

        self._device = device

        self._device_handle = _get_device_handle(self._device.type)

        if not (self._device_handle and self._device_handle.is_available()):

            raise RuntimeError(

                f"{self.__class__.__name__} instantiation requires the presence of "

                f"{device.type} device but couldn't find."

            )

        self._use_distribute_region = True



    @property

    def distribute_region_enabled(self) -> bool:

        return self._use_distribute_region



    @distribute_region_enabled.setter

    def distribute_region_enabled(self, value) -> None:

        self._use_distribute_region = value



    def _distribute_region(

        self, spec: DTensorSpec, generator: Optional[torch.Generator] = None

    ):

        pass



    def _manual_seed(self, parallel_seed: int) -> None:

        pass





class OffsetBasedRNGTracker(_RNGStateTracker):

    



    def __init__(

        self,

        device_mesh: DeviceMesh,

        run_state_sync: bool = True,

    ):

        super().__init__(_resolve_device(device_mesh=device_mesh))

        assert self._device_handle is not None

                                                                         

        if self._device.type == "cpu":

            raise RuntimeError(

                f"{self.__class__.__name__} instantiation requires the presence of "

                f"CUDA/CUDA-like/XPU device. Got {self._device.type} instead."

            )



        rng_state = self._get_device_state()

        if run_state_sync:

                                                              

            torch.distributed.broadcast(rng_state, 0)

            my_rng_state = self._get_device_state()

            if not all(my_rng_state == rng_state):

                logger.warning(

                    "DTensor is synchronizing RNG states of every rank with the state from rank 0. "

                    "This behavior is deprecated. "

                    "Please call `torch.manual_seed()` on every rank that participates in SPMD DTensor Operations with "

                    "the same seed. If using Pipeline Parallelism, each pipeling state would use a different seed, "

                    "but all ranks belonging to one pipeline stage would use the same seed."

                )

            self._set_device_state(rng_state)



    def _get_device_state(self) -> torch.Tensor:

        if self._device.type == "hpu":

            self._device_handle.set_rng_ctx("philox")

        rng_state = self._device_handle.get_rng_state().to(self._device)

        if self._device.type == "hpu":

            self._device_handle.unset_rng_ctx("philox")

        return rng_state



    def _set_device_state(self, state: torch.Tensor):

                                                                                                                    

                                                                                                               

                                                                                 

        if self._device.type == "hpu":

            self._device_handle.set_rng_ctx("philox")

        self._device_handle.set_rng_state(state.to("cpu"))

        if self._device.type == "hpu":

            self._device_handle.unset_rng_ctx("philox")



    @contextlib.contextmanager

    def _distribute_region(

        self, spec: DTensorSpec, generator: Optional[torch.Generator] = None

    ):

        if generator is not None:

                                                                                                               

                                                                                                               

                                                                                                               

            state = _PhiloxState(generator.get_state())

        else:

            state = _PhiloxState(self._get_device_state())



        if self.distribute_region_enabled:

            if self._device.type == "hpu":

                self._device_handle.set_rng_ctx("philox")

            old_offset = state.offset

            self._set_pre_op_offset(state, spec)

            with torch.random.fork_rng(

                devices=[self._device], device_type=self._device.type

            ):

                assert self._device_handle is not None

                self._device_handle.set_rng_state(state.state)

                try:

                    yield                           

                finally:

                                                              

                    self._set_post_op_offset(state, spec, old_offset)

            if self._device.type == "hpu":

                self._device_handle.unset_rng_ctx("philox")

        else:

            yield



        if generator is not None:

                                                                                                                        

                                                                                                                    

                                                                                                        

            generator.set_state(state.state)

        else:

            self._set_device_state(state.state)



    def _set_pre_op_offset(self, state: _PhiloxState, spec: DTensorSpec) -> None:

        

        dtensor_shape = spec.shape

        mesh = spec.mesh

                                                                                        

                                                                         

        dim_map: list[Union[int, list[int]]] = [-1] * spec.ndim

        for i, placement in enumerate(spec.placements):

            if isinstance(placement, Shard):

                shard_dim = placement.dim

                if dim_map[shard_dim] == -1:

                    dim_map[shard_dim] = [i]

                else:

                    mesh_dim_list = dim_map[shard_dim]

                    assert isinstance(mesh_dim_list, list)

                    mesh_dim_list.append(i)



                                   

                                                                   

                                                                                      

                                                                                     

        mesh_coordinate = mesh.get_coordinate()

        assert mesh_coordinate is not None

        mesh_size = mesh.shape

        shard_idx_by_dim = []

        total_num_shards_by_dim = []                                             

        for mesh_dim in dim_map:

            shard_idx = 0

            total_num_shards = 1

                                                               

            if isinstance(mesh_dim, list):

                rank_coord = [mesh_coordinate[d] for d in mesh_dim]

                num_shards = [mesh_size[d] for d in mesh_dim]

                                                                  

                for idx, size in zip(rank_coord, num_shards):

                    shard_idx = shard_idx * size + idx

                    total_num_shards *= size



            shard_idx_by_dim.append(shard_idx)

            total_num_shards_by_dim.append(total_num_shards)



                                    

        shard_linear_idx = self._calc_shard_linear_idx(

            shard_idx_by_dim, total_num_shards_by_dim

        )



                                                              

        local_size_on_rank_0 = list(dtensor_shape)

        for idx, placement in enumerate(spec.placements):

            if isinstance(placement, Shard):

                mesh_dim_size = mesh.size(idx)

                shard_dim = placement.dim

                local_size_on_rank_0[shard_dim], _ = (

                    placement._local_shard_size_and_offset(

                        dtensor_shape[shard_dim],

                        mesh_dim_size,

                        0,

                    )

                )



        from torch.distributed.tensor._ops.utils import prod



        local_size = prod(local_size_on_rank_0)



                                

        current_offset = state.offset



                                               

                                                          

        offset_incr = (shard_linear_idx * local_size + 3) // 4 * 4

        state.offset = current_offset + offset_incr



    def _set_post_op_offset(

        self, state: _PhiloxState, spec: DTensorSpec, old_offset: int

    ) -> None:

        

        dtensor_shape = spec.shape



        from torch.distributed.tensor._ops.utils import prod



        numel = prod(dtensor_shape)

                                               

                                                          

        numel = (numel + 3) // 4 * 4

        state.offset = old_offset + numel



    def _calc_shard_linear_idx(

        self, shard_coord: list[int], shard_size: list[int]

    ) -> int:

                                    

        shard_linear_idx = 0

        shard_coord_stride = 1

        for idx, size in zip(reversed(shard_coord), reversed(shard_size)):

            shard_linear_idx += idx * shard_coord_stride

            shard_coord_stride *= size



        return shard_linear_idx





def _resolve_device(device_mesh: DeviceMesh) -> torch.device:

    device_type = device_mesh.device_type

    device_handle = _get_device_handle(device_type)

    assert device_handle is not None

    device_idx = device_mesh.get_rank() % device_handle.device_count()

    return torch.device(f"{device_type}:{device_idx:d}")

