                                   



import logging

from datetime import timedelta

from typing import Optional

from unittest.mock import MagicMock, patch



import torch

import torch.nn as nn

from torch.distributed._shard.sharded_tensor import (

    init_from_local_shards,

    Shard as ShardedTensorShard,

    ShardMetadata,

)

from torch.distributed.checkpoint._pg_transport import (

    _cast_tensor,

    _prepare_state_dict,

    _prepare_tensor,

    _StateDictMeta,

    _TensorMeta,

    PGTransport,

)

from torch.distributed.device_mesh import init_device_mesh

from torch.distributed.distributed_c10d import _get_default_group

from torch.distributed.tensor import DTensor

from torch.testing._internal.common_cuda import TEST_MULTIGPU

from torch.testing._internal.common_distributed import (

    MultiProcContinuousTest,

    requires_nccl,

)

from torch.testing._internal.common_utils import (

    run_tests,

    skip_but_pass_in_sandcastle_if,

    TestCase,

)





logger = logging.getLogger(__name__)





def _create_sharded_tensor_state_dict(

    rank: int, world_size: int, device: torch.device

) -> dict:

    

                                                    

    global_size = 64

    shard_size = global_size // world_size

    start_idx = rank * shard_size

    end_idx = (rank + 1) * shard_size



                                                   

    local_tensor = torch.arange(

        start_idx * 8, end_idx * 8, dtype=torch.float32, device=device

    ).reshape(shard_size, 8)



                                                       

    sharded_tensor = init_from_local_shards(

        [

            ShardedTensorShard(

                tensor=local_tensor,

                metadata=ShardMetadata(

                    shard_offsets=[start_idx, 0],

                    shard_sizes=[shard_size, 8],

                    placement=f"rank:{rank}/{device}",

                ),

            )

        ],

        global_size,

        8,

    )



    return {

        "sharded_tensor": sharded_tensor,

        "rank_scalar": torch.tensor(float(rank), device=device),

    }





class SimpleModel(nn.Module):

    def __init__(self, seed: int = 42):

        super().__init__()

                                                   

        torch.manual_seed(seed)

        self.net1 = nn.Linear(10, 10)

        self.relu = nn.ReLU()

        self.net2 = nn.Linear(10, 10)



    def forward(self, x):

        return self.net2(self.relu(self.net1(x)))





def ring_send_recv_checkpoint(

    transport: PGTransport, state_dict, rank, world_size, step=0

):

    

    next_rank = (rank + 1) % world_size

    prev_rank = (rank - 1) % world_size

    if rank == 0:

        transport.send_checkpoint([next_rank], state_dict)

        received_checkpoint = transport.recv_checkpoint(prev_rank)

    else:

        received_checkpoint = transport.recv_checkpoint(prev_rank)

        transport.send_checkpoint([next_rank], state_dict)

    return received_checkpoint





def _test_pg_transport(self, device) -> None:

    model = SimpleModel().to(device)

    transport = PGTransport(_get_default_group(), timedelta(seconds=10), device)

    original_state_dict = model.state_dict()

    received_checkpoint = ring_send_recv_checkpoint(

        transport=transport,

        state_dict=original_state_dict,

        rank=self.rank,

        world_size=self.world_size,

    )

    self.assertEqual(original_state_dict, received_checkpoint)





def _test_pg_transport_with_mixed_content(self, device) -> None:

                                      

    device_mesh = init_device_mesh(device.type, (self.world_size,))



                      

    local_tensor = torch.randn(10, 10, device=device)

    dtensor = DTensor.from_local(local_tensor, device_mesh)



                                             

                                     

    model = SimpleModel().to(device)

    state_dict = {

        "net1.weight": model.net1.weight.data,

        "net1.bias": model.net1.bias.data,

        "net2.weight": model.net2.weight.data,

        "net2.bias": model.net2.bias.data,

        "dtensor": dtensor,

        "non-tensor": "some string",

        "nested": {"tensor": torch.randn(1, 2), "value": 42},

        "list": [1, 2, 3],

    }



    transport = PGTransport(_get_default_group(), timedelta(seconds=10), device)

    received_checkpoint = ring_send_recv_checkpoint(

        transport=transport,

        state_dict=state_dict,

        rank=self.rank,

        world_size=self.world_size,

    )

    self.assertEqual(state_dict, received_checkpoint)





def _test_pg_transport_with_sharded_tensor(self, device) -> None:

                                      

    if device.type == "cuda":

        torch.cuda.set_device(device)



    state_dict = _create_sharded_tensor_state_dict(self.rank, self.world_size, device)

    transport = PGTransport(_get_default_group(), timedelta(seconds=10), device)

    print(state_dict)

    received_checkpoint = ring_send_recv_checkpoint(

        transport=transport,

        state_dict=state_dict,

        rank=self.rank,

        world_size=self.world_size,

    )

    print("finished comms")

    print(received_checkpoint)



                                                                            

    prev_rank = (self.rank - 1) % self.world_size



                                                        

                                                                                             

    expected_rank_scalar = torch.tensor(float(prev_rank), device="cpu")

    received_rank_scalar = received_checkpoint["rank_scalar"]                       

    print(f"{expected_rank_scalar=} {received_rank_scalar=}")

    torch.testing.assert_close(expected_rank_scalar, received_rank_scalar)



                                                                                        

    received_st = received_checkpoint["sharded_tensor"]                       

    global_size = 64

    shard_size = global_size // self.world_size

    prev_start_idx = prev_rank * shard_size

    prev_end_idx = (prev_rank + 1) * shard_size

    expected_local_tensor = torch.arange(

        prev_start_idx * 8, prev_end_idx * 8, dtype=torch.float32, device="cpu"

    ).reshape(shard_size, 8)



                                    

    received_local_tensor = received_st.local_shards()[0].tensor

    torch.testing.assert_close(expected_local_tensor, received_local_tensor)





class PgTransportCPU(MultiProcContinuousTest):

    world_size = 8

    timeout: timedelta = timedelta(seconds=20)



    @classmethod

    def backend_str(cls) -> Optional[str]:

        return "gloo"



    @classmethod

    def device_type(cls) -> str:

        return "cpu"



    @property

    def device(self) -> torch.device:

        return torch.device(self.device_type())



    def test_pg_transport(self) -> None:

        _test_pg_transport(self, self.device)



    def test_pg_transport_with_mixed_content(self) -> None:

        _test_pg_transport_with_mixed_content(self, self.device)



    def test_pg_transport_with_sharded_tensor(self) -> None:

        _test_pg_transport_with_sharded_tensor(self, self.device)





class PgTransportCUDA(MultiProcContinuousTest):

    world_size = 2

    timeout: timedelta = timedelta(seconds=20)



    @classmethod

    def backend_str(cls) -> Optional[str]:

        return "nccl"



    @classmethod

    def device_type(cls) -> str:

        return "cuda"



    @property

    def device(self) -> torch.device:

        return torch.device(f"{self.device_type()}:{self.rank}")



    @requires_nccl()

    @skip_but_pass_in_sandcastle_if(not TEST_MULTIGPU, "NCCL test requires 2+ GPUs")

    def test_pg_transport(self) -> None:

        _test_pg_transport(self, self.device)



    @requires_nccl()

    @skip_but_pass_in_sandcastle_if(not TEST_MULTIGPU, "NCCL test requires 2+ GPUs")

    def test_pg_transport_with_mixed_content(self) -> None:

        _test_pg_transport_with_mixed_content(self, self.device)



    @requires_nccl()

    @skip_but_pass_in_sandcastle_if(not TEST_MULTIGPU, "NCCL test requires 2+ GPUs")

    def test_pg_transport_with_sharded_tensor(self) -> None:

        _test_pg_transport_with_sharded_tensor(self, self.device)





class TestCastTensor(TestCase):

    def test_cast_tensor_different_dtypes(self):

        

        dtypes = [torch.float32, torch.float64, torch.int32, torch.int64, torch.bool]



        for dtype in dtypes:

            original = torch.tensor([1, 2, 3], dtype=dtype)

            casted = _cast_tensor(original, torch.uint8)



                                                

            self.assertIs(original.untyped_storage(), casted.untyped_storage())



                                            

            self.assertEqual(casted.numel(), original.untyped_storage().nbytes())



    def test_cast_tensor_with_stride(self):

        

                                                  

        original = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)

        transposed = original.t()                                        



        casted = _cast_tensor(transposed, torch.uint8)



                                            

        self.assertIs(transposed.untyped_storage(), casted.untyped_storage())



                                        

        self.assertEqual(casted.numel(), transposed.untyped_storage().nbytes())



    def test_cast_tensor_with_offset(self):

        

                                             

        original = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float32)

        sliced = original[2:]                                             



        casted = _cast_tensor(sliced, torch.uint8)



                                            

        self.assertIs(sliced.untyped_storage(), casted.untyped_storage())



                                        

        self.assertEqual(casted.numel(), sliced.untyped_storage().nbytes())





class TestPrepareTensor(TestCase):

    def test_prepare_tensor_basic(self):

        

        tensor = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)

        prepared_tensor, meta = _prepare_tensor(tensor)



                        

        self.assertEqual(meta.shape, tensor.shape)

        self.assertEqual(meta.dtype, tensor.dtype)

        self.assertEqual(meta.storage_offset, tensor.storage_offset())

        self.assertEqual(meta.stride, tensor.stride())

        self.assertEqual(meta.nbytes, tensor.untyped_storage().nbytes())



                               

        self.assertEqual(prepared_tensor.dtype, torch.uint8)

        self.assertEqual(prepared_tensor.numel(), tensor.untyped_storage().nbytes())



    def test_prepare_tensor_different_shapes(self):

        

        shapes = [(3,), (2, 3), (2, 3, 4)]



        for shape in shapes:

            tensor = torch.randn(shape)

            prepared_tensor, meta = _prepare_tensor(tensor)



                            

            self.assertEqual(meta.shape, tensor.shape)

            self.assertEqual(meta.dtype, tensor.dtype)

            self.assertEqual(meta.storage_offset, tensor.storage_offset())

            self.assertEqual(meta.stride, tensor.stride())

            self.assertEqual(meta.nbytes, tensor.untyped_storage().nbytes())



    def test_prepare_tensor_with_stride(self):

        

        tensor = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)

        transposed = tensor.t()                                        



        prepared_tensor, meta = _prepare_tensor(transposed)



                        

        self.assertEqual(meta.shape, transposed.shape)

        self.assertEqual(meta.dtype, transposed.dtype)

        self.assertEqual(meta.storage_offset, transposed.storage_offset())

        self.assertEqual(meta.stride, transposed.stride())

        self.assertEqual(meta.nbytes, transposed.untyped_storage().nbytes())





class TestPrepareStateDict(TestCase):

    def test_prepare_state_dict_basic(self):

        

        state_dict = {"weight": torch.randn(3, 4), "bias": torch.randn(4)}

        device = torch.device("cpu")



        meta, tensors = _prepare_state_dict(state_dict, device)



                        

        self.assertEqual(len(meta.paths), 2)

        self.assertEqual(len(meta.non_tensor_leaves), 2)

        self.assertEqual(len(tensors), 2)



                                                                    

        for leaf in meta.non_tensor_leaves:

            self.assertIsInstance(leaf, _TensorMeta)



    def test_prepare_state_dict_nested(self):

        

        state_dict = {

            "layer1": {"weight": torch.randn(3, 4), "bias": torch.randn(4)},

            "layer2": {"weight": torch.randn(4, 5), "bias": torch.randn(5)},

        }

        device = torch.device("cpu")



        meta, tensors = _prepare_state_dict(state_dict, device)



                        

        self.assertEqual(len(meta.paths), 4)

        self.assertEqual(len(meta.non_tensor_leaves), 4)

        self.assertEqual(len(tensors), 4)



    def test_prepare_state_dict_with_non_tensor_values(self):

        

        state_dict = {

            "weight": torch.randn(3, 4),

            "bias": torch.randn(4),

            "config": {"lr": 0.01, "momentum": 0.9},

            "step": 42,

        }

        device = torch.device("cpu")



        meta, tensors = _prepare_state_dict(state_dict, device)



                                                                                                 

                                                               

        self.assertEqual(len(meta.non_tensor_leaves), len(meta.paths))

        self.assertEqual(len(tensors), 2)



                                                    

        non_tensor_values = [

            leaf for leaf in meta.non_tensor_leaves if not isinstance(leaf, _TensorMeta)

        ]

        self.assertEqual(len(non_tensor_values), 3)                       





class TestPGTransportMocked(TestCase):

    def setUp(self):

        self.device = torch.device("cpu")

        self.pg = MagicMock()

        self.timeout = timedelta(seconds=10)



                          

        self.mock_work = MagicMock()

        self.mock_work.wait = MagicMock()



                                                      

        self.pg.send = MagicMock(return_value=self.mock_work)

        self.pg.recv = MagicMock(return_value=self.mock_work)



    def test_send_checkpoint_basic(self):

        

        transport = PGTransport(self.pg, self.timeout, self.device)

        state_dict = {"weight": torch.randn(3, 4), "bias": torch.randn(4)}

        dst_ranks = [1, 2]



        transport.send_checkpoint(dst_ranks, state_dict)



                                                            

                                                                            

        expected_calls = len(dst_ranks) * (2 + len(state_dict))

        self.assertEqual(self.pg.send.call_count, expected_calls)



                                                        

        self.assertEqual(self.mock_work.wait.call_count, expected_calls)



    def test_recv_checkpoint_basic(self):

        

                                                                      

        with patch("pickle.loads") as mock_loads:

                                               

            from torch.utils._pytree import tree_flatten_with_path



            state_dict = {"weight": torch.randn(3, 4), "bias": torch.randn(4)}

            leaves, treespec = tree_flatten_with_path(state_dict)

            paths = [path for path, _ in leaves]



                                         

            tensor_metas = []

            for _, v in leaves:

                tensor_metas.append(

                    _TensorMeta(

                        shape=v.shape,

                        dtype=v.dtype,

                        storage_offset=v.storage_offset(),

                        stride=v.stride(),

                        nbytes=v.untyped_storage().nbytes(),

                    )

                )



            mock_meta = _StateDictMeta(

                treespec=treespec, paths=paths, non_tensor_leaves=tensor_metas

            )

            mock_loads.return_value = mock_meta



                                                           

            def side_effect(tensor_list, *args, **kwargs):

                if tensor_list[0].numel() == 1:                 

                    tensor_list[0].fill_(100)                         

                return self.mock_work



            self.pg.recv.side_effect = side_effect



                                                       

            transport = PGTransport(self.pg, self.timeout, self.device)

            transport.recv_checkpoint(src_rank=0)



                                        

            self.assertGreaterEqual(

                self.pg.recv.call_count, 2

            )                              



                                        

            self.assertGreaterEqual(self.mock_work.wait.call_count, 2)



    def test_send_checkpoint_empty_state_dict(self):

        

        transport = PGTransport(self.pg, self.timeout, self.device)

        state_dict = {}

        dst_ranks = [1]



        transport.send_checkpoint(dst_ranks, state_dict)



                                                      

        self.assertEqual(self.pg.send.call_count, 2)                   



                                    

        self.assertEqual(self.mock_work.wait.call_count, 2)



    def test_send_checkpoint_with_non_tensor_values(self):

        

        transport = PGTransport(self.pg, self.timeout, self.device)

        state_dict = {"weight": torch.randn(3, 4), "config": {"lr": 0.01}}

        dst_ranks = [1]



        transport.send_checkpoint(dst_ranks, state_dict)



                                                                

        self.assertEqual(self.pg.send.call_count, 3)                                



                                    

        self.assertEqual(self.mock_work.wait.call_count, 3)



    def test_recv_checkpoint_with_state_dict_callback(self):

        

                                                                      

        with patch("pickle.loads") as mock_loads:

                                               

            from torch.utils._pytree import tree_flatten_with_path



            state_dict = {"weight": torch.randn(3, 4), "bias": torch.randn(4)}

            leaves, treespec = tree_flatten_with_path(state_dict)

            paths = [path for path, _ in leaves]



                                         

            tensor_metas = []

            for _, v in leaves:

                tensor_metas.append(

                    _TensorMeta(

                        shape=v.shape,

                        dtype=v.dtype,

                        storage_offset=v.storage_offset(),

                        stride=v.stride(),

                        nbytes=v.untyped_storage().nbytes(),

                    )

                )



            mock_meta = _StateDictMeta(

                treespec=treespec, paths=paths, non_tensor_leaves=tensor_metas

            )

            mock_loads.return_value = mock_meta



                                                           

            def side_effect(tensor_list, *args, **kwargs):

                if tensor_list[0].numel() == 1:                 

                    tensor_list[0].fill_(100)                         

                return self.mock_work



            self.pg.recv.side_effect = side_effect



                                          

            callback_state_dict = {"weight": torch.randn(3, 4), "bias": torch.randn(4)}

            state_dict_callback = MagicMock(return_value=callback_state_dict)



                                                                                

            transport = PGTransport(

                self.pg, self.timeout, self.device, state_dict=state_dict_callback

            )

            transport.recv_checkpoint(src_rank=0)



                                                       

            state_dict_callback.assert_called_once()





class TestPGTransportEdgeCases(TestCase):

    def setUp(self):

        self.device = torch.device("cpu")

        self.pg = MagicMock()

        self.timeout = timedelta(seconds=10)



                          

        self.mock_work = MagicMock()

        self.mock_work.wait = MagicMock()



                                                      

        self.pg.send = MagicMock(return_value=self.mock_work)

        self.pg.recv = MagicMock(return_value=self.mock_work)



    def test_send_checkpoint_with_cpu_tensors(self):

        

                                       

        if not torch.cuda.is_available():

            self.skipTest("CUDA not available")



        device = torch.device("cuda:0")



                                              

        state_dict = {

            "cpu_tensor1": torch.randn(2, 3),

            "cpu_tensor2": torch.randn(3, 4),

        }



                                           

        transport = PGTransport(self.pg, self.timeout, device)



                              

        transport.send_checkpoint([1], state_dict)



                                    

        self.assertGreaterEqual(

            self.pg.send.call_count, 4

        )                               



                                    

        self.assertGreaterEqual(self.mock_work.wait.call_count, 4)





if __name__ == "__main__":

    run_tests()

