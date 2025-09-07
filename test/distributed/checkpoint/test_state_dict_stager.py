                                   



import dataclasses

import os

import tempfile

from datetime import timedelta



import torch

import torch.distributed as dist

from torch.distributed._shard.sharded_tensor import (

    init_from_local_shards,

    Shard as ShardedTensorShard,

    ShardedTensor,

    ShardMetadata,

)

from torch.distributed._tensor import DTensor

from torch.distributed._tensor.placement_types import Replicate, Shard

from torch.distributed.checkpoint._state_dict_stager import StateDictStager

from torch.distributed.checkpoint.staging import _ReplicationStager

from torch.distributed.tensor import DeviceMesh, distribute_tensor

from torch.testing._internal.common_distributed import requires_nccl, skip_if_lt_x_gpu

from torch.testing._internal.common_utils import requires_cuda, run_tests, TestCase

from torch.testing._internal.distributed._tensor.common_dtensor import (

    DTensorTestBase,

    with_comms,

)





def create_cpu_state_dict(state_dict):

    cpu_state_dict = {}

    for key, value in state_dict.items():

        cpu_state_dict[key] = value.cpu()

    return cpu_state_dict





def compare_state_dicts(cuda_state_dict, cpu_state_dict, rtol=1e-5, atol=1e-8):

    

                                                          

    cuda_storage_ptrs = {}

    cpu_storage_ptrs = {}



    def compare_objects(cuda_obj, cpu_obj, path=""):

                                              

        if isinstance(cuda_obj, torch.Tensor) and isinstance(cpu_obj, torch.Tensor):

                                              

            if cuda_obj.device.type != "cuda":

                return (

                    False,

                    f"Expected CUDA tensor, got {cuda_obj.device.type} tensor at {path}",

                )

            if cpu_obj.device.type != "cpu":

                return (

                    False,

                    f"Expected CPU tensor, got {cpu_obj.device.type} tensor at {path}",

                )

            if cuda_obj.storage_offset() != cpu_obj.storage_offset():

                return (

                    False,

                    f"Storage offset mismatch at {path}: {cuda_obj.storage_offset()} vs {cpu_obj.storage_offset()}",

                )



            if not torch.equal(cuda_obj.cpu(), cpu_obj):

                return (

                    False,

                    f"Tensors are not same at {path}",

                )



                                   

            cuda_storage_ptr = cuda_obj.storage().data_ptr()

            cpu_storage_ptr = cpu_obj.storage().data_ptr()



            if cuda_storage_ptr in cuda_storage_ptrs:

                                                                     

                                                                           

                if cpu_storage_ptr != cuda_storage_ptrs[cuda_storage_ptr]:

                    return (

                        False,

                        f"Storage sharing mismatch: CUDA tensors share storage but CPU tensors don't at {path}",

                    )

            else:

                                                

                cuda_storage_ptrs[cuda_storage_ptr] = cpu_storage_ptr

                cpu_storage_ptrs[cpu_storage_ptr] = cuda_storage_ptr



            return True, ""



                                                               

        elif isinstance(cuda_obj, dict) and isinstance(cpu_obj, dict):

            if cuda_obj.keys() != cpu_obj.keys():

                return (

                    False,

                    f"Dictionary keys mismatch at {path}: {cuda_obj.keys()} vs {cpu_obj.keys()}",

                )



            for key in cuda_obj:

                result, error = compare_objects(

                    cuda_obj[key], cpu_obj[key], f"{path}.{key}" if path else key

                )

                if not result:

                    return False, error



            return True, ""



                                                                         

        elif isinstance(cuda_obj, (list, tuple, set)) and isinstance(

            cpu_obj, (list, tuple, set)

        ):

            if len(cuda_obj) != len(cpu_obj):

                return (

                    False,

                    f"Collection length mismatch at {path}: {len(cuda_obj)} vs {len(cpu_obj)}",

                )

            if type(cuda_obj) != type(cpu_obj):

                return (

                    False,

                    f"Collection type mismatch at {path}: {type(cuda_obj)} vs {type(cpu_obj)}",

                )



            for i, (cuda_item, cpu_item) in enumerate(zip(cuda_obj, cpu_obj)):

                result, error = compare_objects(cuda_item, cpu_item, f"{path}[{i}]")

                if not result:

                    return False, error



            return True, ""



                                                                 

        elif hasattr(cuda_obj, "__dict__") and hasattr(cpu_obj, "__dict__"):

            if type(cuda_obj) != type(cpu_obj):

                return (

                    False,

                    f"Object type mismatch at {path}: {type(cuda_obj)} vs {type(cpu_obj)}",

                )



            result, error = compare_objects(

                cuda_obj.__dict__, cpu_obj.__dict__, f"{path}.__dict__"

            )

            if not result:

                return False, error



            return True, ""



                                                         

        else:

            if type(cuda_obj) != type(cpu_obj):

                return (

                    False,

                    f"Type mismatch at {path}: {type(cuda_obj)} vs {type(cpu_obj)}",

                )

            if cuda_obj != cpu_obj:

                return False, f"Value mismatch at {path}: {cuda_obj} vs {cpu_obj}"



            return True, ""



                                    

    result, error = compare_objects(cuda_state_dict, cpu_state_dict)

    return result, error





@dataclasses.dataclass

class TestStruct:

    tensor1: torch.Tensor





@dataclasses.dataclass

class NestedTensorStruct:

    tensor: torch.Tensor

    value: int = 42





@dataclasses.dataclass

class ComplexDataClass:

    tensor: torch.Tensor

    name: str

    values: list[float]

    nested: NestedTensorStruct





@dataclasses.dataclass(frozen=True)

class FrozenDataClass:

    tensor: torch.Tensor

    value: int = 100





class TestStateDictStager(TestCase):

    @requires_cuda

    def test_views(self):

        test_configs = [

            (False, False),                                         

            (True, False),                                       

            (False, True),                                       

            (True, True),                                      

        ]

        for pin_memory, share_memory in test_configs:

            with self.subTest(pin_memory=pin_memory, share_memory=share_memory):

                tensor1 = torch.randn(4, 4).cuda()

                tensor2 = tensor1.view(16)

                tensor3 = torch.randn(4, 4).cuda()

                state_dict = {

                    "tensor1": tensor1,

                    "tensor2": tensor2,

                    "recursive": {

                        "tensor3": tensor3,

                        "type": TestStruct(tensor1=tensor3.narrow(0, 0, 2)),

                    },

                }

                assert (

                    state_dict["tensor1"].storage().data_ptr()

                    == state_dict["tensor2"].storage().data_ptr()

                )



                stager = StateDictStager(

                    pin_memory=pin_memory, share_memory=share_memory

                )



                cpu_state_dict = stager.stage(state_dict)



                                 

                num_storages = len(stager._cached_storage_mapping)

                num_bytes = sum(

                    storage.nbytes()

                    for storage in stager._cached_storage_mapping.values()

                )



                                                 

                expected_storage_cnt = 2

                assert num_storages == expected_storage_cnt, (

                    f"Expected {expected_storage_cnt} storages, got {num_storages}"

                )



                                          

                                                                          

                expected_bytes = (

                    tensor1.numel() * tensor1.element_size()

                    + tensor3.numel()                                     

                    * tensor3.element_size()                                             

                )

                assert num_bytes == expected_bytes, (

                    f"Expected {expected_bytes} bytes, got {num_bytes}"

                )

                                                                                              

                result, error = compare_state_dicts(state_dict, cpu_state_dict)

                assert result, f"State dicts are not equivalent: {error}"



                                                       

                assert cpu_state_dict["tensor1"].device == torch.device("cpu")

                assert cpu_state_dict["tensor2"].device == torch.device("cpu")

                assert (

                    cpu_state_dict["tensor1"].storage().data_ptr()

                    == cpu_state_dict["tensor2"].storage().data_ptr()

                )



                recursive = cpu_state_dict["recursive"]

                assert recursive["tensor3"].device == torch.device("cpu")

                assert recursive["type"].tensor1.device == torch.device("cpu")

                assert (

                    recursive["tensor3"].storage().data_ptr()

                    == recursive["type"].tensor1.storage().data_ptr()

                )



    @requires_cuda

    def test_caching(self):

        

        test_configs = [

            (False, False),                                         

            (True, False),                                       

            (False, True),                                       

            (True, True),                                      

        ]

        for pin_memory, share_memory in test_configs:

            with self.subTest(pin_memory=pin_memory, share_memory=share_memory):

                                                    

                tensor1 = torch.randn(4, 4).cuda()

                tensor2 = tensor1.view(16)

                tensor3 = torch.randn(4, 4).cuda()

                state_dict = {

                    "tensor1": tensor1,

                    "tensor2": tensor2,

                    "recursive": {

                        "tensor3": tensor3,

                        "type": TestStruct(tensor1=tensor3.narrow(0, 0, 2)),

                    },

                }



                                                   

                stager = StateDictStager(

                    pin_memory=pin_memory, share_memory=share_memory

                )



                                                          

                cpu_state_dict1 = stager.stage(state_dict)



                                                                     

                num_storages1 = len(stager._cached_storage_mapping)



                                                    

                result, error = compare_state_dicts(state_dict, cpu_state_dict1)

                assert result, (

                    f"First state dict is not equivalent to original: {error}"

                )



                                             

                tensor1.fill_(0)

                tensor3.fill_(0)



                                                           

                cpu_state_dict2 = stager.stage(state_dict)



                                                                      

                num_storages2 = len(stager._cached_storage_mapping)



                                                                                                         

                result, error = compare_state_dicts(state_dict, cpu_state_dict2)

                assert result, (

                    f"Second state dict is not equivalent to modified original: {error}"

                )



                                                                          

                assert num_storages1 == num_storages2, (

                    f"Storage count changed: {num_storages1} vs {num_storages2}"

                )



                                                                                                              

                assert (

                    cpu_state_dict1["tensor1"].storage().data_ptr()

                    == cpu_state_dict2["tensor1"].storage().data_ptr()

                ), "Storage pointers should match for tensor1"

                assert (

                    cpu_state_dict1["tensor2"].storage().data_ptr()

                    == cpu_state_dict2["tensor2"].storage().data_ptr()

                ), "Storage pointers should match for tensor2"

                assert (

                    cpu_state_dict1["recursive"]["tensor3"].storage().data_ptr()

                    == cpu_state_dict2["recursive"]["tensor3"].storage().data_ptr()

                ), "Storage pointers should match for tensor3"



                                                                         

                tensor1.fill_(42.0)



                                                          

                cpu_state_dict3 = stager.stage(state_dict)



                                                                                  

                assert torch.all(cpu_state_dict3["tensor1"] == 42.0), (

                    "Updated values should be reflected in the cached state dict"

                )

                assert torch.all(cpu_state_dict3["tensor2"] == 42.0), (

                    "Updated values should be reflected in the cached state dict"

                )



    @requires_cuda

    def test_tensor_attrs(self):

        

        tensor1 = torch.randn(4, 4).cuda()

        tensor2 = tensor1.view(16)

        tensor3 = torch.randn(4, 4).cuda()



                                          

        tensor1.a = 42

        tensor1.b = 43

        tensor3.c = 44



        state_dict = {

            "tensor1": tensor1,

            "tensor2": tensor2,

            "recursive": {

                "tensor3": tensor3,

                "type": TestStruct(tensor1=tensor3.narrow(0, 0, 2)),

            },

        }



        stager = StateDictStager(pin_memory=True, share_memory=True)

        cpu_state_dict = stager.stage(state_dict)



                                                     

        assert hasattr(cpu_state_dict["tensor1"], "a"), (

            "Tensor attribute 'a' was not preserved"

        )

        assert cpu_state_dict["tensor1"].a == 42, (

            "Tensor attribute 'a' has incorrect value"

        )

        assert hasattr(cpu_state_dict["tensor1"], "b"), (

            "Tensor attribute 'b' was not preserved"

        )

        assert cpu_state_dict["tensor1"].b == 43, (

            "Tensor attribute 'b' has incorrect value"

        )

        assert hasattr(cpu_state_dict["recursive"]["tensor3"], "c"), (

            "Tensor attribute 'c' was not preserved"

        )

        assert cpu_state_dict["recursive"]["tensor3"].c == 44, (

            "Tensor attribute 'c' has incorrect value"

        )



    @requires_cuda

    def test_different_dtypes(self):

        

                                              

        tensors = {

            "float32": torch.randn(4, 4, dtype=torch.float32).cuda(),

            "float64": torch.randn(4, 4, dtype=torch.float64).cuda(),

            "int32": torch.randint(-100, 100, (4, 4), dtype=torch.int32).cuda(),

            "int64": torch.randint(-100, 100, (4, 4), dtype=torch.int64).cuda(),

            "bool": torch.randint(0, 2, (4, 4), dtype=torch.bool).cuda(),

        }



                                                

        state_dict = tensors.copy()



        stager = StateDictStager()

        cpu_state_dict = stager.stage(state_dict)



                                                                                         

        for dtype_name, original_tensor in tensors.items():

            cpu_tensor = cpu_state_dict[dtype_name]

            self.assertEqual(

                cpu_tensor.device.type, "cpu", f"Tensor {dtype_name} should be on CPU"

            )

            self.assertEqual(

                cpu_tensor.dtype,

                original_tensor.dtype,

                f"Tensor {dtype_name} has incorrect dtype",

            )

            self.assertTrue(

                torch.allclose(cpu_tensor, original_tensor.cpu()),

                f"Tensor {dtype_name} has incorrect values",

            )



    @requires_cuda

    def test_empty_tensors(self):

        

        test_configs = [

            (False, False),                                         

            (True, False),                                       

            (False, True),                                       

            (True, True),                                      

        ]

        for pin_memory, share_memory in test_configs:

            with self.subTest(pin_memory=pin_memory, share_memory=share_memory):

                                                            

                tensors = {

                    "empty_0d": torch.tensor([], dtype=torch.float32).cuda(),

                    "empty_1d": torch.tensor([], dtype=torch.float32).reshape(0).cuda(),

                    "empty_2d": torch.tensor([], dtype=torch.float32)

                    .reshape(0, 0)

                    .cuda(),

                    "empty_3d": torch.tensor([], dtype=torch.float32)

                    .reshape(0, 0, 0)

                    .cuda(),

                    "zero_dim": torch.tensor(0.0).cuda(),                 

                }



                                                        

                state_dict = tensors.copy()



                cpu_state_dict = StateDictStager(pin_memory, share_memory).stage(

                    state_dict

                )



                                                                           

                for tensor_name, original_tensor in tensors.items():

                    cpu_tensor = cpu_state_dict[tensor_name]



                    self.assertEqual(

                        cpu_tensor.device.type,

                        "cpu",

                        f"Tensor {tensor_name} should be on CPU",

                    )

                    self.assertEqual(

                        cpu_tensor.shape,

                        original_tensor.shape,

                        f"Tensor {tensor_name} has incorrect shape",

                    )

                    self.assertEqual(

                        cpu_tensor.dtype,

                        original_tensor.dtype,

                        f"Tensor {tensor_name} has incorrect dtype",

                    )



    @requires_cuda

    def test_complex_storage_sharing(self):

        

                              

        base_tensor = torch.randn(10, 10).cuda()



                                                            

        view1 = base_tensor.view(100)

        view2 = base_tensor.view(10, 10)

        slice1 = base_tensor[2:8, 2:8]

        slice2 = base_tensor[:, :5]

        slice3 = view1[10:60]



                                                

        state_dict = {

            "base": base_tensor,

            "view1": view1,

            "view2": view2,

            "slice1": slice1,

            "slice2": slice2,

            "slice3": slice3,

        }

        cpu_state_dict = StateDictStager().stage(state_dict)



                                                                   

        result, error = compare_state_dicts(state_dict, cpu_state_dict)

        self.assertTrue(result, f"State dicts are not equivalent: {error}")



                                             

                                                         

        storage_ptr = cpu_state_dict["base"].storage().data_ptr()

        self.assertEqual(

            cpu_state_dict["view1"].storage().data_ptr(),

            storage_ptr,

            "view1 should share storage with base",

        )

        self.assertEqual(

            cpu_state_dict["view2"].storage().data_ptr(),

            storage_ptr,

            "view2 should share storage with base",

        )

        self.assertEqual(

            cpu_state_dict["slice1"].storage().data_ptr(),

            storage_ptr,

            "slice1 should share storage with base",

        )

        self.assertEqual(

            cpu_state_dict["slice2"].storage().data_ptr(),

            storage_ptr,

            "slice2 should share storage with base",

        )

        self.assertEqual(

            cpu_state_dict["slice3"].storage().data_ptr(),

            storage_ptr,

            "slice3 should share storage with base",

        )



                                                                            

        cpu_state_dict["base"].fill_(42.0)

        self.assertTrue(

            torch.all(cpu_state_dict["view1"] == 42.0),

            "view1 should reflect changes to base",

        )

        self.assertTrue(

            torch.all(cpu_state_dict["view2"] == 42.0),

            "view2 should reflect changes to base",

        )

        self.assertTrue(

            torch.all(cpu_state_dict["slice1"] == 42.0),

            "slice1 should reflect changes to base",

        )

        self.assertTrue(

            torch.all(cpu_state_dict["slice2"] == 42.0),

            "slice2 should reflect changes to base",

        )

        self.assertTrue(

            torch.all(cpu_state_dict["slice3"] == 42.0),

            "slice3 should reflect changes to base",

        )



    @requires_cuda

    def test_dataclasses(self):

                        

        tensor1 = torch.randn(4, 4).cuda()

        tensor2 = torch.randn(8, 8).cuda()

        tensor3 = torch.randn(2, 6).cuda()

        tensor4 = torch.randn(3, 5).cuda()



                                    

        nested = NestedTensorStruct(tensor=tensor3)

        complex_dc = ComplexDataClass(

            tensor=tensor1, name="test", values=[1.0, 2.0, 3.0], nested=nested

        )

        frozen_dc = FrozenDataClass(tensor=tensor4)



                                                    

        state_dict = {

            "regular_tensor": tensor2,

            "complex_dataclass": complex_dc,

            "frozen_dataclass": frozen_dc,

        }



                              

        stager = StateDictStager(pin_memory=False, share_memory=False)

        cpu_state_dict = stager.stage(state_dict)



                               

        self.assertEqual(cpu_state_dict["regular_tensor"].device.type, "cpu")

        self.assertTrue(torch.allclose(cpu_state_dict["regular_tensor"], tensor2.cpu()))



                                  

        complex_cpu = cpu_state_dict["complex_dataclass"]

        self.assertEqual(complex_cpu.name, "test")

        self.assertEqual(complex_cpu.values, [1.0, 2.0, 3.0])

        self.assertEqual(complex_cpu.tensor.device.type, "cpu")

        self.assertTrue(torch.allclose(complex_cpu.tensor, tensor1.cpu()))



                                                          

        nested_cpu = complex_cpu.nested

        self.assertEqual(nested_cpu.value, 42)

        self.assertEqual(nested_cpu.tensor.device.type, "cpu")

        self.assertTrue(torch.allclose(nested_cpu.tensor, tensor3.cpu()))



                                 

        frozen_cpu = cpu_state_dict["frozen_dataclass"]

        self.assertEqual(frozen_cpu.value, 100)

        self.assertEqual(frozen_cpu.tensor.device.type, "cpu")

        self.assertTrue(torch.allclose(frozen_cpu.tensor, tensor4.cpu()))



                                                                                   

        tensor1.fill_(99.0)

        tensor3.fill_(88.0)

        tensor4.fill_(77.0)



        self.assertFalse(torch.allclose(complex_cpu.tensor, tensor1.cpu()))

        self.assertFalse(torch.allclose(nested_cpu.tensor, tensor3.cpu()))

        self.assertFalse(torch.allclose(frozen_cpu.tensor, tensor4.cpu()))



    def test_cpu_storage_independence(self):

        

                             

        tensor1 = torch.randn(4, 4)

        tensor2 = torch.randn(8, 8)



                                                

        state_dict = {

            "tensor1": tensor1,

            "tensor2": tensor2,

        }



        cpu_state_dict = StateDictStager().stage(state_dict)

        cpu_tensor1 = cpu_state_dict["tensor1"]

        cpu_tensor2 = cpu_state_dict["tensor2"]



                                                                                               

        self.assertNotEqual(

            tensor1.storage().data_ptr(),

            cpu_tensor1.storage().data_ptr(),

            "CPU tensor should have a different storage pointer than the original tensor",

        )

        self.assertNotEqual(

            tensor2.storage().data_ptr(),

            cpu_tensor2.storage().data_ptr(),

            "CPU tensor should have a different storage pointer than the original tensor",

        )



        self.assertTrue(

            torch.allclose(tensor1, cpu_tensor1),

            "CPU tensor should have the same values as the original tensor",

        )

        self.assertTrue(

            torch.allclose(tensor2, cpu_tensor2),

            "CPU tensor should have the same values as the original tensor",

        )



                                                                                      

        cloned_orginial1 = tensor1.clone()

        cloned_orginia2 = tensor2.clone()

        tensor1.fill_(99.0)

        tensor2.fill_(88.0)



        self.assertFalse(torch.allclose(cloned_orginial1, tensor1))

        self.assertTrue(

            torch.allclose(cloned_orginial1, cpu_tensor1),

            "CPU tensor should have the same values as the original tensor",

        )

        self.assertTrue(

            torch.allclose(cloned_orginia2, cpu_tensor2),

            "CPU tensor should have the same values as the original tensor",

        )



    @requires_cuda

    def test_tensor_pinned_and_shared(self):

        

                             

        tensor1 = torch.randn(4, 4).cuda()

        tensor2 = torch.randn(8, 8).cuda()



                                                

        state_dict = {

            "tensor1": tensor1,

            "tensor2": tensor2,

        }



                                                              

        test_configs = [

            (False, False),                                        

            (True, False),                                       

            (False, True),                                       

            (True, True),                                      

        ]



        for pin_memory, share_memory in test_configs:

            with self.subTest(pin_memory=pin_memory, share_memory=share_memory):

                                                           

                stager = StateDictStager(

                    pin_memory=pin_memory, share_memory=share_memory

                )

                cpu_state_dict = stager.stage(state_dict)



                                        

                cpu_tensor1 = cpu_state_dict["tensor1"]

                cpu_tensor2 = cpu_state_dict["tensor2"]



                                      

                self.assertEqual(

                    cpu_tensor1.device.type, "cpu", "Staged tensor should be on CPU"

                )

                self.assertEqual(

                    cpu_tensor2.device.type, "cpu", "Staged tensor should be on CPU"

                )



                                      

                self.assertTrue(

                    torch.allclose(cpu_tensor1, tensor1.cpu()),

                    "CPU tensor should have the same values as the original tensor",

                )

                self.assertTrue(

                    torch.allclose(cpu_tensor2, tensor2.cpu()),

                    "CPU tensor should have the same values as the original tensor",

                )



                                             

                self.assertEqual(

                    cpu_tensor1.is_pinned(),

                    pin_memory,

                    f"Tensor pinned status should be {pin_memory}",

                )

                self.assertEqual(

                    cpu_tensor2.is_pinned(),

                    pin_memory,

                    f"Tensor pinned status should be {pin_memory}",

                )



                                             

                self.assertEqual(

                    cpu_tensor1.is_shared(),

                    share_memory,

                    f"Tensor shared status should be {share_memory}",

                )

                self.assertEqual(

                    cpu_tensor2.is_shared(),

                    share_memory,

                    f"Tensor shared status should be {share_memory}",

                )



                                                                          

                if share_memory:

                                                                                  

                    self.assertTrue(

                        cpu_tensor1.storage().is_shared(),

                        "When share_memory=True, tensor storage should be shared",

                    )

                    self.assertTrue(

                        cpu_tensor2.storage().is_shared(),

                        "When share_memory=True, tensor storage should be shared",

                    )

                else:

                                                                                  

                    self.assertFalse(

                        cpu_tensor1.storage().is_shared(),

                        "When share_memory=False, tensor storage should not be shared",

                    )

                    self.assertFalse(

                        cpu_tensor2.storage().is_shared(),

                        "When share_memory=False, tensor storage should not be shared",

                    )





class TestDTensorStateDictStager(DTensorTestBase):

    @with_comms

    @requires_nccl()

    @skip_if_lt_x_gpu(2)

    def test_dtensor(self):

        

                          

        device_mesh = dist.DeviceMesh("cuda", list(range(dist.get_world_size())))

        tensor = torch.randn(3, 3, device="cuda")

        dtensor = DTensor.from_local(tensor, device_mesh, [Shard(0)])



        dtensor = dtensor + 1

        dtensor = dtensor * 2



        state_dict = {

            "dtensor": dtensor,

        }



        stager = StateDictStager(pin_memory=True, share_memory=True)

        cpu_state_dict = stager.stage(state_dict)



                                                             

        self.assertTrue(torch.allclose(dtensor.to_local(), (tensor + 1) * 2))

        self.assertTrue(

            torch.allclose(

                cpu_state_dict["dtensor"].to_local(), dtensor.to_local().cpu()

            )

        )

        self.assertEqual(cpu_state_dict["dtensor"]._spec, dtensor._spec)

        self.assertEqual(cpu_state_dict["dtensor"].size(), dtensor.size())





class TestReplicationStager(DTensorTestBase):

    



    @property

    def backend(self) -> str:

        return "cpu:gloo,cuda:nccl"



    def _create_simple_state_dict(self, rank: int) -> dict:

        

                                             

        torch.manual_seed(42 + rank)                           



        return {

            "layer1.weight": torch.randn(64, 128, device="cpu"),

            "layer1.bias": torch.randn(64, device="cpu"),

            "layer2.weight": torch.randn(32, 64, device="cpu"),

            "layer2.bias": torch.randn(32, device="cpu"),

            "nested": {

                "param": torch.randn(16, 16, device="cpu"),

                "buffer": torch.randn(8, device="cpu"),

            },

            "scalar": torch.tensor(float(rank), device="cpu"),

        }



    def _verify_simple_state_dict_replication(

        self, replicated_dict: dict, rank: int, partner_rank: int

    ):

        

                                                                           

        expected_dict = self._create_simple_state_dict(partner_rank)



        def compare_tensors(actual, expected, path=""):

            if isinstance(actual, dict) and isinstance(expected, dict):

                self.assertEqual(

                    actual.keys(), expected.keys(), f"Keys mismatch at {path}"

                )

                for key in actual:

                    compare_tensors(

                        actual[key], expected[key], f"{path}.{key}" if path else key

                    )

            elif isinstance(actual, torch.Tensor) and isinstance(

                expected, torch.Tensor

            ):

                self.assertEqual(

                    actual.device.type, "cpu", f"Tensor at {path} should be on CPU"

                )

                self.assertEqual(

                    actual.shape, expected.shape, f"Shape mismatch at {path}"

                )

                self.assertEqual(

                    actual.dtype, expected.dtype, f"Dtype mismatch at {path}"

                )

                self.assertTrue(

                    torch.equal(actual, expected), f"Values mismatch at {path}"

                )

            else:

                self.assertEqual(actual, expected, f"Value mismatch at {path}")



        compare_tensors(replicated_dict, expected_dict)



    def _create_dtensor_state_dict(self, rank: int, device_mesh: DeviceMesh) -> dict:

        

                                                                

                                                                                        

        global_size = 128

        global_tensor = torch.arange(0, global_size * 16, dtype=torch.float32).reshape(

            global_size, 16

        )



                                                                      

        sharded_dtensor = distribute_tensor(global_tensor, device_mesh, [Shard(0)])



                                                                        

        replicated_global = torch.full(

            (8, 8), float(global_size * 100), dtype=torch.float32, device="cpu"

        )

        replicated_dtensor = distribute_tensor(

            replicated_global, device_mesh, [Replicate()]

        )



        return {

            "sharded_param": sharded_dtensor,

            "replicated_param": replicated_dtensor,

            "rank_scalar": torch.tensor(float(rank), device="cpu"),

        }



    def _verify_dtensor_replication(

        self, replicated_dict: dict, rank: int, partner_rank: int

    ):

        

                                

        if "sharded_param" in replicated_dict:

            replicated_sharded = replicated_dict["sharded_param"]

            self.assertIsInstance(replicated_sharded, DTensor, "Should receive DTensor")



                                                     

            replicated_local = replicated_sharded.to_local()



                                                                        

            expected_global = torch.arange(0, 128 * 16, dtype=torch.float32).reshape(

                128, 16

            )



                                                               

            world_size = dist.get_world_size()

            shard_size = 128 // world_size

            start_idx = partner_rank * shard_size

            end_idx = (partner_rank + 1) * shard_size

            expected_local = expected_global[start_idx:end_idx]



            self.assertTrue(

                torch.equal(replicated_local, expected_local),

                "Sharded DTensor value mismatch",

            )



                                                  

            self.assertEqual(

                replicated_sharded._spec.placements[0].__class__.__name__,

                "Shard",

                "DTensor should maintain Shard placement",

            )



                                   

        if "replicated_param" in replicated_dict:

            replicated_replicated = replicated_dict["replicated_param"]

            self.assertIsInstance(

                replicated_replicated, DTensor, "Should receive DTensor"

            )



                                                    

            replicated_local = replicated_replicated.to_local()



                                                        

            expected_value = float(128 * 100)

            expected_tensor = torch.full(

                (8, 8), expected_value, dtype=torch.float32, device="cpu"

            )



            self.assertTrue(

                torch.equal(replicated_local, expected_tensor),

                "Replicated DTensor value mismatch",

            )



                                                  

            self.assertEqual(

                replicated_replicated._spec.placements[0].__class__.__name__,

                "Replicate",

                "DTensor should maintain Replicate placement",

            )



                                

        if "rank_scalar" in replicated_dict:

            self.assertEqual(

                replicated_dict["rank_scalar"].item(),

                float(partner_rank),

                f"Rank scalar should be {partner_rank}, got {replicated_dict['rank_scalar'].item()}",

            )



    def _create_sharded_tensor_state_dict(self, rank: int, world_size: int) -> dict:

        

                                                        

        global_size = 64

        shard_size = global_size // world_size

        start_idx = rank * shard_size

        end_idx = (rank + 1) * shard_size



                                                       

        local_tensor = torch.arange(

            start_idx * 8, end_idx * 8, dtype=torch.float32, device="cpu"

        ).reshape(shard_size, 8)



                                                           

        sharded_tensor = init_from_local_shards(

            [

                ShardedTensorShard(

                    tensor=local_tensor,

                    metadata=ShardMetadata(

                        shard_offsets=[start_idx, 0],

                        shard_sizes=[shard_size, 8],

                        placement=f"rank:{rank}/cpu",

                    ),

                )

            ],

            global_size,

            8,

        )



        return {

            "sharded_tensor": sharded_tensor,

            "rank_scalar": torch.tensor(float(rank), device="cpu"),

        }



    def _verify_sharded_tensor_replication(

        self, replicated_dict: dict, rank: int, partner_rank: int

    ):

        

                               

        if "sharded_tensor" in replicated_dict:

            replicated_sharded = replicated_dict["sharded_tensor"]

            self.assertIsInstance(

                replicated_sharded, ShardedTensor, "Should receive ShardedTensor"

            )



                                                           

            local_shards = replicated_sharded.local_shards()

            self.assertEqual(

                len(local_shards), 1, "Should have exactly one local shard"

            )



            local_shard = local_shards[0]

            replicated_local = local_shard.tensor



                                                                        

            world_size = dist.get_world_size()

            global_size = 64

            shard_size = global_size // world_size

            start_idx = partner_rank * shard_size

            end_idx = (partner_rank + 1) * shard_size



            expected_local = torch.arange(

                start_idx * 8, end_idx * 8, dtype=torch.float32, device="cpu"

            ).reshape(shard_size, 8)



            self.assertTrue(

                torch.equal(replicated_local, expected_local),

                "Sharded tensor value mismatch",

            )



                                                

            expected_metadata = ShardMetadata(

                shard_offsets=[start_idx, 0],

                shard_sizes=[shard_size, 8],

                placement=f"rank:{partner_rank}/cpu",

            )

            self.assertEqual(

                local_shard.metadata.shard_offsets,

                expected_metadata.shard_offsets,

                "Shard offsets should match",

            )

            self.assertEqual(

                local_shard.metadata.shard_sizes,

                expected_metadata.shard_sizes,

                "Shard sizes should match",

            )



                                

        if "rank_scalar" in replicated_dict:

            self.assertEqual(

                replicated_dict["rank_scalar"].item(),

                float(partner_rank),

                f"Rank scalar should be {partner_rank}, got {replicated_dict['rank_scalar'].item()}",

            )



    @with_comms

    @skip_if_lt_x_gpu(4)

    def test_replication_basic(self):

        

        world_size = dist.get_world_size()



        current_rank = dist.get_rank()



                                                        

        state_dict = self._create_simple_state_dict(current_rank)



                                       

        stager = _ReplicationStager(

            pg=dist.new_group(backend=dist.Backend.GLOO),

            timeout=timedelta(seconds=30),

            device=torch.device("cpu"),

        )



                             

        replicated_dict = stager.stage(state_dict)



                                         

        partner_rank = (current_rank + world_size // 2) % world_size



                                    

        self._verify_simple_state_dict_replication(

            replicated_dict, current_rank, partner_rank

        )



                  

        stager.close()



    @with_comms

    @skip_if_lt_x_gpu(4)

    def test_replication_dtensors(self):

        

        world_size = dist.get_world_size()



        current_rank = dist.get_rank()



                                                 

        device_mesh = DeviceMesh("cpu", list(range(world_size)))



                                                                         

        state_dict = self._create_dtensor_state_dict(current_rank, device_mesh)



                                       

        stager = _ReplicationStager(

            pg=dist.group.WORLD,

            timeout=timedelta(seconds=30),

            device=torch.device("cpu"),

        )



                             

        result = stager.stage(state_dict)



                             

        from concurrent.futures import Future



        if isinstance(result, Future):

            replicated_dict = result.result()

        else:

            replicated_dict = result



                                    

        partner_rank = (current_rank + world_size // 2) % world_size



                                                           

        self._verify_dtensor_replication(replicated_dict, current_rank, partner_rank)



                  

        stager.close()



    @with_comms

    @skip_if_lt_x_gpu(4)

    def test_replication_sharded_tensors(self):

        

        world_size = dist.get_world_size()



        current_rank = dist.get_rank()



                                                       

        state_dict = self._create_sharded_tensor_state_dict(current_rank, world_size)



                                       

        stager = _ReplicationStager(

            pg=dist.group.WORLD,

            timeout=timedelta(seconds=30),

            device=torch.device("cpu"),

        )



                             

        result = stager.stage(state_dict)



                             

        from concurrent.futures import Future



        if isinstance(result, Future):

            replicated_dict = result.result()

        else:

            replicated_dict = result



                                    

        partner_rank = (current_rank + world_size // 2) % world_size



                                                                 

        self._verify_sharded_tensor_replication(

            replicated_dict, current_rank, partner_rank

        )



                  

        stager.close()



    @with_comms

    @skip_if_lt_x_gpu(4)

    def test_replication_persistence(self):

        

        world_size = dist.get_world_size()



        current_rank = dist.get_rank()



                                                                    

        with tempfile.TemporaryDirectory() as _:

                                             

            state_dict = self._create_simple_state_dict(current_rank)



                                                               

            stager = _ReplicationStager(

                pg=dist.group.WORLD,

                timeout=timedelta(seconds=30),

                device=torch.device("cpu"),

                storage_dir=None,                                 

            )



                                                        

            stager.stage(state_dict)



                                             

            partner_rank = (current_rank + world_size // 2) % world_size



                                                                    

            expected_path = stager._get_persisted_path(current_rank, partner_rank)



            self.assertTrue(

                os.path.exists(expected_path),

                f"Persisted file should exist at {expected_path}",

            )



                                                      

            self.assertTrue(

                os.path.isdir(stager._storage_dir), "Storage directory should exist"

            )

            self.assertTrue(

                stager._storage_dir.startswith(tempfile.gettempdir()),

                "Default storage directory should be in system temp directory",

            )



                                                                               

            loaded_state_dict = torch.load(expected_path)

            self._verify_simple_state_dict_replication(

                loaded_state_dict, current_rank, partner_rank

            )



                      

            stager.close()



                                          

        with tempfile.TemporaryDirectory() as custom_storage_dir:

                                        

            custom_subdir = os.path.join(custom_storage_dir, "custom_replication_test")



                                             

            state_dict = self._create_simple_state_dict(current_rank)



                                                       

            stager = _ReplicationStager(

                pg=dist.group.WORLD,

                timeout=timedelta(seconds=30),

                device=torch.device("cpu"),

                storage_dir=custom_subdir,

            )



                                                        

            stager.stage(state_dict)



                                                                  

            self.assertEqual(

                stager._storage_dir,

                custom_subdir,

                "Should use custom storage directory",

            )

            self.assertTrue(

                os.path.isdir(custom_subdir),

                "Custom storage directory should be created",

            )



                                                         

            expected_path = stager._get_persisted_path(current_rank, partner_rank)



            self.assertTrue(

                os.path.exists(expected_path),

                f"Persisted file should exist in custom directory at {expected_path}",

            )



                                                      

            loaded_state_dict = torch.load(expected_path)

            self._verify_simple_state_dict_replication(

                loaded_state_dict, current_rank, partner_rank

            )



                      

            stager.close()





if __name__ == "__main__":

    run_tests()

