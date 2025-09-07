                                                 



import importlib

import json

import os



import torch

import torch.distributed.checkpoint as dist_cp

from torch import distributed as dist

from torch.distributed.checkpoint._consolidate_hf_safetensors import (

    _calculate_max_contiguous_elements,

    _write_sub_tensor_to_file_optimized,

    consolidate_safetensors_files,

    consolidate_safetensors_files_on_every_rank,

)

from torch.distributed.checkpoint._hf_utils import _metadata_fn

from torch.distributed.device_mesh import init_device_mesh

from torch.distributed.tensor import DTensor, Shard

from torch.testing._internal.common_utils import run_tests

from torch.testing._internal.distributed._tensor.common_dtensor import (

    DTensorTestBase,

    skip_if_lt_x_gpu,

    with_comms,

)

from torch.testing._internal.distributed.checkpoint_utils import with_temp_dir





class TestConsolidateHFSafeTensors(DTensorTestBase):

    def _create_d_tensors(self) -> None:

        global_tensor = torch.arange(16, dtype=torch.float).view(4, 4)

        mesh_shape = (self.world_size,)

        mesh_1d = init_device_mesh(self.device_type, mesh_shape)



                                                    

        rows_per_rank = global_tensor.shape[0] // self.world_size

        start_row = self.rank * rows_per_rank

        end_row = start_row + rows_per_rank

        local_tensor = global_tensor[start_row:end_row].clone()



                                               

        dtensor = DTensor.from_local(

            local_tensor,

            device_mesh=mesh_1d,

            placements=[Shard(0)],

            shape=global_tensor.shape,

            stride=(4, 1),

        )



                                                       

        cols_per_rank = global_tensor.shape[1] // self.world_size

        start_col = self.rank * cols_per_rank

        end_col = start_col + cols_per_rank

        local_tensor_col = global_tensor[:, start_col:end_col].clone()



                                                  

        dtensor_col = DTensor.from_local(

            local_tensor_col,

            device_mesh=mesh_1d,

            placements=[Shard(1)],                        

            shape=global_tensor.shape,

            stride=(4, 1),

        )



        state_dict_to_save = {"dtensor": dtensor, "dtensor_col": dtensor_col}

        dist_cp.save(

            state_dict=state_dict_to_save,

            storage_writer=dist_cp.HuggingFaceStorageWriter(

                path=self.temp_dir, save_distributed=True

            ),

        )

        dist.barrier()

        os.sync()



    @with_comms

    @with_temp_dir

    @skip_if_lt_x_gpu(2)

    def test_consolidate_to_one_file(self) -> None:

        if importlib.util.find_spec("safetensors") is None:

            print("safetensors not installed")

            return

        import safetensors



        checkpoint_dir = self.temp_dir

        output_dir = os.path.join(checkpoint_dir, "consolidated")

        os.makedirs(output_dir, exist_ok=True)



        self._create_d_tensors()



        global_tensor = torch.arange(16, dtype=torch.float).view(4, 4)



        if self.rank == 0:

            consolidate_safetensors_files(

                checkpoint_dir,

                output_dir,

                fqn_to_index_mapping={"dtensor": 1, "dtensor_col": 1},

            )



            file_path = os.path.join(output_dir, "model-00001-of-00001.safetensors")

            loaded_dict = safetensors.torch.load_file(file_path)

            self.assertEqual(loaded_dict.keys(), {"dtensor", "dtensor_col"})

            self.assertTrue(torch.equal(loaded_dict["dtensor"], global_tensor))

            self.assertTrue(torch.equal(loaded_dict["dtensor_col"], global_tensor))



            with open(os.path.join(output_dir, _metadata_fn)) as f:

                metadata = json.load(f)

                self.assertEqual(metadata["metadata"]["total_size"], 16 * 4 * 2)

                self.assertEqual(

                    metadata["weight_map"],

                    {

                        "dtensor": "model-00001-of-00001.safetensors",

                        "dtensor_col": "model-00001-of-00001.safetensors",

                    },

                )



        dist.barrier()



    @with_comms

    @with_temp_dir

    @skip_if_lt_x_gpu(2)

    def test_consolidate_to_two_files(self):

        if importlib.util.find_spec("safetensors") is None:

            print("safetensors not installed")

            return

        import safetensors



        checkpoint_dir = self.temp_dir

        output_dir = os.path.join(checkpoint_dir, "consolidated")

        os.makedirs(output_dir, exist_ok=True)



        self._create_d_tensors()



        global_tensor = torch.arange(16, dtype=torch.float).view(4, 4)



        if self.rank == 0:

            fqn_to_index_mapping = {"dtensor": 1, "dtensor_col": 2}

            consolidate_safetensors_files(

                checkpoint_dir, output_dir, fqn_to_index_mapping=fqn_to_index_mapping

            )



            file1_path = os.path.join(output_dir, "model-00001-of-00002.safetensors")

            file2_path = os.path.join(output_dir, "model-00002-of-00002.safetensors")



            loaded_dict = safetensors.torch.load_file(file1_path)

            self.assertEqual(loaded_dict.keys(), {"dtensor"})

            self.assertTrue(torch.equal(loaded_dict["dtensor"], global_tensor))



            loaded_dict_col = safetensors.torch.load_file(file2_path)

            self.assertEqual(loaded_dict_col.keys(), {"dtensor_col"})

            self.assertTrue(torch.equal(loaded_dict_col["dtensor_col"], global_tensor))



            with open(os.path.join(output_dir, _metadata_fn)) as f:

                metadata = json.load(f)

                self.assertEqual(metadata["metadata"]["total_size"], 16 * 4 * 2)

                self.assertEqual(

                    metadata["weight_map"],

                    {

                        "dtensor": "model-00001-of-00002.safetensors",

                        "dtensor_col": "model-00002-of-00002.safetensors",

                    },

                )

        dist.barrier()



    def test_calculate_max_contiguous_elements_validations(self) -> None:

        



                                     

        with self.assertRaisesRegex(ValueError, "Input lists cannot be empty"):

            _calculate_max_contiguous_elements([], [2, 3], [4, 5])



                                                 

        with self.assertRaisesRegex(

            ValueError, "All input lists must have the same length"

        ):

            _calculate_max_contiguous_elements([1], [2, 3], [4, 5])



                                               

        with self.assertRaisesRegex(

            ValueError, "Index .* at dimension .* is out of bounds for sub-tensor shape"

        ):

            _calculate_max_contiguous_elements(

                [2, 1], [2, 3], [4, 5]

            )                                     



                                                                           

        with self.assertRaisesRegex(

            ValueError,

            "Sub-tensor dimension .* at position .* exceeds tensor dimension",

        ):

            _calculate_max_contiguous_elements(

                [1, 2], [2, 6], [4, 5]

            )                                         



    def test_calculate_max_contiguous_elements_valid_cases(self) -> None:

        



                                                  

        result = _calculate_max_contiguous_elements([2], [5], [10])

        self.assertEqual(result, 3)                                



                                                                 

        result = _calculate_max_contiguous_elements([1, 0], [3, 4], [6, 4])

        self.assertEqual(result, 8)                                   



                                                                     

        result = _calculate_max_contiguous_elements([1, 2], [3, 4], [6, 8])

        self.assertEqual(result, 2)                                       



                                                                        

        result = _calculate_max_contiguous_elements([1, 0, 0], [3, 2, 4], [5, 2, 4])

        self.assertEqual(result, 16)                                               



                                           

        result = _calculate_max_contiguous_elements([2, 3], [3, 4], [6, 8])

        self.assertEqual(result, 1)                            



                                                     

        result = _calculate_max_contiguous_elements([0, 0], [2, 5], [4, 5])

        self.assertEqual(result, 10)                                    



                                                                            

                                                                                      

        result = _calculate_max_contiguous_elements([1, 0], [3, 2], [4, 8])

        self.assertEqual(

            result, 2

        )                                                                     



                                                                  

        result = _calculate_max_contiguous_elements([0, 0], [2, 3], [6, 10])

        self.assertEqual(

            result, 3

        )                                                                     



    @with_comms

    @with_temp_dir

    @skip_if_lt_x_gpu(2)

    def test_consolidate_with_two_ranks(self):

        if importlib.util.find_spec("safetensors") is None:

            print("safetensors not installed")

            return

        import safetensors



        checkpoint_dir = self.temp_dir

        output_dir = os.path.join(checkpoint_dir, "consolidated")

        os.makedirs(output_dir, exist_ok=True)



        self._create_d_tensors()



        global_tensor = torch.arange(16, dtype=torch.float).view(4, 4)



        fqn_to_index_mapping = {"dtensor": 1, "dtensor_col": 2}

        consolidate_safetensors_files_on_every_rank(

            checkpoint_dir, output_dir, fqn_to_index_mapping=fqn_to_index_mapping

        )



        file1_path = os.path.join(output_dir, "model-00001-of-00002.safetensors")

        file2_path = os.path.join(output_dir, "model-00002-of-00002.safetensors")



        loaded_dict = safetensors.torch.load_file(file1_path)

        self.assertEqual(loaded_dict.keys(), {"dtensor"})

        self.assertTrue(torch.equal(loaded_dict["dtensor"], global_tensor))



        loaded_dict_col = safetensors.torch.load_file(file2_path)

        self.assertEqual(loaded_dict_col.keys(), {"dtensor_col"})

        self.assertTrue(torch.equal(loaded_dict_col["dtensor_col"], global_tensor))



        dist.barrier()



    @with_comms

    @with_temp_dir

    @skip_if_lt_x_gpu(2)

    def test_consolidate_one_file_with_two_ranks(self):

        if importlib.util.find_spec("safetensors") is None:

            print("safetensors not installed")

            return

        import safetensors



                                                                      

                                                      

                                                                                 

        checkpoint_dir = self.temp_dir

        output_dir = os.path.join(checkpoint_dir, "consolidated")

        os.makedirs(output_dir, exist_ok=True)



        self._create_d_tensors()



        global_tensor = torch.arange(16, dtype=torch.float).view(4, 4)



        fqn_to_index_mapping = {"dtensor": 1, "dtensor_col": 1}

        consolidate_safetensors_files_on_every_rank(

            checkpoint_dir, output_dir, fqn_to_index_mapping=fqn_to_index_mapping

        )



        file1_path = os.path.join(output_dir, "model-00001-of-00001.safetensors")



        loaded_dict = safetensors.torch.load_file(file1_path)

        self.assertEqual(loaded_dict.keys(), {"dtensor", "dtensor_col"})

        self.assertTrue(torch.equal(loaded_dict["dtensor"], global_tensor))

        self.assertTrue(torch.equal(loaded_dict["dtensor_col"], global_tensor))



    def test_write_sub_tensor_to_file_optimized(self) -> None:

        



                                                          

        full_tensor_shape = [4, 6]

        sub_tensor_shape = [2, 6]

        sub_tensor_offsets = [1, 0]

        element_size = 4           



                          

        sub_tensor_data = torch.arange(12, dtype=torch.float32)

        sub_tensor_bytes = sub_tensor_data.numpy().tobytes()



                                   

        full_tensor_buffer = bytearray(4 * 6 * element_size)

        full_tensor_mv = memoryview(full_tensor_buffer)



                           

        _write_sub_tensor_to_file_optimized(

            full_tensor_mv,

            sub_tensor_bytes,

            element_size,

            full_tensor_shape,

            sub_tensor_offsets,

            sub_tensor_shape,

        )



                           

        result_tensor = torch.frombuffer(full_tensor_buffer, dtype=torch.float32).view(

            4, 6

        )

        expected_tensor = torch.zeros(4, 6, dtype=torch.float32)

        expected_tensor[1:3, :] = sub_tensor_data.view(2, 6)



        self.assertTrue(torch.equal(result_tensor, expected_tensor))



                                           

        full_tensor_shape = [3, 8]

        sub_tensor_shape = [3, 2]

        sub_tensor_offsets = [0, 3]



        sub_tensor_data = torch.arange(6, dtype=torch.float32)

        sub_tensor_bytes = sub_tensor_data.numpy().tobytes()



        full_tensor_buffer = bytearray(3 * 8 * element_size)

        full_tensor_mv = memoryview(full_tensor_buffer)



        _write_sub_tensor_to_file_optimized(

            full_tensor_mv,

            sub_tensor_bytes,

            element_size,

            full_tensor_shape,

            sub_tensor_offsets,

            sub_tensor_shape,

        )



        result_tensor = torch.frombuffer(full_tensor_buffer, dtype=torch.float32).view(

            3, 8

        )

        expected_tensor = torch.zeros(3, 8, dtype=torch.float32)

        expected_tensor[:, 3:5] = sub_tensor_data.view(3, 2)



        self.assertTrue(torch.equal(result_tensor, expected_tensor))





if __name__ == "__main__":

    run_tests()

