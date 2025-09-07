                                   

import torch

import torch.distributed._functional_collectives as funcol

import torch.distributed.tensor._random as random

from torch.distributed.device_mesh import init_device_mesh

from torch.distributed.tensor import Replicate

from torch.distributed.tensor.parallel.api import parallelize_module

from torch.distributed.tensor.parallel.style import ColwiseParallel

from torch.testing._internal.common_distributed import skip_if_lt_x_gpu

from torch.testing._internal.common_utils import run_tests

from torch.testing._internal.distributed._tensor.common_dtensor import (

    DTensorTestBase,

    MLPModule,

    with_comms,

)





class TensorParallelRandomStateTests(DTensorTestBase):

    def get_tensor_slice(self, idx, n, large_tensor):

        shape = large_tensor.shape

        assert shape[0] % n == 0

        local_shape = [shape[0] // n, shape[1]]



        slice_idx = (

            slice(idx * local_shape[0], (idx + 1) * local_shape[0]),

            slice(local_shape[1]),

        )

        return large_tensor[slice_idx]



    def check_gathered_tensors(self, self_rank, size, gathered_tensors, assertFunc):

        for other_rank in range(size):

            if self_rank != other_rank:

                assertFunc(

                    self.get_tensor_slice(self_rank, size, gathered_tensors),

                    self.get_tensor_slice(other_rank, size, gathered_tensors),

                )



    @with_comms

    @skip_if_lt_x_gpu(4)

    def test_model_init(self):

        dp_size = 2

        tp_size = self.world_size // dp_size

        mesh_2d = init_device_mesh(

            self.device_type, (dp_size, tp_size), mesh_dim_names=("dp", "tp")

        )

        dp_mesh = mesh_2d["dp"]

        tp_mesh = mesh_2d["tp"]

        dp_rank = dp_mesh.get_coordinate()[0]

        tp_rank = tp_mesh.get_coordinate()[0]

        self.assertEqual(dp_rank, self.rank // tp_size)

        self.assertEqual(tp_rank, self.rank % tp_size)



        for enable_distribute_flag in [True, False]:

                                          

            model = MLPModule(device="meta")

                                                                             

            model_tp = parallelize_module(

                model,

                tp_mesh,

                {

                    "net1": ColwiseParallel(output_layouts=Replicate()),

                    "net2": ColwiseParallel(output_layouts=Replicate()),

                },

            )

                                                                                     

                                   

                                                                                   

                                                                                  

            torch.cuda.manual_seed(0)



                                                 

            if random._rng_tracker:

                random._rng_tracker.distribute_region_enabled = enable_distribute_flag



            self.assertTrue(model_tp.net1.weight.is_meta)

                                                

            model_tp.to_empty(device=self.device_type)

            model_tp.reset_parameters()

                                                                      

            for dtensor in [model_tp.net1.weight, model_tp.net2.weight]:

                                           

                                                     

                _1d_mesh = dtensor.device_mesh

                assert _1d_mesh.ndim == 1

                self.assertEqual(_1d_mesh, tp_mesh)



                tensor_local = dtensor.to_local()



                                         

                tensor_gather = funcol.all_gather_tensor(

                    tensor_local,

                    gather_dim=0,

                    group=_1d_mesh,

                )

                self.assertEqual(_1d_mesh.get_coordinate()[0], tp_rank)



                                                          

                def tp_weights_assert(tensor1, tensor2):

                    if enable_distribute_flag:

                                                                                                

                        self.assertNotEqual(tensor1, tensor2)

                    else:

                                                                                                

                                                                                  

                        self.assertEqual(tensor1, tensor2)



                self.check_gathered_tensors(

                    tp_rank, tp_size, tensor_gather, tp_weights_assert

                )



                                        

                                         

                tensor_gather = funcol.all_gather_tensor(

                    tensor_local,

                    gather_dim=0,

                    group=dp_mesh,

                )



                                                       

                def dp_weights_assert(tensor1, tensor2):

                                                                                   

                                                                                                         

                                                 

                    self.assertEqual(tensor1, tensor2)



                self.check_gathered_tensors(

                    dp_rank, dp_size, tensor_gather, dp_weights_assert

                )





if __name__ == "__main__":

    run_tests()

