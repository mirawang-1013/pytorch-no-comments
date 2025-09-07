                                                   

                                   



import torch

import torch.distributed._functional_collectives as funcol

from torch.distributed.device_mesh import init_device_mesh

from torch.distributed.tensor import (

    distribute_tensor,

    DTensor,

    Partial,

    Replicate,

    Shard,

)

from torch.distributed.tensor.debug import CommDebugMode

from torch.distributed.tensor.experimental import local_map

from torch.testing._internal.common_distributed import skip_if_lt_x_gpu

from torch.testing._internal.common_utils import run_tests

from torch.testing._internal.distributed._tensor.common_dtensor import (

    DTensorTestBase,

    with_comms,

)





funcol_py = torch.ops.c10d_functional





row_wise = [Shard(0)]                                            

col_wise = [Shard(1)]                                            

replicate = [Replicate()]                                    





def equal_allgather_forward(device_mesh, X, Y):

    eq = torch.tensor([torch.equal(X, Y)], device=X.device)

    eq_gather = funcol.all_gather_tensor(eq, 0, device_mesh)

    return torch.all(eq_gather).item()





def mm_all_gather_forward(device_mesh, A, B):

    local_mm_result = torch.mm(A, B)

    return funcol.all_gather_tensor(local_mm_result, 0, device_mesh).wait()





def mm_forward(A, B):                                                      

    return torch.mm(A, B)





def mm_allreduce_forward(device_mesh, A, B):

    partial_sum_tensor = torch.mm(A, B)

    return funcol.all_reduce(partial_sum_tensor, "sum", device_mesh).wait()





@local_map(

    out_placements=replicate,

    in_placements=(None, col_wise, row_wise),

)

def mm_allreduce_forward_decorated(device_mesh, A, B):

    partial_sum_tensor = torch.mm(A, B)

    return funcol.all_reduce(partial_sum_tensor, "sum", device_mesh).wait()





def mul_forward(X, scalar):                                                      

    return torch.mul(X, scalar)





class TestLocalMap(DTensorTestBase):

    @property

    def world_size(self):

        return 2



                              

    @with_comms

    def test_local_map_correctness(self):

        device_mesh = init_device_mesh(

            device_type=self.device_type, mesh_shape=(self.world_size,)

        )

        comm_mode = CommDebugMode()



                   

        X = torch.randn(16, 8, device=self.device_type, requires_grad=False)

        W = torch.randn(8, 12, device=self.device_type, requires_grad=False)

        Y = torch.mm(X, W)



        X_dt = distribute_tensor(

            X, device_mesh, col_wise

        )                               

        W_dt = distribute_tensor(

            W, device_mesh, row_wise

        )                               



                                                                  

                                                                 

                                                                                           

                                                                                      

                                    

        local_mm_allreduce_forward = local_map(

            mm_allreduce_forward,

            out_placements=replicate,

            in_placements=(None, col_wise, row_wise),

            device_mesh=device_mesh,

        )

        with comm_mode:

            Y_dt = local_mm_allreduce_forward(device_mesh, X_dt, W_dt)



                                            

        self.assertEqual(comm_mode.get_total_counts(), 1)

                                 

        for placement in Y_dt.placements:

            self.assertTrue(placement.is_replicate())

                            

        self.assertEqual(Y_dt.to_local(), Y)



                                             

        with comm_mode:

            Y_dt = mm_allreduce_forward_decorated(device_mesh, X_dt, W_dt)



                                            

        self.assertEqual(comm_mode.get_total_counts(), 1)

                                 

        for placement in Y_dt.placements:

            self.assertTrue(placement.is_replicate())

                            

        self.assertEqual(Y_dt.to_local(), Y)



                                

    @with_comms

    def test_local_map_out_placements(self):

                                                           

        device_mesh = init_device_mesh(

            device_type=self.device_type, mesh_shape=(self.world_size,)

        )

        comm_mode = CommDebugMode()



                    

        X = torch.randn(8, 8, device=self.device_type, requires_grad=False)

        Y = torch.randn(8, 8, device=self.device_type, requires_grad=False)

        X_dt = distribute_tensor(X, device_mesh, row_wise)

        Y_dt = distribute_tensor(Y, device_mesh, row_wise)

        local_equal_allgather_forward = local_map(

            equal_allgather_forward,

            out_placements=None,

        )

        with comm_mode:

            equal_dt = local_equal_allgather_forward(device_mesh, X_dt, Y_dt)          



        self.assertEqual(comm_mode.get_total_counts(), 1)

        self.assertTrue(not equal_dt)

        self.assertTrue(not (X.equal(Y)))



                                                               

                       

        X = torch.randn(

            4 // self.world_size, 4, device=self.device_type, requires_grad=False

        )

        W = torch.randn(4, 4, device=self.device_type, requires_grad=False)

        local_mm_all_gather_forward = local_map(

            mm_all_gather_forward,

            out_placements=row_wise,

            in_placements=(None, row_wise, replicate),

        )

        with comm_mode:

            Y = local_mm_all_gather_forward(device_mesh, X, W)



        self.assertEqual(comm_mode.get_total_counts(), 1)

        self.assertEqual(

            comm_mode.get_comm_counts()[funcol_py.all_gather_into_tensor], 1

        )

        X_replicate = funcol.all_gather_tensor(X, 0, device_mesh).wait()

        Y_replicate = torch.mm(X_replicate, W)

        self.assertEqual(Y, Y_replicate)                       



                                        

    @with_comms

    def test_local_map_in_placements(self):

        device_mesh = init_device_mesh(

            device_type=self.device_type, mesh_shape=(self.world_size,)

        )

        comm_mode = CommDebugMode()



                   

        X = torch.randn(16, 8, device=self.device_type, requires_grad=False)

        W = torch.randn(8, 12, device=self.device_type, requires_grad=False)

        Y = torch.mm(X, W)



        X_dt = distribute_tensor(

            X, device_mesh, row_wise

        )                               

        W_dt = distribute_tensor(W, device_mesh, replicate)                      



                                                 

        local_mm_forward = local_map(

            mm_forward,

            out_placements=row_wise,

            in_placements=(row_wise, replicate),

            device_mesh=device_mesh,

        )

        with comm_mode:

            Y_dt = local_mm_forward(X_dt, W_dt)



                                                    

        self.assertEqual(comm_mode.get_total_counts(), 0)

        for placement in Y_dt.placements:

            self.assertTrue(placement.is_shard(dim=0))

        self.assertEqual(Y_dt.full_tensor(), Y)



                                      

        local_mm_forward = local_map(

            mm_forward,

            out_placements=row_wise,

            device_mesh=device_mesh,

        )

        with comm_mode:

            Y_dt = local_mm_forward(X_dt, W_dt)



        self.assertEqual(comm_mode.get_total_counts(), 0)

        for placement in Y_dt.placements:

            self.assertTrue(placement.is_shard(dim=0))

        self.assertEqual(Y_dt.full_tensor(), Y)



                                                                 

                     

        local_mul_forward = local_map(

            mul_forward,

            in_placements=(row_wise, None),

            out_placements=row_wise,

            device_mesh=device_mesh,

        )

        Y = torch.mul(X, 2.0)

        with comm_mode:

            Y_dt = local_mul_forward(X_dt, 2.0)



        self.assertEqual(comm_mode.get_total_counts(), 0)

        for placement in Y_dt.placements:

            self.assertTrue(placement.is_shard(dim=0))

        self.assertEqual(Y_dt.full_tensor(), Y)



                                                             

        local_mm_forward = local_map(

            mm_forward,

            out_placements=None,

            in_placements=(None, None),

            device_mesh=device_mesh,

        )

        with comm_mode:

            Y_dt_local = local_mm_forward(X_dt.to_local(), W_dt.to_local())



        self.assertEqual(comm_mode.get_total_counts(), 0)

        self.assertEqual(

            DTensor.from_local(Y_dt_local, device_mesh, row_wise).full_tensor(),

            torch.mm(X, W),

        )



                                                           

        local_mm_forward = local_map(

            mm_forward,

            out_placements=None,

            in_placements=(replicate, row_wise),

            device_mesh=device_mesh,

        )

        with comm_mode:

            Y_dt_local = local_mm_forward(X_dt.to_local(), W_dt.to_local())



        self.assertEqual(comm_mode.get_total_counts(), 0)

        self.assertEqual(

            DTensor.from_local(Y_dt_local, device_mesh, row_wise).full_tensor(),

            torch.mm(X, W),

        )



                                                                             

        local_mm_forward = local_map(

            mm_forward,

            out_placements=row_wise,

            in_placements=(row_wise, None),

            device_mesh=device_mesh,

        )

        with self.assertRaisesRegex(AssertionError, "expects placements"):

            Y_dt = local_mm_forward(X_dt, W_dt)



                                              

    @with_comms

    def test_local_map_redistribute(self):

        device_mesh = init_device_mesh(

            device_type=self.device_type, mesh_shape=(self.world_size,)

        )

        comm_mode = CommDebugMode()



                   

        X = torch.randn(16, 8, device=self.device_type, requires_grad=False)

        W = torch.randn(8, 12, device=self.device_type, requires_grad=False)

        Y = torch.mm(X, W)



        X_dt = distribute_tensor(

            X, device_mesh, row_wise

        )                                                           

        W_dt = distribute_tensor(

            W, device_mesh, col_wise

        )                                                           



                                            

        local_mm_allreduce_forward = local_map(

            mm_allreduce_forward,

            out_placements=replicate,

            in_placements=(None, col_wise, row_wise),

            device_mesh=device_mesh,

            redistribute_inputs=True,

        )

        with comm_mode:

            Y_dt = local_mm_allreduce_forward(device_mesh, X_dt, W_dt)



                                                     

        self.assertEqual(comm_mode.get_total_counts(), 3)

        for placement in Y_dt.placements:

            self.assertTrue(placement.is_replicate())

        self.assertEqual(Y_dt.to_local(), Y)



                                                    

        local_mm_allreduce_forward = local_map(

            mm_allreduce_forward,

            out_placements=replicate,

            in_placements=(None, col_wise, row_wise),

            device_mesh=device_mesh,

            redistribute_inputs=False,

        )

        with self.assertRaisesRegex(ValueError, "set redistribute_inputs=True"):

            Y_dt = local_mm_allreduce_forward(device_mesh, X_dt, W_dt)



                                             

    @with_comms()

    def test_local_map_with_grad_placement(self):

        

        device_mesh = init_device_mesh(

            device_type=self.device_type, mesh_shape=(self.world_size,)

        )

        torch.manual_seed(12)



                                                                   

        X = torch.randn(4, 2, device=self.device_type, requires_grad=True)

        X1, X2 = torch.chunk(X, 2, dim=0)

        X1 = X1.detach().requires_grad_()

        X2 = X2.detach().requires_grad_()

        W = torch.randn(2, 4, device=self.device_type, requires_grad=True)

        Y1 = torch.mm(X1, W)

        Y2 = torch.mm(X2, W)

        loss = Y1.sum() + Y2.sum()

        loss.backward()



        in_placement_mismatch_choice = (False, True)

        for is_in_placement_mismatch in in_placement_mismatch_choice:

            if is_in_placement_mismatch:

                                                                

                X_dt = distribute_tensor(X, device_mesh, replicate)

            else:

                                                                    

                X_dt = distribute_tensor(X, device_mesh, row_wise)

            W_dt = distribute_tensor(W, device_mesh, replicate)

            in_grad_placements = ([Shard(0)], [Partial()])



            local_mm_forward = local_map(

                mm_forward,

                out_placements=[Shard(0)],

                in_placements=(row_wise, replicate),

                in_grad_placements=in_grad_placements,

                device_mesh=device_mesh,

                redistribute_inputs=True,

            )

            Y_dt = local_mm_forward(X_dt, W_dt)

            self.assertEqual(Y_dt.full_tensor(), torch.cat([Y1, Y2], dim=0))



                                                                             

                                                                                

                     

            loss = Y_dt.to_local().sum()

            loss.backward()



            if not is_in_placement_mismatch:

                self.assertEqual(X_dt.grad.placements, in_grad_placements[0])

                self.assertEqual(W_dt.grad.placements, in_grad_placements[1])

                                                                               

                   

            self.assertEqual(

                X_dt.grad.full_tensor(), torch.cat([X1.grad, X2.grad], dim=0)

            )

            self.assertEqual(W_dt.grad.full_tensor(), W.grad)



    @skip_if_lt_x_gpu(4)

    @with_comms

    def test_multi_mesh_inputs(self):

        

        mesh_full = init_device_mesh(

            device_type=self.device_type, mesh_shape=(self.world_size,)

        )

        mesh_2d = init_device_mesh(

            device_type=self.device_type, mesh_shape=(self.world_size // 2, 2)

        )

        comm_mode = CommDebugMode()



        X = torch.randn(8, 32, device=self.device_type, requires_grad=False)

        x_placements = [Shard(1)]

        W = torch.randn(16, 8, device=self.device_type, requires_grad=False)

        w_placements = [Shard(0), Shard(1)]



        X_dt = distribute_tensor(X, mesh_full, x_placements)

        W_dt = distribute_tensor(W, mesh_2d, w_placements)



                                             

        output_placements = [Replicate(), Shard(1)]



        local_mm_forward = local_map(

            mm_forward,

            out_placements=output_placements,

            in_placements=(x_placements, w_placements),

            device_mesh=mesh_2d,

        )



        with comm_mode:

            Y_dt = local_mm_forward(X_dt, W_dt)



        self.assertEqual(comm_mode.get_total_counts(), 0)

                                             

        self.assertEqual(Y_dt.to_local().shape, (8, 4))

                                 

        self.assertEqual(Y_dt.device_mesh, mesh_2d)





if __name__ == "__main__":

    run_tests()

