                                   



         

                                         





import torch

import torch.distributed as dist

import torch.distributed._symmetric_memory as symm_mem

from torch.testing._internal.common_distributed import MultiProcContinuousTest

from torch.testing._internal.common_utils import (

    instantiate_parametrized_tests,

    parametrize,

    requires_cuda_p2p_access,

    run_tests,

    skip_but_pass_in_sandcastle_if,

    skipIfRocm,

)





           

def requires_nvshmem():

    return skip_but_pass_in_sandcastle_if(

        not symm_mem.is_nvshmem_available(),

        "test_nvshmem requires NVSHMEM, skipping tests",

    )





                                                  

device_type = "cuda"

device_module = torch.get_device_module(device_type)





@requires_nvshmem()

@requires_cuda_p2p_access()

class NVSHMEMSymmetricMemoryTest(MultiProcContinuousTest):

    def _init_device(self) -> None:

                                                       

        device_module.set_device(self.device)

                                               

        torch.empty(1, device=self.device)

                                        

        symm_mem.set_backend("NVSHMEM")



    @property

    def device(self) -> torch.device:

        return torch.device(device_type, self.rank)



    @skipIfRocm

    def test_alloc(self) -> None:

        self._init_device()



        group_name = dist.group.WORLD.group_name

        symm_mem.enable_symm_mem_for_group(group_name)



        dtype = torch.float

        numel = 1024



        def foo():

            inp = symm_mem.empty(numel, dtype=dtype, device=self.device)

            symm_mem.rendezvous(inp, group=group_name)



        foo()



        out = symm_mem.empty(numel, dtype=dtype, device=self.device)

        symm_mem.rendezvous(out, group=group_name)



    @skipIfRocm

    def test_mempool_tensor_factory(self) -> None:

        

        self._init_device()

        group_name = dist.group.WORLD.group_name

        symm_mem.enable_symm_mem_for_group(group_name)



        dtype = torch.float

        numel = 1024

        src_rank = 0



        allocator = symm_mem.get_mempool_allocator(self.device)

        mempool = torch.cuda.MemPool(allocator)



        with torch.cuda.use_mem_pool(mempool):

            if self.rank == src_rank:

                tensor = torch.arange(numel, dtype=dtype, device=self.device)

            else:

                tensor = torch.zeros(numel, dtype=dtype, device=self.device)



        symm_mem.rendezvous(tensor, group=group_name)

        torch.ops.symm_mem.nvshmem_broadcast(tensor, group_name)

        self.assertEqual(tensor, torch.arange(numel, dtype=dtype, device=self.device))



    @skipIfRocm

    def test_mempool_compute_ops(self) -> None:

        

        self._init_device()

        group_name = dist.group.WORLD.group_name

        symm_mem.enable_symm_mem_for_group(group_name)



        dtype = torch.float

        dim = 1024

        w = torch.ones(dim, dim, dtype=dtype, device=self.device)

        x0 = torch.ones(1, dim, dtype=dtype, device=self.device)



        allocator = symm_mem.get_mempool_allocator(self.device)

        mempool = torch.cuda.MemPool(allocator)



        with torch.cuda.use_mem_pool(mempool):

            x = x0 + self.rank

            y = torch.mm(x, w)



                                   

        torch.ops.symm_mem.nvshmem_broadcast(y, group_name)

        expected = torch.mm(x0, w)

        self.assertEqual(y, expected)



    @skipIfRocm

    def test_handle_offset(self) -> None:

        

        self._init_device()

        group_name = dist.group.WORLD.group_name

        symm_mem.enable_symm_mem_for_group(group_name)



        dtype = torch.float

        numel = 1024

        allocator = symm_mem.get_mempool_allocator(self.device)

        mempool = torch.cuda.MemPool(allocator)



        with torch.cuda.use_mem_pool(mempool):

            x0 = torch.empty(numel, dtype=dtype, device=self.device)

            x1 = torch.empty_like(x0)



        hdl0 = symm_mem.rendezvous(x0, group=group_name)

        hdl1 = symm_mem.rendezvous(x1, group=group_name)

        self.assertEqual(hdl0.offset, 0)

        self.assertEqual(hdl1.offset, x0.untyped_storage().nbytes())



    def test_get_remote_tensor(self) -> None:

        

        self._init_device()

        group_name = dist.group.WORLD.group_name

        symm_mem.enable_symm_mem_for_group(group_name)



        dtype = torch.float

        numel = 1024

        allocator = symm_mem.get_mempool_allocator(self.device)

        mempool = torch.cuda.MemPool(allocator)



        with torch.cuda.use_mem_pool(mempool):

                                     

            x = torch.empty(numel, dtype=dtype, device=self.device).fill_(self.rank)

            y = torch.empty_like(x)



        hdl_y = symm_mem.rendezvous(y, group=group_name)

        peer = (self.rank + 1) % self.world_size                    

        y_remote = hdl_y.get_remote_tensor(peer, y.size(), y.dtype)

        y_remote.copy_(x)

        dist.barrier()

                                     

        expected = torch.empty(numel, dtype=dtype, device=self.device).fill_(

            (self.rank - 1) % self.world_size

        )

        self.assertEqual(y, expected)



    @skipIfRocm

    def test_nvshmem_put(self) -> None:

        self._init_device()

        group_name = dist.group.WORLD.group_name

        symm_mem.enable_symm_mem_for_group(group_name)



        dtype = torch.float

        numel = 1024

        tensor = symm_mem.empty(numel, dtype=dtype, device=self.device).fill_(self.rank)

        symm_mem.rendezvous(tensor, group=group_name)



        if self.rank == 0:

            torch.ops.symm_mem.nvshmem_put(tensor, 1)

                                                    

            dist.barrier()

        elif self.rank == 1:

                                            

                                                    

            dist.barrier()

            torch.testing.assert_close(

                tensor, torch.zeros(numel, dtype=dtype, device=self.device)

            )

        else:

            dist.barrier()



    @skipIfRocm

    def test_nvshmem_get(self) -> None:

        self._init_device()

        group_name = dist.group.WORLD.group_name

        symm_mem.enable_symm_mem_for_group(group_name)



        dtype = torch.float

        numel = 1024

        tensor = symm_mem.empty(numel, dtype=dtype, device=self.device).fill_(self.rank)

        symm_mem.rendezvous(tensor, group=group_name)



        if self.rank == 0:

            torch.ops.symm_mem.nvshmem_get(tensor, 1)

                                                    

            dist.barrier()

            torch.testing.assert_close(

                tensor, torch.ones(numel, dtype=dtype, device=self.device)

            )

        else:

                                            

                                                    

            dist.barrier()





@instantiate_parametrized_tests

@requires_nvshmem()

@requires_cuda_p2p_access()

class NVSHMEMAll2AllTest(MultiProcContinuousTest):

    def _init_device(self) -> None:

                                                       

        device_module.set_device(self.device)

                                               

        torch.empty(1, device=self.device)

                                        

        symm_mem.set_backend("NVSHMEM")



    @property

    def device(self) -> torch.device:

        return torch.device(device_type, self.rank)



    @skipIfRocm

    def test_nvshmem_all_to_all(self) -> None:

        self._init_device()



        group_name = dist.group.WORLD.group_name

        symm_mem.enable_symm_mem_for_group(group_name)



        dtype = torch.float

        numel_per_peer = 10

        numel = self.world_size * numel_per_peer

        inp = symm_mem.empty(numel, dtype=dtype, device=self.device).fill_(self.rank)

        out = symm_mem.empty(numel, dtype=dtype, device=self.device).fill_(-1)



        symm_mem.rendezvous(inp, group=group_name)

        symm_mem.rendezvous(out, group=group_name)

        torch.ops.symm_mem.nvshmem_all_to_all(inp, out, group_name)



        expected = torch.cat(

            [

                torch.empty(numel_per_peer, dtype=dtype, device=self.device).fill_(i)

                for i in range(self.world_size)

            ]

        )

        torch.testing.assert_close(out, expected)



    @skipIfRocm

    def test_all_to_all_vdev(self) -> None:

        self._init_device()



        group_name = dist.group.WORLD.group_name

        symm_mem.enable_symm_mem_for_group(group_name)



        dtype = torch.float

                                                                

        k = 10

        inp_splits = torch.randint(k, (self.world_size,), device=self.device)

        inp_numel = inp_splits.sum().item()

                                                    

        out_splits = torch.zeros_like(inp_splits)

        dist.all_to_all_single(out_splits, inp_splits)

        out_numel = out_splits.sum().item()



                                                                                                        

        max_inp_numel = k * self.world_size

                                                                                                         

        overflow_factor = self.world_size                                          

        max_out_numel = max_inp_numel * overflow_factor



        inp = symm_mem.empty(max_inp_numel, dtype=dtype, device=self.device).copy_(

            torch.randn(max_inp_numel, dtype=dtype, device=self.device)

        )

        out = symm_mem.empty(max_out_numel, dtype=dtype, device=self.device).fill_(-1)

        in_out_splits = symm_mem.empty(

            (3, self.world_size), dtype=torch.int64, device=self.device

        )

                               

        in_out_splits[0].copy_(inp_splits)



        torch.ops.symm_mem.all_to_all_vdev(inp, out, in_out_splits, group_name)



                                                         

        torch.testing.assert_close(in_out_splits[0], inp_splits)



                                     

        torch.testing.assert_close(in_out_splits[1], out_splits)



                                      

        out_offsets = torch.cumsum(out_splits, dim=0)                  

                                                                 

        self.assertEqual(in_out_splits[2][0], 0)

        torch.testing.assert_close(in_out_splits[2][1:], out_offsets[:-1])



                    

        expected = torch.empty(out_numel, dtype=dtype, device=self.device)

        dist.all_to_all_single(

            expected, inp[:inp_numel], out_splits.tolist(), inp_splits.tolist()

        )

        torch.testing.assert_close(out[:out_numel], expected)



    @skipIfRocm

    @parametrize("align", [1, 8, 16])                           

    def test_all_to_all_vdev_2d(self, align: int) -> None:

        torch.manual_seed(42 + self.rank)

        self._init_device()



        group_name = dist.group.WORLD.group_name

        symm_mem.enable_symm_mem_for_group(group_name)



        dtype = torch.float

                                    

        ne = 8

        nsplits = ne * self.world_size



                                                                   

        k = 10

        inp_splits = torch.randint(k, (nsplits,), dtype=torch.int64, device=self.device)



                                                    

        out_splits = torch.zeros_like(inp_splits)

        dist.all_to_all_single(out_splits, inp_splits)

                                                                                 

        out_splits_t = out_splits.reshape(self.world_size, ne).t()



                                         

        inp_numel = inp_splits.sum().item()

                                          

        out_numel = out_splits.sum().item()

                                                                                                        

        max_inp_numel = k * nsplits

                                                                                                         

        overflow_factor = self.world_size                                          

        max_out_numel = max_inp_numel * overflow_factor



        inp = symm_mem.empty(max_inp_numel, dtype=dtype, device=self.device).copy_(

            torch.randn(max_inp_numel, dtype=dtype, device=self.device)

        )

        out = symm_mem.empty(max_out_numel, dtype=dtype, device=self.device).fill_(-1)

        in_splits = symm_mem.empty(

            nsplits, dtype=torch.int64, device=self.device

        ).copy_(inp_splits)

                                               

                                                                     

        out_splits_offsets = symm_mem.empty(

            (2, nsplits), dtype=torch.int64, device=self.device

        ).fill_(-1)



        torch.ops.symm_mem.all_to_all_vdev_2d(

            inp, out, in_splits, out_splits_offsets, group_name, major_align=align

        )

        received_out_splits = out_splits_offsets[0]

        received_out_offsets = out_splits_offsets[1]



                                                         

        torch.testing.assert_close(in_splits, inp_splits)



                                     

        torch.testing.assert_close(received_out_splits, out_splits_t.reshape(-1))



                                      

        out_split_list = out_splits_t.tolist()

        for i in range(ne):

            expert_sum = 0

            for j in range(self.world_size):

                expert_sum += out_split_list[i][j]

                                 

            expert_sum_aligned = (expert_sum + align - 1) // align * align

                                                                                               

            expert_sum_aligned = max(expert_sum_aligned, align)

                                              

            out_split_list[i][-1] += expert_sum_aligned - expert_sum



        out_splits_padded = torch.tensor(out_split_list, device=self.device).reshape(-1)

        out_offsets = torch.cumsum(out_splits_padded, dim=0)                  

                                                                                 

        out_offsets = torch.cat(

            [torch.zeros(1, device=self.device), out_offsets[:-1]]

        ).to(torch.int64)

        torch.testing.assert_close(received_out_offsets, out_offsets)



                    

        expected = torch.empty(out_numel, dtype=dtype, device=self.device)

        inp_splits_rank = inp_splits.reshape(self.world_size, ne).sum(1)

        out_splits_rank = out_splits.reshape(self.world_size, ne).sum(1)

        dist.all_to_all_single(

            expected,

            inp[:inp_numel],

            out_splits_rank.tolist(),

            inp_splits_rank.tolist(),

        )

                                             

        out_offsets = torch.cumsum(out_splits, dim=0)                  

        result_list = []

        for j in range(ne):

            for i in range(self.world_size):

                chunk_id = i * ne + j

                offset = out_offsets[chunk_id]

                chunk = expected[offset - out_splits[chunk_id] : offset]

                result_list.append(chunk)



                                    

        for c, chunk in enumerate(result_list):

            start = received_out_offsets[c].item()

            split = received_out_splits[c].item()

            received_chunk = out[start : start + split]

            torch.testing.assert_close(received_chunk, chunk)



    @skipIfRocm

    def test_all_to_all_vdev_2d_offset(self) -> None:

        torch.manual_seed(42 + self.rank)

        self._init_device()



        group_name = dist.group.WORLD.group_name

        symm_mem.enable_symm_mem_for_group(group_name)



        dtype = torch.float

                                    

        ne = 8

        nsplits = ne * self.world_size



                                                                   

        k = 10

        inp_splits = torch.randint(k, (nsplits,), dtype=torch.int64, device=self.device)

                                                                           

        inp_offsets = torch.arange(

            0, k * nsplits, k, dtype=torch.int64, device=self.device

        )



                                                    

        out_splits = torch.zeros_like(inp_splits)

                                                  

        inp_splits_t = inp_splits.reshape(ne, self.world_size).t().contiguous()

        dist.all_to_all_single(out_splits, inp_splits_t)



                                          

        out_numel = out_splits.sum().item()

                                                                                                        

                                                          

        max_inp_numel = k * nsplits

                                                                                                         

        overflow_factor = self.world_size                                          

        max_out_numel = max_inp_numel * overflow_factor



        inp = symm_mem.empty(max_inp_numel, dtype=dtype, device=self.device).copy_(

            torch.randn(max_inp_numel, dtype=dtype, device=self.device)

        )

        out = symm_mem.empty(max_out_numel, dtype=dtype, device=self.device).fill_(-1)

                                             

        in_splits_offsets = symm_mem.empty(

            (2, nsplits), dtype=torch.int64, device=self.device

        )

                                               

                                                                     

        out_splits_offsets = symm_mem.empty(

            (2, nsplits), dtype=torch.int64, device=self.device

        ).fill_(-1)



                               

        in_splits_offsets[0].copy_(inp_splits)

                                

        in_splits_offsets[1].copy_(inp_offsets)



        torch.ops.symm_mem.all_to_all_vdev_2d_offset(

            inp, out, in_splits_offsets, out_splits_offsets, group_name

        )

        received_out_splits = out_splits_offsets[0]

        received_out_offsets = out_splits_offsets[1]



                                                             

        torch.testing.assert_close(in_splits_offsets[0], inp_splits)

        torch.testing.assert_close(in_splits_offsets[1], inp_offsets)



                                     

        torch.testing.assert_close(received_out_splits, out_splits)



                                      

        out_offsets = torch.cumsum(out_splits, dim=0)                  

                                                                           

        self.assertEqual(received_out_offsets[0], 0)

        torch.testing.assert_close(received_out_offsets[1:], out_offsets[:-1])



                    

                                                                 

        inp_chunks = []                

        for i in range(ne):

            inp_chunks_e = []             

            for j in range(self.world_size):

                chunk_id = i * self.world_size + j

                offset = in_splits_offsets[1][chunk_id]

                chunk = inp[offset : offset + inp_splits[chunk_id]]

                inp_chunks_e.append(chunk)

            inp_chunks.append(inp_chunks_e)



                                       

        inp_chunks_t = list(zip(*inp_chunks))

                                                     

        inp_chunks_t = [torch.cat(row) for row in inp_chunks_t]



                                                                                       

        out_splits = out_splits.reshape(self.world_size, ne)

                                                      

        receive_size_per_peer = out_splits.sum(1)

        out_chunks = []             

        for i in range(self.world_size):

            out_chunks.append(

                torch.empty(

                    receive_size_per_peer[i].item(), dtype=dtype, device=self.device

                )

            )



                    

        dist.all_to_all(out_chunks, inp_chunks_t)



                                                               

        out_expected = torch.cat(out_chunks)

        self.assertEqual(out_expected.shape[0], out_numel)



                    

        torch.testing.assert_close(out_expected, out[:out_numel])



    @skipIfRocm

    @parametrize("align", [1, 8, 16])                           

    def test_shuffle_combine(self, align: int) -> None:

        

        torch.manual_seed(42 + self.rank)

        self._init_device()



        group_name = dist.group.WORLD.group_name

        symm_mem.enable_symm_mem_for_group(group_name)



        dtype = torch.float

                                    

        ne = 8

        nsplits = ne * self.world_size



                                                                   

        k = 10

        inp_splits = torch.randint(k, (nsplits,), dtype=torch.int64, device=self.device)



                                                    

        out_splits = torch.zeros_like(inp_splits)

        dist.all_to_all_single(out_splits, inp_splits)



                                         

        inp_numel = inp_splits.sum().item()

                                                                                                        

        max_inp_numel = k * nsplits

                                                                                                         

        overflow_factor = self.world_size                                          

        max_out_numel = max_inp_numel * overflow_factor



                             

        inp = symm_mem.empty(max_inp_numel, dtype=dtype, device=self.device).fill_(

            self.rank

        )

        out = symm_mem.empty(max_out_numel, dtype=dtype, device=self.device).fill_(-1)

        in_splits = symm_mem.empty(

            nsplits, dtype=torch.int64, device=self.device

        ).copy_(inp_splits)

                                               

                                                                     

        out_splits_offsets = symm_mem.empty(

            (2, nsplits), dtype=torch.int64, device=self.device

        ).fill_(-1)



                            

        torch.ops.symm_mem.all_to_all_vdev_2d(

            inp, out, in_splits, out_splits_offsets, group_name, major_align=align

        )



                             

        combine_out = symm_mem.empty(

            max_out_numel, dtype=dtype, device=self.device

        ).fill_(-1)

                                               

                                                                     

        combine_out_splits_offsets = symm_mem.empty(

            (2, nsplits), dtype=torch.int64, device=self.device

        ).fill_(-1)



                            

                                                                                             

                                                                         

        torch.ops.symm_mem.all_to_all_vdev_2d_offset(

            out, combine_out, out_splits_offsets, combine_out_splits_offsets, group_name

        )



                                                                                 

        torch.testing.assert_close(combine_out[:inp_numel], inp[:inp_numel])



                                                                                          

        torch.testing.assert_close(combine_out_splits_offsets[0], inp_splits)



                                                                                            

        inp_offsets = torch.cumsum(inp_splits, dim=0)                  

                                                                                        

        inp_offsets = torch.cat(

            [torch.zeros(1, device=self.device), inp_offsets[:-1]]

        ).to(torch.int64)

        torch.testing.assert_close(combine_out_splits_offsets[1], inp_offsets)





if __name__ == "__main__":

    run_tests()

