                                   

         

                                                



import triton.language as tl



import torch

import torch.distributed as dist

import torch.distributed._symmetric_memory as symm_mem

import torch.distributed._symmetric_memory._nvshmem_triton as nvshmem

from torch._inductor.runtime.triton_compat import triton

from torch.testing._internal.common_distributed import MultiProcContinuousTest

from torch.testing._internal.common_utils import (

    instantiate_parametrized_tests,

    parametrize,

    run_tests,

    skip_but_pass_in_sandcastle_if,

    skipIfRocm,

)

from torch.testing._internal.inductor_utils import IS_H100, requires_triton





            

def requires_nvshmem():

    return skip_but_pass_in_sandcastle_if(

        not symm_mem.is_nvshmem_available(),

        "test_nvshmem requires NVSHMEM, skipping tests",

    )





def requires_h100():

    return skip_but_pass_in_sandcastle_if(

        not IS_H100,

        "NVSHMEM requires H100. Skipping test on non-H100 GPU.",

    )





                                                  

device_type = "cuda"

device_module = torch.get_device_module(device_type)





                           

@triton.jit

def nvshmem_put_kernel(

    dest,

    src,

    nelems,

    pe,

):

    nvshmem.put(dest, src, nelems, pe)





@triton.jit

def nvshmem_get_kernel(

    dest,

    src,

    nelems,

    pe,

):

    nvshmem.get(dest, src, nelems, pe)





@triton.jit

def nvshmem_putmem_signal_block_kernel(

    dst_ptr,

    src_ptr,

    size_bytes,

    sig_ptr,

    signal_val,

    sig_op,

    peer,

):

    nvshmem.putmem_signal_block(

        dst_ptr, src_ptr, size_bytes, sig_ptr, signal_val, sig_op, peer

    )





@triton.jit

def nvshmem_signal_wait_until_kernel(sig_ptr, cmp_op, cmp_val):

    nvshmem.signal_wait_until(sig_ptr, cmp_op, cmp_val)





@triton.jit

def nvshmem_signal_op_kernel(

    sig_addr,

    signal,

    sig_op,

    peer,

):

    nvshmem.signal_op(sig_addr, signal, sig_op, peer)





@triton.jit

def nvshmem_wait_until_kernel(

    ivar,

    cmp_op,

    cmp_val,

):

    nvshmem.wait_until(ivar, cmp_op, cmp_val)





@triton.jit

def nvshmem_fence_kernel():

    nvshmem.fence()





@triton.jit

def nvshmem_put_with_fence_kernel(

    dst1,

    src1,

    dst2,

    src2,

    flag_dst,

    flag_src,

    nelems,

    peer,

):

               

    nvshmem.put(dst1, src1, nelems, peer)

                                                      

    nvshmem.fence()

                

    nvshmem.put(dst2, src2, nelems, peer)

                                              

    nvshmem.fence()

                                                         

    nvshmem.put(flag_dst, flag_src, 1, peer)





@triton.jit

def nvshmem_put_with_quiet_kernel(

    dst,

    src,

    flag_dst,

    flag_src,

    nelems,

    peer,

):

              

    nvshmem.put(dst, src, nelems, peer)

                                          

    nvshmem.quiet()

                                               

                                                              

    nvshmem.put(flag_dst, flag_src, 1, peer)





@triton.jit

def nvshmem_barrier_test_kernel(

    dst,

    src,

    nelems,

):

                                                                             

                                                                            

                                                                            

                                          

    my_pe = nvshmem.my_pe()

    n_pes = nvshmem.n_pes()



                                                    

    if my_pe == 0:

                             

        p_src = src.to(tl.pointer_type(tl.int32))

        tl.store(p_src, 42)

                                

        i = 1

        while i < n_pes:

            nvshmem.put(dst, src, nelems, i)

            i += 1



                         

    nvshmem.barrier_all()



                                                 

    if my_pe != 0:

        p_dst = dst.to(tl.pointer_type(tl.int32))

        received = tl.load(p_dst)

        tl.store(p_dst, received + 1)





@triton.jit

def nvshmem_barrier_all_kernel():

    nvshmem.barrier_all()





@triton.jit

def nvshmem_sync_test_kernel(

    local_data,

    remote_data,

    nelems,

):

    my_pe = nvshmem.my_pe()

    n_pes = nvshmem.n_pes()



                                                       

    p_local = local_data.to(tl.pointer_type(tl.int32))

    unique_value = my_pe + 100                                          

    tl.store(p_local, unique_value)



                                                              

                                                               

    nvshmem.sync_all()



                                                                      

                                                                             

    next_pe = (my_pe + 1) % n_pes

    nvshmem.get(remote_data, local_data, nelems, next_pe)



                                                                     

                                                        





@triton.jit

def nvshmem_alltoall_kernel(

    team_handle,

    dst,

    src,

    nelems_per_pe,

):

    nvshmem.alltoall(team_handle, dst, src, nelems_per_pe)





@triton.jit

def nvshmem_broadcast_kernel(

    team_handle,

    dst,

    src,

    nelems,

    pe_root,

):

    nvshmem.broadcast(team_handle, dst, src, nelems, pe_root)





@triton.jit

def nvshmem_reduce_kernel(

    team_handle,

    dest_tensor,

    source_tensor,

    nreduce,

    operation: tl.constexpr,

):

    nvshmem.reduce(team_handle, dest_tensor, source_tensor, nreduce, operation)





@instantiate_parametrized_tests

@requires_nvshmem()

class NVSHMEMTritonTest(MultiProcContinuousTest):

    def _init_device(self) -> None:

                                                       

        device_module.set_device(self.device)

                                               

        torch.empty(1, device=self.device)

                                        

        symm_mem.set_backend("NVSHMEM")



    @property

    def device(self) -> torch.device:

        return torch.device(device_type, self.rank)



    @skipIfRocm

    @requires_triton()

    @requires_h100()

    def test_triton_put(self) -> None:

        torch.manual_seed(42 + self.rank)

        self._init_device()



                                   

        nvshmem_lib = nvshmem.enable_triton()



        group_name = dist.distributed_c10d._get_default_group().group_name

        symm_mem.enable_symm_mem_for_group(group_name)

        rank = self.rank



                       

        nelems = 5                                  

        dtype = torch.int64

        val = 42 + rank                                



                                  

        src = symm_mem.empty(nelems, dtype=dtype, device=self.device)

        dst = symm_mem.empty(nelems, dtype=dtype, device=self.device).fill_(-999)



                                                       

        for i in range(nelems):

            src[i] = (

                val * 10 + i

            )                                                              



                    

        symm_mem.rendezvous(src, group=group_name)

        symm_mem.rendezvous(dst, group=group_name)



                                      

        dist.barrier()



        peer = 1 - rank

        if rank == 0:

                                            

            nvshmem_put_kernel[(1,)](

                dst,

                src,

                nelems,

                peer,

                extern_libs=nvshmem_lib,

            )



                                     

        dist.barrier()



        if rank == 1:

                                                       

            expected = [420 + i for i in range(nelems)]

            torch.testing.assert_close(

                dst, torch.tensor(expected, device=self.device, dtype=dtype)

            )



    @skipIfRocm

    @requires_triton()

    @requires_h100()

    def test_triton_get(self) -> None:

        torch.manual_seed(42 + self.rank)

        self._init_device()



        nvshmem_lib = nvshmem.enable_triton()

        group_name = dist.distributed_c10d._get_default_group().group_name

        symm_mem.enable_symm_mem_for_group(group_name)

        rank = self.rank



                       

        numel = 8

        dtype = torch.int8

        val = 7



                                  

        inp = symm_mem.empty(numel, dtype=dtype, device=self.device).fill_(

            val if rank == 0 else -1

        )

        out = symm_mem.empty(numel, dtype=dtype, device=self.device).fill_(-1)

        symm_mem.rendezvous(inp, group=group_name)

        symm_mem.rendezvous(out, group=group_name)



        dist.barrier()

        peer = 1 - rank

        if rank == 1:

                                                                 

            nvshmem_get_kernel[(1,)](

                out,

                inp,

                numel,

                peer,

                extern_libs=nvshmem_lib,

            )

        if rank == 1:

            torch.testing.assert_close(

                out, val * torch.ones(numel, dtype=dtype, device=self.device)

            )



    @skipIfRocm

    @requires_triton()

    @requires_h100()

    def test_triton_get_ring(self) -> None:

        torch.manual_seed(42 + self.rank)

        self._init_device()



        nvshmem_lib = nvshmem.enable_triton()

        group_name = dist.distributed_c10d._get_default_group().group_name

        symm_mem.enable_symm_mem_for_group(group_name)

        rank = self.rank

        world_size = dist.get_world_size()



                       

        numel = 8

        dtype = torch.int8



                                                                  

        inp = symm_mem.empty(numel, dtype=dtype, device=self.device).fill_(rank)

        out = symm_mem.empty(numel, dtype=dtype, device=self.device).fill_(-1)

        symm_mem.rendezvous(inp, group=group_name)

        symm_mem.rendezvous(out, group=group_name)



        dist.barrier()



                                                                      

                                                                             

        peer = (rank - 1) % world_size



                                                                    

        nvshmem_get_kernel[(1,)](

            out,

            inp,

            numel,

            peer,

            extern_libs=nvshmem_lib,

        )



        expected_value = peer

        torch.testing.assert_close(

            out, expected_value * torch.ones(numel, dtype=dtype, device=self.device)

        )



    @skipIfRocm

    @requires_triton()

    @requires_h100()

    def test_triton_put_signal_set(self) -> None:

        torch.manual_seed(42 + self.rank)

        self._init_device()



        nvshmem_lib = nvshmem.enable_triton()



        group_name = dist.distributed_c10d._get_default_group().group_name

        symm_mem.enable_symm_mem_for_group(group_name)

        rank = self.rank



        msg_size_bytes = 8

        dtype = torch.int8

        numel = msg_size_bytes // dtype.itemsize



                      

        val = 11

        inp = symm_mem.empty(numel, dtype=dtype, device=self.device).fill_(val)

        out = symm_mem.empty(numel, dtype=dtype, device=self.device).fill_(-1)

        inp_hdl = symm_mem.rendezvous(inp, group=group_name)

        out_hdl = symm_mem.rendezvous(out, group=group_name)



                                                                           

                                                      

        flag = out_hdl.get_signal_pad(rank, (1,), dtype=torch.int64).fill_(0)



        peer = 1 - rank

        NVSHMEM_SIGNAL_SET = 0                                           

        SIGNAL_VAL = 1                           

        NVSHMEM_CMP_EQ = 0                                       



        if rank == 0:

                                     

            dst_ptr = out_hdl.buffer_ptrs[peer]

            src_ptr = inp_hdl.buffer_ptrs[rank]

            sig_ptr = out_hdl.signal_pad_ptrs[peer]

            nvshmem_putmem_signal_block_kernel[(1, 1, 1)](

                dst_ptr,

                src_ptr,

                size_bytes=msg_size_bytes,

                sig_ptr=sig_ptr,

                signal_val=SIGNAL_VAL,

                sig_op=NVSHMEM_SIGNAL_SET,

                peer=peer,

                extern_libs=nvshmem_lib,

            )



        if rank == 1:

                                                     

            sig_ptr_local = out_hdl.signal_pad_ptrs[rank]

            nvshmem_signal_wait_until_kernel[(1,)](

                sig_ptr_local,

                cmp_op=NVSHMEM_CMP_EQ,

                cmp_val=SIGNAL_VAL,

                extern_libs=nvshmem_lib,

            )

                                                                 

            torch.testing.assert_close(

                out, val * torch.ones(numel, dtype=dtype, device=self.device)

            )

            torch.testing.assert_close(

                flag, torch.tensor([SIGNAL_VAL], dtype=torch.int64, device=self.device)

            )



    @skipIfRocm

    @requires_triton()

    @requires_h100()

    def test_triton_put_signal_add(self) -> None:

        torch.manual_seed(42 + self.rank)

        self._init_device()



        nvshmem_lib = nvshmem.enable_triton()



        group_name = dist.distributed_c10d._get_default_group().group_name

        symm_mem.enable_symm_mem_for_group(group_name)

        rank = self.rank



        msg_size_bytes = 8

        dtype = torch.int8

        numel = msg_size_bytes // dtype.itemsize



                      

        val = 11

        inp = symm_mem.empty(numel, dtype=dtype, device=self.device).fill_(val)

        out = symm_mem.empty(numel, dtype=dtype, device=self.device).fill_(-1)

        inp_hdl = symm_mem.rendezvous(inp, group=group_name)

        out_hdl = symm_mem.rendezvous(out, group=group_name)



                                                                           

                                                      

        flag = out_hdl.get_signal_pad(rank, (1,), dtype=torch.int64).fill_(0)



        peer = 1 - rank

        NVSHMEM_SIGNAL_ADD = 5                        

        SIGNAL_VAL = 16                            

        NVSHMEM_CMP_EQ = 0



        if rank == 0:

                                     

            dst_ptr = out_hdl.buffer_ptrs[peer]

            src_ptr = inp_hdl.buffer_ptrs[rank]

            sig_ptr = out_hdl.signal_pad_ptrs[peer]

            nvshmem_putmem_signal_block_kernel[(1, 1, 1)](

                dst_ptr,

                src_ptr,

                size_bytes=msg_size_bytes,

                sig_ptr=sig_ptr,

                signal_val=SIGNAL_VAL,

                sig_op=NVSHMEM_SIGNAL_ADD,

                peer=peer,

                extern_libs=nvshmem_lib,

            )



        if rank == 1:

            sig_ptr_local = out_hdl.signal_pad_ptrs[rank]

            nvshmem_signal_wait_until_kernel[(1, 1, 1)](

                sig_ptr_local,

                cmp_op=NVSHMEM_CMP_EQ,

                cmp_val=SIGNAL_VAL,

                extern_libs=nvshmem_lib,

            )

            torch.testing.assert_close(

                out, val * torch.ones(numel, dtype=dtype, device=self.device)

            )

            torch.testing.assert_close(

                flag, torch.tensor([SIGNAL_VAL], dtype=torch.int64, device=self.device)

            )



    @skipIfRocm

    @requires_triton()

    @requires_h100()

    def test_triton_wait_until(self) -> None:

        torch.manual_seed(42 + self.rank)

        self._init_device()



        nvshmem_lib = nvshmem.enable_triton()

        group_name = dist.distributed_c10d._get_default_group().group_name

        symm_mem.enable_symm_mem_for_group(group_name)



        rank = self.rank

        peer = 1 - rank

        NVSHMEM_CMP_EQ = 0                    

        FLAG_INITIAL_VALUE = 0

        FLAG_FINAL_VALUE = 42



                                                                          

        flag = symm_mem.empty(1, dtype=torch.int64, device=self.device).fill_(

            FLAG_INITIAL_VALUE

        )

        symm_mem.rendezvous(flag, group=group_name)



        nvshmem_barrier_all_kernel[(1,)](extern_libs=nvshmem_lib)



        if rank == 0:

                                 

            nvshmem_wait_until_kernel[(1,)](

                flag,

                cmp_op=NVSHMEM_CMP_EQ,

                cmp_val=FLAG_FINAL_VALUE,

                extern_libs=nvshmem_lib,

            )



                          

            torch.testing.assert_close(

                flag,

                torch.tensor([FLAG_FINAL_VALUE], dtype=torch.int64, device=self.device),

            )



        if rank == 1:

                                   

            val_to_put = torch.tensor(

                [FLAG_FINAL_VALUE], dtype=torch.int64, device=self.device

            )



                                                                       

            nvshmem_put_kernel[(1,)](

                flag,                                                 

                val_to_put,                              

                1,                      

                peer,                          

                extern_libs=nvshmem_lib,

            )



    @skipIfRocm

    @requires_triton()

    @requires_h100()

    def test_triton_signal_wait_until(self) -> None:

        self._init_device()

                                   

        nvshmem_lib = nvshmem.enable_triton()

        group_name = dist.distributed_c10d._get_default_group().group_name

        symm_mem.enable_symm_mem_for_group(group_name)

        rank = self.rank

        peer = 1 - rank



                                              

        NVSHMEM_CMP_EQ = 0                    

        NVSHMEM_SIGNAL_SET = 0                        



                               

        msg_size_bytes = 8

        dtype = torch.int8

        numel = msg_size_bytes // dtype.itemsize



        val_to_put = 123                        

        COMPLETION_FLAG_VAL = 1



                                                     

        inp = symm_mem.empty(numel, dtype=dtype, device=self.device).fill_(val_to_put)

        inp_hdl = symm_mem.rendezvous(inp, group=group_name)

                                                           

        out = symm_mem.empty(numel, dtype=dtype, device=self.device).fill_(-1)

        out_hdl = symm_mem.rendezvous(out, group=group_name)

                                                                      

        flag_dtype = torch.int64

        flag = out_hdl.get_signal_pad(rank, (1,), dtype=flag_dtype).fill_(0)



        if rank == 0:

                                                                                            

            dst_ptr = out_hdl.buffer_ptrs[peer]

            src_ptr = inp_hdl.buffer_ptrs[rank]

            sig_ptr = out_hdl.signal_pad_ptrs[peer]

            nvshmem_putmem_signal_block_kernel[(1, 1, 1)](

                dst_ptr,

                src_ptr,

                size_bytes=msg_size_bytes,

                sig_ptr=sig_ptr,

                signal_val=COMPLETION_FLAG_VAL,

                sig_op=NVSHMEM_SIGNAL_SET,

                peer=peer,

                extern_libs=nvshmem_lib,

            )

        elif rank == 1:

                                                                                        

            sig_ptr = out_hdl.signal_pad_ptrs[rank]

            nvshmem_signal_wait_until_kernel[(1, 1, 1)](

                sig_ptr,

                cmp_op=NVSHMEM_CMP_EQ,

                cmp_val=COMPLETION_FLAG_VAL,

                extern_libs=nvshmem_lib,

            )

                                                          

            torch.testing.assert_close(

                out, val_to_put * torch.ones(numel, dtype=dtype, device=self.device)

            )

            torch.testing.assert_close(

                flag,

                torch.tensor(

                    [COMPLETION_FLAG_VAL], dtype=flag_dtype, device=self.device

                ),

            )



    @skipIfRocm

    @requires_triton()

    @requires_h100()

    def test_triton_fence(self) -> None:

        

        torch.manual_seed(42 + self.rank)

        self._init_device()

        nvshmem_lib = nvshmem.enable_triton()

        group_name = dist.distributed_c10d._get_default_group().group_name

        symm_mem.enable_symm_mem_for_group(group_name)

        rank = self.rank

        peer = 1 - rank

                               

        dtype = torch.int8

        numel = 8



        val1 = 10

        val2 = 20

        flag_val = 1

                           

        inp1 = symm_mem.empty(numel, dtype=dtype, device=self.device).fill_(val1)

        inp2 = symm_mem.empty(numel, dtype=dtype, device=self.device).fill_(val2)

        out1 = symm_mem.empty(numel, dtype=dtype, device=self.device).fill_(-1)

        out2 = symm_mem.empty(numel, dtype=dtype, device=self.device).fill_(-1)

        symm_mem.rendezvous(inp1, group=group_name)

        symm_mem.rendezvous(inp2, group=group_name)

        symm_mem.rendezvous(out1, group=group_name)

        symm_mem.rendezvous(out2, group=group_name)



                                                      

        flag = symm_mem.empty(1, dtype=torch.int64, device=self.device).fill_(0)

        symm_mem.rendezvous(flag, group=group_name)

        flag_update_val = torch.tensor(

            [flag_val], dtype=torch.int64, device=self.device

        )

        NVSHMEM_CMP_EQ = 0                 



        if rank == 0:

            nvshmem_put_with_fence_kernel[(1,)](

                out1,

                inp1,

                out2,

                inp2,

                flag,

                flag_update_val,

                nelems=numel,

                peer=peer,

                extern_libs=nvshmem_lib,

            )

        elif rank == 1:

                                              

            nvshmem_wait_until_kernel[(1,)](

                flag,

                cmp_op=NVSHMEM_CMP_EQ,

                cmp_val=flag_val,

                extern_libs=nvshmem_lib,

            )



                                          

            torch.testing.assert_close(

                out1, val1 * torch.ones(numel, dtype=dtype, device=self.device)

            )

            torch.testing.assert_close(

                out2, val2 * torch.ones(numel, dtype=dtype, device=self.device)

            )

            torch.testing.assert_close(

                flag, torch.tensor([flag_val], dtype=torch.int64, device=self.device)

            )



    @skipIfRocm

    @requires_triton()

    @requires_h100()

    def test_triton_quiet(self) -> None:

        torch.manual_seed(42 + self.rank)

        self._init_device()

        nvshmem_lib = nvshmem.enable_triton()

        group_name = dist.distributed_c10d._get_default_group().group_name

        symm_mem.enable_symm_mem_for_group(group_name)

        rank = self.rank

        peer = 1 - rank



        dtype = torch.int8

        numel = 8

        val = 15

        flag_val = 42



        inp = symm_mem.empty(numel, dtype=dtype, device=self.device).fill_(val)

        out = symm_mem.empty(numel, dtype=dtype, device=self.device).fill_(-1)

        flag = symm_mem.empty(1, dtype=torch.int64, device=self.device).fill_(0)

        flag_update_val = torch.tensor(

            [flag_val], dtype=torch.int64, device=self.device

        )



        symm_mem.rendezvous(inp, group=group_name)

        symm_mem.rendezvous(out, group=group_name)

        symm_mem.rendezvous(flag, group=group_name)



        NVSHMEM_CMP_EQ = 0



        dist.barrier()

        if rank == 1:

            nvshmem_put_with_quiet_kernel[(1,)](

                out,

                inp,

                flag,

                flag_update_val,

                nelems=numel,

                peer=peer,

                extern_libs=nvshmem_lib,

            )

        elif rank == 0:

            nvshmem_wait_until_kernel[(1,)](

                flag,

                cmp_op=NVSHMEM_CMP_EQ,

                cmp_val=flag_val,

                extern_libs=nvshmem_lib,

            )

            torch.testing.assert_close(

                out, val * torch.ones(numel, dtype=dtype, device=self.device)

            )

        dist.barrier()



    @skipIfRocm

    @requires_triton()

    @requires_h100()

    def test_triton_barrier(self) -> None:

        torch.manual_seed(42 + self.rank)

        self._init_device()

        nvshmem_lib = nvshmem.enable_triton()

        group_name = dist.distributed_c10d._get_default_group().group_name

        symm_mem.enable_symm_mem_for_group(group_name)

        rank = self.rank

        numel = 1

        dtype = torch.int32



        src = symm_mem.empty(numel, dtype=dtype, device=self.device).fill_(0)

        dst = symm_mem.empty(numel, dtype=dtype, device=self.device).fill_(0)

        symm_mem.rendezvous(src, group=group_name)

        symm_mem.rendezvous(dst, group=group_name)



        nvshmem_barrier_test_kernel[(1,)](

            dst,

            src,

            nelems=numel,

            extern_libs=nvshmem_lib,

            launch_cooperative_grid=True,

            num_ctas=1,

        )

        dist.barrier()



        if rank == 0:

            torch.testing.assert_close(

                src, torch.tensor([42], device=self.device, dtype=dtype)

            )

        else:

            torch.testing.assert_close(

                dst, torch.tensor([43], device=self.device, dtype=dtype)

            )



    @skipIfRocm

    @requires_triton()

    @requires_h100()

    def test_triton_sync(self) -> None:

        torch.manual_seed(42 + self.rank)

        self._init_device()



        nvshmem_lib = nvshmem.enable_triton()

        group_name = dist.distributed_c10d._get_default_group().group_name

        symm_mem.enable_symm_mem_for_group(group_name)

        rank = self.rank

        numel = 1

        dtype = torch.int32



                                  

        local_data = symm_mem.empty(numel, dtype=dtype, device=self.device).fill_(0)

        remote_data = symm_mem.empty(numel, dtype=dtype, device=self.device).fill_(0)

        symm_mem.rendezvous(local_data, group=group_name)

        symm_mem.rendezvous(remote_data, group=group_name)



                                             

        nvshmem_sync_test_kernel[(1,)](

            local_data,

            remote_data,

            nelems=numel,

            extern_libs=nvshmem_lib,

            launch_cooperative_grid=True,

            num_ctas=1,

        )



                        

                                                                  

        expected_local = rank + 100

        torch.testing.assert_close(

            local_data, torch.tensor([expected_local], device=self.device, dtype=dtype)

        )



                                                                         

                                                                                 

        next_rank = (rank + 1) % self.world_size

        expected_remote = next_rank + 100

        torch.testing.assert_close(

            remote_data,

            torch.tensor([expected_remote], device=self.device, dtype=dtype),

        )



    @skipIfRocm

    @requires_triton()

    @requires_h100()

    def test_triton_alltoall(self) -> None:

        torch.manual_seed(42 + self.rank)

        self._init_device()

        nvshmem_lib = nvshmem.enable_triton()

        group_name = dist.distributed_c10d._get_default_group().group_name

        symm_mem.enable_symm_mem_for_group(group_name)

        world_size = dist.get_world_size()

        rank = self.rank

                                                              

        nelems_per_pe = 2

        dtype = torch.int64

                                                  

                                                   

        src_size = nelems_per_pe * world_size

        src = symm_mem.empty(src_size, dtype=dtype, device=self.device)

                                             

                                              

        for i in range(world_size):

            value = rank * 100 + i

            src[i * nelems_per_pe : (i + 1) * nelems_per_pe] = value

                            

        dst = symm_mem.empty(src_size, dtype=dtype, device=self.device).fill_(-1)

        symm_mem.rendezvous(src, group=group_name)

        symm_mem.rendezvous(dst, group=group_name)

                                     

        dist.barrier()

        team_handle = 0                                  

                                                      

        nvshmem_alltoall_kernel[(1,)](

            team_handle,

            dst,

            src,

            nelems_per_pe,

            extern_libs=nvshmem_lib,

            launch_cooperative_grid=True,

        )

                                    

        dist.barrier()

                        

        for i in range(world_size):

                                                                                       

                                               

            expected = i * 100 + rank

            actual = dst[i * nelems_per_pe : (i + 1) * nelems_per_pe]

            torch.testing.assert_close(actual, torch.full_like(actual, expected))



    @skipIfRocm

    @requires_triton()

    @requires_h100()

    def test_triton_broadcast(self) -> None:

        torch.manual_seed(42 + self.rank)

        self._init_device()

        nvshmem_lib = nvshmem.enable_triton()

        group_name = dist.distributed_c10d._get_default_group().group_name

        symm_mem.enable_symm_mem_for_group(group_name)

        rank = self.rank



                       

        nelems = 4                      

        dtype = torch.int64



                                                             

        pe_root = 0                         

        src = symm_mem.empty(nelems, dtype=dtype, device=self.device)

                            

        dst = symm_mem.empty(nelems, dtype=dtype, device=self.device).fill_(-999)



        if rank == pe_root:

                                              

            for i in range(nelems):

                src[i] = 100 + i

        else:

                                          

            src.fill_(-1)



        symm_mem.rendezvous(src, group=group_name)

        symm_mem.rendezvous(dst, group=group_name)



                                      

        dist.barrier()



                           

        team_handle = 0                      

        nvshmem_broadcast_kernel[(1,)](

            team_handle,

            dst,

            src,

            nelems,

            pe_root,

            extern_libs=nvshmem_lib,

            launch_cooperative_grid=True,

        )



                                     

        dist.barrier()



                                                                

        expected = [100 + i for i in range(nelems)]

        torch.testing.assert_close(

            dst, torch.tensor(expected, device=self.device, dtype=dtype)

        )



    @skipIfRocm

    @requires_triton()

    @requires_h100()

    @parametrize(

        "dtype",

        [

            torch.int8,

            torch.int16,

            torch.int32,

            torch.int64,

            torch.uint8,

            torch.float16,

            torch.float32,

            torch.float64,

            torch.bfloat16,

        ],

    )

    def test_triton_sum_reduce(self, dtype) -> None:

        torch.manual_seed(42 + self.rank)

        self._init_device()

        nvshmem_lib = nvshmem.enable_triton()

        group_name = dist.distributed_c10d._get_default_group().group_name

        symm_mem.enable_symm_mem_for_group(group_name)

        world_size = dist.get_world_size()

        rank = self.rank

                       

        nreduce = 3                                 

                                                                

        src = symm_mem.empty(nreduce, dtype=dtype, device=self.device)

        for i in range(nreduce):

            src[i] = (rank + 1) * (i + 1)                                          

                            

        dst = symm_mem.empty(nreduce, dtype=dtype, device=self.device).fill_(-1)

        symm_mem.rendezvous(src, group=group_name)

        symm_mem.rendezvous(dst, group=group_name)

                                    

        expected = []

        for i in range(nreduce):

                                                                                     

            total = sum((r + 1) * (i + 1) for r in range(world_size))

            expected.append(total)



                                      

        dist.barrier()



                                                

        team_handle = 0                      

        nvshmem_reduce_kernel[(1,)](

            team_handle,

            dst,

            src,

            nreduce,

            operation="sum",

            extern_libs=nvshmem_lib,

            launch_cooperative_grid=True,

        )



                                     

        dist.barrier()



                        

        torch.testing.assert_close(

            dst, torch.tensor(expected, device=self.device, dtype=dtype)

        )



    @skipIfRocm

    @requires_triton()

    @requires_h100()

    @parametrize(

        "dtype",

        [

            torch.int8,

            torch.int16,

            torch.int32,

            torch.int64,

            torch.float16,

            torch.float32,

            torch.float64,

            torch.bfloat16,

        ],

    )

    def test_triton_minmax_reduce(self, dtype) -> None:

        torch.manual_seed(42 + self.rank)

        self._init_device()

        nvshmem_lib = nvshmem.enable_triton()

        group_name = dist.distributed_c10d._get_default_group().group_name

        symm_mem.enable_symm_mem_for_group(group_name)

        world_size = dist.get_world_size()

        rank = self.rank

                       

        nreduce = 2                              

                                        

        src_min = symm_mem.empty(nreduce, dtype=dtype, device=self.device)

        src_max = symm_mem.empty(nreduce, dtype=dtype, device=self.device)

                                                

                                                          

                              

        for i in range(nreduce):

            if i == 0:

                src_min[i] = 10 + rank * 5                   

                src_max[i] = 10 + rank * 5

            else:

                src_min[i] = 20 - rank * 15                   

                src_max[i] = 20 - rank * 15

                             

        dst_min = symm_mem.empty(nreduce, dtype=dtype, device=self.device).fill_(-1)

        dst_max = symm_mem.empty(nreduce, dtype=dtype, device=self.device).fill_(-1)

        symm_mem.rendezvous(src_min, group=group_name)

        symm_mem.rendezvous(src_max, group=group_name)

        symm_mem.rendezvous(dst_min, group=group_name)

        symm_mem.rendezvous(dst_max, group=group_name)

                                    

        all_values = []

        for i in range(nreduce):

            values = []

            for r in range(world_size):

                if i == 0:

                    values.append(10 + r * 5)

                else:

                    values.append(20 - r * 15)

            all_values.append(values)

        expected_min = [min(vals) for vals in all_values]

        expected_max = [max(vals) for vals in all_values]

        dist.barrier()

                               

        team_handle = 0

        nvshmem_reduce_kernel[(1,)](

            team_handle,

            dst_min,

            src_min,

            nreduce,

            operation="min",

            extern_libs=nvshmem_lib,

            launch_cooperative_grid=True,

        )

                               

        nvshmem_reduce_kernel[(1,)](

            team_handle,

            dst_max,

            src_max,

            nreduce,

            operation="max",

            extern_libs=nvshmem_lib,

            launch_cooperative_grid=True,

        )

        dist.barrier()

                        

        torch.testing.assert_close(

            dst_min, torch.tensor(expected_min, device=self.device, dtype=dtype)

        )

        torch.testing.assert_close(

            dst_max, torch.tensor(expected_max, device=self.device, dtype=dtype)

        )



    @skipIfRocm

    @requires_triton()

    @requires_h100()

    @parametrize(

        "dtype",

        [

            torch.int8,

            torch.int16,

            torch.int32,

            torch.int64,

            torch.float16,

            torch.float32,

            torch.float64,

            torch.bfloat16,

        ],

    )

    def test_triton_prod_reduce(self, dtype) -> None:

        torch.manual_seed(42 + self.rank)

        self._init_device()

        nvshmem_lib = nvshmem.enable_triton()

        group_name = dist.distributed_c10d._get_default_group().group_name

        symm_mem.enable_symm_mem_for_group(group_name)

        world_size = dist.get_world_size()

        rank = self.rank

                       

        nreduce = 3                                 

                                                                

                                                                                     

        src = symm_mem.empty(nreduce, dtype=dtype, device=self.device)

        for i in range(nreduce):

                                                                             

            if i == 0:

                                                                               

                src[i] = 1 if rank % 2 == 0 else 2

            elif i == 1:

                                                                          

                src[i] = 1

            else:

                                                                                       

                src[i] = 1 if (rank // 2) % 2 == 0 else 2

                            

        dst = symm_mem.empty(nreduce, dtype=dtype, device=self.device).fill_(-1)

        symm_mem.rendezvous(src, group=group_name)

        symm_mem.rendezvous(dst, group=group_name)

                                    

        vals = torch.empty(nreduce, world_size, dtype=dtype)

        vals[0, ::2] = 1

        vals[0, 1::2] = 2

        vals[1] = 1

        vals2 = vals[2].view(-1, 2, 2)

        vals2[:, 0] = 1

        vals2[:, 1] = 2

        expected = vals.prod(-1).tolist()



                                      

        dist.barrier()



                                                    

        team_handle = 0                      

        nvshmem_reduce_kernel[(1,)](

            team_handle,

            dst,

            src,

            nreduce,

            operation="prod",

            extern_libs=nvshmem_lib,

            launch_cooperative_grid=True,

        )



                                     

        dist.barrier()



                        

        torch.testing.assert_close(

            dst, torch.tensor(expected, device=self.device, dtype=dtype)

        )





if __name__ == "__main__":

    run_tests()

