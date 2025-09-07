                                   



         

                                                



from dataclasses import dataclass



import torch

from torch.multiprocessing.reductions import reduce_tensor

from torch.testing._internal.common_distributed import MultiProcContinuousTest

from torch.testing._internal.common_utils import (

    requires_cuda_p2p_access,

    run_tests,

    skipIfRocm,

)





                                                  

device_type = "cuda"

device_module = torch.get_device_module(device_type)





@dataclass

class CupyWrapper:

    data_ptr: int

    size_in_bytes: int



    @property

    def __cuda_array_interface__(self):

        return {

            "shape": (self.size_in_bytes,),

            "typestr": "|u1",

            "data": (self.data_ptr, False),

            "version": 3,

        }





def from_buffer(

    data_ptr: int, size_in_bytes: int, device: str, dtype: torch.dtype

) -> torch.Tensor:

    data = torch.as_tensor(CupyWrapper(data_ptr, size_in_bytes), device=device).view(

        dtype

    )

    assert data.data_ptr() == data_ptr

    return data





@requires_cuda_p2p_access()

class CupyAsTensorTest(MultiProcContinuousTest):

    @classmethod

    def backend_str(cls):

        return "gloo"



    def _init_device(self) -> None:

                                         

                                                                                                                                                                    

        torch.cuda.memory._set_allocator_settings("expandable_segments:True")

                                                

        device_module.set_device(self.device)

        torch.empty(1, device=self.device)



    @property

    def device(self) -> torch.device:

        return torch.device(device_type, self.rank)



    @skipIfRocm

    def test_cupy_as_tensor(self) -> None:

        

        self._init_device()



        tensor: torch.Tensor

        if self.rank == 1:

                                                                                

            tensor = torch.randn(2333, device=self.device)

            tensor_meta = reduce_tensor(tensor)

            torch.distributed.broadcast_object_list([tensor_meta], src=1)

        else:

            recv_list = [None]

            torch.distributed.broadcast_object_list(recv_list, src=1)

            tensor_meta = recv_list[0]

            func, args = tensor_meta

            args = list(args)

            args[6] = self.rank

            ipc_tensor = func(*args)

            tensor = from_buffer(

                ipc_tensor.data_ptr(),

                ipc_tensor.numel() * ipc_tensor.element_size(),

                self.device,

                ipc_tensor.dtype,

            )



        torch.distributed.barrier()

        if self.rank == 1:

            tensor.fill_(1)

        device_module.synchronize()

        torch.distributed.barrier()

        assert tensor.allclose(tensor, 1)

        torch.distributed.barrier()



    @classmethod

    def tearDownClass(cls):

        torch.cuda.memory._set_allocator_settings("expandable_segments:False")

        super().tearDownClass()





if __name__ == "__main__":

    run_tests()

