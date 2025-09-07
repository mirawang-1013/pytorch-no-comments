                                                   

from typing_extensions import Protocol, runtime_checkable



import torch





@runtime_checkable

class _Checkpointable(Protocol):                

    



    def __create_write_items__(self, fqn: str, object: object) -> list[object]:

        

        raise NotImplementedError(

            "_Checkpointable._create_write_items is not implemented"

        )



    def __create_chunk_list__(self) -> list[object]:

        

        raise NotImplementedError(

            "_Checkpointable._create_chunk_list is not implemented"

        )



    def __get_tensor_shard__(self, index: int) -> torch.Tensor:

        

        raise NotImplementedError(

            "_Checkpointable._get_tensor_shard is not implemented"

        )

