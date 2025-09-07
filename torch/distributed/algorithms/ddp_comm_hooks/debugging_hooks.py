from typing import Any



import torch

from torch.distributed import GradBucket





__all__ = ["noop_hook"]





def noop_hook(_: Any, bucket: GradBucket) -> torch.futures.Future[torch.Tensor]:

    

    fut: torch.futures.Future[torch.Tensor] = torch.futures.Future()

    fut.set_result(bucket.buffer())



    return fut

