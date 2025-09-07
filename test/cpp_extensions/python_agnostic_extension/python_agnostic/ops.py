import torch

from torch import Tensor





lib = torch.library._scoped_library("python_agnostic", "FRAGMENT")

lib.define("ultra_norm(Tensor[] inputs) -> Tensor")





def ultra_norm(inputs: list[Tensor]) -> Tensor:

    

    return torch.ops.python_agnostic.ultra_norm.default(inputs)

