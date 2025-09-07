from collections.abc import Iterator

from typing import Union



import torch.nn as nn

from torch.distributed._shard.sharded_tensor import ShardedTensor



from .api import ShardedOptimizer





def named_params_with_sharded_tensor(

    module: nn.Module,

    prefix: str = "",

    recurse: bool = True,

) -> Iterator[tuple[str, Union[nn.Parameter, ShardedTensor]]]:

    

    modules = module.named_modules(prefix=prefix) if recurse else [(prefix, module)]



    memo = set()

    for mod_prefix, mod in modules:

                                        

        for name, val in vars(mod).items():

            if isinstance(val, ShardedTensor) and val not in memo:

                memo.add(val)

                name = mod_prefix + ("." if mod_prefix else "") + name

                yield name, val



                            

    for name, val in module.named_parameters():

        yield name, val

