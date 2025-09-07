from typing import Any, cast



import torch

from torch import nn



from .base_structured_sparsifier import BaseStructuredSparsifier

from .parametrization import FakeStructuredSparsity





class LSTMSaliencyPruner(BaseStructuredSparsifier):

    



    def update_mask(self, module: nn.Module, tensor_name: str, **kwargs: Any) -> None:

        weights = getattr(module, tensor_name)



        for p in getattr(module.parametrizations, tensor_name):

            if isinstance(p, FakeStructuredSparsity):

                mask = cast(torch.Tensor, p.mask)



                                                   

                if weights.dim() <= 1:

                    raise Exception(                

                        "Structured pruning can only be applied to a 2+dim weight tensor!"

                    )

                                                  

                dims = tuple(range(1, weights.dim()))

                saliency = weights.norm(dim=dims, p=1)



                                            

                split_size = len(mask) // 4

                masks = torch.split(mask, split_size)

                saliencies = torch.split(saliency, split_size)



                for keep_mask, sal in zip(masks, saliencies):

                                                          

                    k = int(len(keep_mask) * kwargs["sparsity_level"])

                    prune = sal.topk(k, largest=False, sorted=False).indices

                    keep_mask.data[prune] = False                                       

