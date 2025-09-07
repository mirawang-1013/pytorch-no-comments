                          

from .base_structured_sparsifier import BaseStructuredSparsifier





class SaliencyPruner(BaseStructuredSparsifier):

    



    def update_mask(self, module, tensor_name, **kwargs):

                                                                                                    

        weights = getattr(module, tensor_name)

        mask = getattr(module.parametrizations, tensor_name)[0].mask



                                                                             

        if weights.dim() <= 1:

            raise Exception(                

                "Structured pruning can only be applied to a 2+dim weight tensor!"

            )

        saliency = -weights.norm(dim=tuple(range(1, weights.dim())), p=1)

        assert saliency.shape == mask.shape



        num_to_pick = int(len(mask) * kwargs["sparsity_level"])

        prune = saliency.topk(num_to_pick).indices



                                                                

        mask.data[prune] = False

