                                                   



from .core import MaskedTensor





__all__ = [

    "as_masked_tensor",

    "masked_tensor",

]





                                                    

                                                 

                                                                                      





def masked_tensor(

    data: object, mask: object, requires_grad: bool = False

) -> MaskedTensor:

    return MaskedTensor(data, mask, requires_grad)





def as_masked_tensor(data: object, mask: object) -> MaskedTensor:

    return MaskedTensor._from_values(data, mask)

