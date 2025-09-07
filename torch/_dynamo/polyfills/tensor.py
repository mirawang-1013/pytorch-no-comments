from typing import Any



import torch



from ..decorators import substitute_in_graph





@substitute_in_graph(                          

    torch.Tensor._make_subclass

)

def make_subclass(

    cls: type[Any], data: torch.Tensor, requires_grad: bool = False, **kwargs: Any

) -> Any:

    with torch._C.DisableTorchFunctionSubclass():

                                                                                 

                                                      

                                                                                                                                            

        assert len(kwargs) == 0, (

            "_make_subclass only supports requires_grad as keyword arg"

        )

        data = data.detach()



                                                                                      

        if data.requires_grad != requires_grad:

            data.requires_grad = requires_grad



                                                                                  

        if cls is torch.Tensor:

            return torch.Tensor(data)



                                       

                                          

                                                                                    

                                                                      

        return data.as_subclass(cls)





__all__ = [

    "make_subclass",

]

