from typing import Optional, TYPE_CHECKING, Union



import torch





if TYPE_CHECKING:

    from torch.ao.quantization.qconfig import QConfig               





__all__ = ["Linear"]





class Linear(torch.ao.nn.qat.Linear):

    



    def __init__(

        self,

        in_features: int,

        out_features: int,

        bias: bool = True,

        qconfig: Optional["QConfig"] = None,

        device: Optional[Union[int, str, torch.device]] = None,

        dtype: Optional[str] = None,

    ) -> None:

        super().__init__(in_features, out_features, bias, qconfig, device, dtype)

        if not torch.ao.quantization.qconfig._activation_is_memoryless(qconfig):                          

            raise ValueError(

                "Dynamic QAT requires a memoryless observer."

                + "This means a MovingAverage observer with averaging constant equal to 1"

            )

