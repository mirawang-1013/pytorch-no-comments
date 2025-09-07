                          

from typing import Optional



import torch.nn.functional as F

from torch import Tensor

from torch.nn.common_types import _ratio_2_t, _ratio_any_t, _size_2_t, _size_any_t



from .module import Module





__all__ = ["Upsample", "UpsamplingNearest2d", "UpsamplingBilinear2d"]





class Upsample(Module):

    



    __constants__ = [

        "size",

        "scale_factor",

        "mode",

        "align_corners",

        "name",

        "recompute_scale_factor",

    ]

    name: str

    size: Optional[_size_any_t]

    scale_factor: Optional[_ratio_any_t]

    mode: str

    align_corners: Optional[bool]

    recompute_scale_factor: Optional[bool]



    def __init__(

        self,

        size: Optional[_size_any_t] = None,

        scale_factor: Optional[_ratio_any_t] = None,

        mode: str = "nearest",

        align_corners: Optional[bool] = None,

        recompute_scale_factor: Optional[bool] = None,

    ) -> None:

        super().__init__()

        self.name = type(self).__name__

        self.size = size

        if isinstance(scale_factor, tuple):

            self.scale_factor = tuple(float(factor) for factor in scale_factor)

        else:

            self.scale_factor = float(scale_factor) if scale_factor else None

        self.mode = mode

        self.align_corners = align_corners

        self.recompute_scale_factor = recompute_scale_factor



    def forward(self, input: Tensor) -> Tensor:

        

        return F.interpolate(

            input,

            self.size,

            self.scale_factor,

            self.mode,

            self.align_corners,

            recompute_scale_factor=self.recompute_scale_factor,

        )



    def __setstate__(self, state):

        if "recompute_scale_factor" not in state:

            state["recompute_scale_factor"] = True



        super().__setstate__(state)



    def extra_repr(self) -> str:

        

        if self.scale_factor is not None:

            info = "scale_factor=" + repr(self.scale_factor)

        else:

            info = "size=" + repr(self.size)

        info += ", mode=" + repr(self.mode)

        return info





class UpsamplingNearest2d(Upsample):

    



    def __init__(

        self,

        size: Optional[_size_2_t] = None,

        scale_factor: Optional[_ratio_2_t] = None,

    ) -> None:

        super().__init__(size, scale_factor, mode="nearest")





class UpsamplingBilinear2d(Upsample):

    



    def __init__(

        self,

        size: Optional[_size_2_t] = None,

        scale_factor: Optional[_ratio_2_t] = None,

    ) -> None:

        super().__init__(size, scale_factor, mode="bilinear", align_corners=True)

