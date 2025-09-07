import torch.nn.functional as F

from torch import Tensor



from .module import Module





__all__ = ["PixelShuffle", "PixelUnshuffle"]





class PixelShuffle(Module):

    



    __constants__ = ["upscale_factor"]

    upscale_factor: int



    def __init__(self, upscale_factor: int) -> None:

        super().__init__()

        self.upscale_factor = upscale_factor



    def forward(self, input: Tensor) -> Tensor:

        

        return F.pixel_shuffle(input, self.upscale_factor)



    def extra_repr(self) -> str:

        

        return f"upscale_factor={self.upscale_factor}"





class PixelUnshuffle(Module):

    



    __constants__ = ["downscale_factor"]

    downscale_factor: int



    def __init__(self, downscale_factor: int) -> None:

        super().__init__()

        self.downscale_factor = downscale_factor



    def forward(self, input: Tensor) -> Tensor:

        

        return F.pixel_unshuffle(input, self.downscale_factor)



    def extra_repr(self) -> str:

        

        return f"downscale_factor={self.downscale_factor}"

