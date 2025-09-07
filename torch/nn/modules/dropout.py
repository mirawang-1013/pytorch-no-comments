import torch.nn.functional as F

from torch import Tensor



from .module import Module





__all__ = [

    "Dropout",

    "Dropout1d",

    "Dropout2d",

    "Dropout3d",

    "AlphaDropout",

    "FeatureAlphaDropout",

]





class _DropoutNd(Module):

    __constants__ = ["p", "inplace"]

    p: float

    inplace: bool



    def __init__(self, p: float = 0.5, inplace: bool = False) -> None:

        super().__init__()

        if p < 0 or p > 1:

            raise ValueError(

                f"dropout probability has to be between 0 and 1, but got {p}"

            )

        self.p = p

        self.inplace = inplace



    def extra_repr(self) -> str:

        return f"p={self.p}, inplace={self.inplace}"





class Dropout(_DropoutNd):

    



    def forward(self, input: Tensor) -> Tensor:

        

        return F.dropout(input, self.p, self.training, self.inplace)





class Dropout1d(_DropoutNd):

    



    def forward(self, input: Tensor) -> Tensor:

        

        return F.dropout1d(input, self.p, self.training, self.inplace)





class Dropout2d(_DropoutNd):

    



    def forward(self, input: Tensor) -> Tensor:

        

        return F.dropout2d(input, self.p, self.training, self.inplace)





class Dropout3d(_DropoutNd):

    



    def forward(self, input: Tensor) -> Tensor:

        

        return F.dropout3d(input, self.p, self.training, self.inplace)





class AlphaDropout(_DropoutNd):

    



    def forward(self, input: Tensor) -> Tensor:

        

        return F.alpha_dropout(input, self.p, self.training)





class FeatureAlphaDropout(_DropoutNd):

    



    def forward(self, input: Tensor) -> Tensor:

        

        return F.feature_alpha_dropout(input, self.p, self.training)

