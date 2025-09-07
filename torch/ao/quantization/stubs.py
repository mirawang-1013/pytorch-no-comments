from typing import Any, Optional



import torch

from torch import nn

from torch.ao.quantization import QConfig





__all__ = ["QuantStub", "DeQuantStub", "QuantWrapper"]





class QuantStub(nn.Module):

    



    def __init__(self, qconfig: Optional[QConfig] = None):

        super().__init__()

        if qconfig:

            self.qconfig = qconfig



    def forward(self, x: torch.Tensor) -> torch.Tensor:

        return x





class DeQuantStub(nn.Module):

    



    def __init__(self, qconfig: Optional[Any] = None):

        super().__init__()

        if qconfig:

            self.qconfig = qconfig



    def forward(self, x: torch.Tensor) -> torch.Tensor:

        return x





class QuantWrapper(nn.Module):

    



    quant: QuantStub

    dequant: DeQuantStub

    module: nn.Module



    def __init__(self, module: nn.Module):

        super().__init__()

        qconfig = getattr(module, "qconfig", None)

        self.add_module("quant", QuantStub(qconfig))

        self.add_module("dequant", DeQuantStub(qconfig))

        self.add_module("module", module)

        self.train(module.training)



    def forward(self, X: torch.Tensor) -> torch.Tensor:

        X = self.quant(X)

        X = self.module(X)

        return self.dequant(X)

