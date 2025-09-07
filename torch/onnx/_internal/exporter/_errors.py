



from __future__ import annotations



import torch.onnx.errors





class TorchExportError(torch.onnx.errors.OnnxExporterError):

    





class ConversionError(torch.onnx.errors.OnnxExporterError):

    





class DispatchError(ConversionError):

    





class GraphConstructionError(ConversionError):

    

