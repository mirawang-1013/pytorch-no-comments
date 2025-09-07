from __future__ import annotations



from typing import TYPE_CHECKING



from .quantizer import QuantizationAnnotation, Quantizer





if TYPE_CHECKING:

    import torch

    from torch.fx import Node



__all__ = [

    "ComposableQuantizer",

]





class ComposableQuantizer(Quantizer):

    



    def __init__(self, quantizers: list[Quantizer]):

        super().__init__()

        self.quantizers = quantizers

        self._graph_annotations: dict[Node, QuantizationAnnotation] = {}



    def _record_and_validate_annotations(

        self, gm: torch.fx.GraphModule, quantizer: Quantizer

    ) -> None:

        for n in gm.graph.nodes:

            if "quantization_annotation" in n.meta:

                                                             

                                                            

                if n in self._graph_annotations and (

                    id(self._graph_annotations[n])

                    != id(n.meta["quantization_annotation"])

                ):

                    raise RuntimeError(

                        f"Quantizer {quantizer.__class__.__name__} has changed annotations on node {n}"

                    )

                else:

                    self._graph_annotations[n] = n.meta["quantization_annotation"]

            else:

                if n in self._graph_annotations:

                    raise RuntimeError(

                        f"Quantizer {quantizer.__class__.__name__} has removed annotations on node {n}"

                    )



    def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:

        

        for quantizer in self.quantizers:

            quantizer.annotate(model)

            self._record_and_validate_annotations(model, quantizer)

        return model



    def transform_for_annotation(

        self, model: torch.fx.GraphModule

    ) -> torch.fx.GraphModule:

        for quantizer in self.quantizers:

            model = quantizer.transform_for_annotation(model)

        return model



    def validate(self, model: torch.fx.GraphModule) -> None:

        pass

