                          

from abc import ABC, abstractmethod

from dataclasses import dataclass, field

from typing import Callable, Optional, Union



import torch

from torch import Tensor

from torch.ao.quantization import ObserverOrFakeQuantize

from torch.ao.quantization.qconfig import _ObserverOrFakeQuantizeConstructor

from torch.fx import Node





__all__ = [

    "Quantizer",

    "QuantizationSpecBase",

    "QuantizationSpec",

    "FixedQParamsQuantizationSpec",

    "EdgeOrNode",

    "SharedQuantizationSpec",

    "DerivedQuantizationSpec",

    "QuantizationAnnotation",

]





class QuantizationSpecBase(ABC):              

    





@dataclass(eq=True, frozen=True)

class QuantizationSpec(QuantizationSpecBase):

    



    dtype: torch.dtype

                                                   

                                                      

                                               

                                            

    observer_or_fake_quant_ctr: _ObserverOrFakeQuantizeConstructor

    quant_min: Optional[int] = None

    quant_max: Optional[int] = None

    qscheme: Optional[torch.qscheme] = None

    ch_axis: Optional[int] = None

    is_dynamic: bool = False



    def __post_init__(self):

                                                

                                               

        if (

            self.quant_min is not None

            and self.quant_max is not None

            and self.quant_min > self.quant_max

        ):

            raise ValueError(

                f"quant_min {self.quant_min} must be <= quant_max {self.quant_max}."

            )



                                                          

                                                                  

        if self.ch_axis is not None and self.ch_axis < 0:

            raise ValueError("Ch_axis is < 0.")





@dataclass(eq=True, frozen=True)

class FixedQParamsQuantizationSpec(QuantizationSpecBase):

    dtype: torch.dtype

    scale: float

    zero_point: int

    quant_min: Optional[int] = None

    quant_max: Optional[int] = None

    qscheme: Optional[torch.qscheme] = None

    is_dynamic: bool = False





"""
The way we refer to other points of quantization in the graph will be either
an input edge or an output value
input edge is the connection between input node and the node consuming the input, so it's a Tuple[Node, Node]
output value is an fx Node
"""

EdgeOrNode = Union[tuple[Node, Node], Node]

EdgeOrNode.__module__ = "torch.ao.quantization.quantizer.quantizer"





@dataclass(eq=True, frozen=True)

class SharedQuantizationSpec(QuantizationSpecBase):

    



                                                                     

    edge_or_node: EdgeOrNode





@dataclass(eq=True, frozen=True)

class DerivedQuantizationSpec(QuantizationSpecBase):

    



    derived_from: list[EdgeOrNode]

    derive_qparams_fn: Callable[[list[ObserverOrFakeQuantize]], tuple[Tensor, Tensor]]

    dtype: torch.dtype

    quant_min: Optional[int] = None

    quant_max: Optional[int] = None

    qscheme: Optional[torch.qscheme] = None

    ch_axis: Optional[int] = None

    is_dynamic: bool = False





@dataclass

class QuantizationAnnotation:

    



                                                                

    input_qspec_map: dict[Node, Optional[QuantizationSpecBase]] = field(

        default_factory=dict

    )



                                                                             

                                                                 

    output_qspec: Optional[QuantizationSpecBase] = None



                                                                                   

                                                                                   

                                                       

    allow_implicit_sharing: bool = True



                                          

    _annotated: bool = False





class Quantizer(ABC):

    def transform_for_annotation(

        self, model: torch.fx.GraphModule

    ) -> torch.fx.GraphModule:

        

        return model



                                                                          

                                               

    @abstractmethod

    def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:

        pass



                                                              

    @abstractmethod

    def validate(self, model: torch.fx.GraphModule) -> None:

        pass



    def prepare_obs_or_fq_callback(

        self,

        model: torch.fx.GraphModule,

        edge_or_node_to_obs_or_fq: dict[EdgeOrNode, ObserverOrFakeQuantize],

    ) -> None:

        

        return

