



import dataclasses





                                                                           

                                                                             

                                                                          

                                                                             

                                      





@dataclasses.dataclass(frozen=True)

class AOTInput:

    



    def expr(self) -> str:

        raise NotImplementedError("Subclasses must implement expr()")



    def is_param(self) -> bool:

        

        return False



    def is_buffer(self) -> bool:

        

        return False



    def is_tangent(self) -> bool:

        

        return False





                                                                             

                                                           





@dataclasses.dataclass(frozen=True)

class DifferentiableAOTInput(AOTInput):

    





@dataclasses.dataclass(frozen=True)

class AOTOutput:

    



    def expr(self) -> str:

        raise NotImplementedError("Subclasses must implement expr()")



    def is_grad(self) -> bool:

        

        return False





@dataclasses.dataclass(frozen=True)

class DifferentiableAOTOutput(AOTOutput):

    





              



          



              





@dataclasses.dataclass(frozen=True)

class ParamAOTInput(DifferentiableAOTInput):

    



    target: str



    def expr(self) -> str:

        return f"self.get_parameter({self.target!r})"



    def is_param(self) -> bool:

        return True



    def is_buffer(self) -> bool:

        return False





@dataclasses.dataclass(frozen=True)

class BufferAOTInput(DifferentiableAOTInput):

    



    target: str



    def expr(self) -> str:

        return f"self.get_buffer({self.target!r})"



    def is_param(self) -> bool:

        return False



    def is_buffer(self) -> bool:

        return True





@dataclasses.dataclass(frozen=True)

class DummyAOTInput(AOTInput):

    



    idx: int



    def expr(self) -> str:

        return f"__dummy{self.idx}"





@dataclasses.dataclass(frozen=True)

class PlainAOTInput(DifferentiableAOTInput):

    



    idx: int



    def expr(self) -> str:

        return f"args[{self.idx}]"





@dataclasses.dataclass(frozen=True)

class SubclassGetAttrAOTInput(AOTInput):

    



    base: AOTInput

    attr: str



    def expr(self) -> str:

        return f"{self.base.expr()}.{self.attr}"



    def is_param(self) -> bool:

        return self.base.is_param()



    def is_buffer(self) -> bool:

        return self.base.is_buffer()



    def is_tangent(self) -> bool:

        return self.base.is_tangent()





@dataclasses.dataclass(frozen=True)

class SubclassSizeAOTInput(AOTInput):

    



    base: AOTInput

    idx: int



    def expr(self) -> str:

        return f"{self.base.expr()}.size({self.idx})"





@dataclasses.dataclass(frozen=True)

class SubclassStrideAOTInput(AOTInput):

    



    base: AOTInput

    idx: int



    def expr(self) -> str:

        return f"{self.base.expr()}.stride({self.idx})"





@dataclasses.dataclass(frozen=True)

class ViewBaseAOTInput(DifferentiableAOTInput):

    



    base_of: AOTInput



    def expr(self) -> str:

        return f"{self.base_of.expr()}._base"





@dataclasses.dataclass(frozen=True)

class SyntheticBaseAOTInput(DifferentiableAOTInput):

    



    base_of: AOTInput



    def expr(self) -> str:

        return f"__make_synthetic_base({self.base_of.expr()})"





@dataclasses.dataclass(frozen=True)

class PhiloxForwardSeedAOTInput(AOTInput):

    



    def expr(self) -> str:

        return "__philox_forward_seed"





@dataclasses.dataclass(frozen=True)

class PhiloxForwardBaseOffsetAOTInput(AOTInput):

    



    def expr(self) -> str:

        return "__philox_forward_base_offset"





@dataclasses.dataclass(frozen=True)

class PhiloxBackwardSeedAOTInput(AOTInput):

    



    def expr(self) -> str:

        return "__philox_backward_seed"





@dataclasses.dataclass(frozen=True)

class PhiloxBackwardBaseOffsetAOTInput(AOTInput):

    



    def expr(self) -> str:

        return "__philox_backward_base_offset"





@dataclasses.dataclass(frozen=True)

class ForwardTokenAOTInput(AOTInput):

    



    idx: int



    def expr(self) -> str:

        return f"__forward_token{self.idx}"





@dataclasses.dataclass(frozen=True)

class BackwardTokenAOTInput(AOTInput):

    



    idx: int



    def expr(self) -> str:

        return f"__backward_token{self.idx}"





                                                                           

         

                                                                         

                                                                       

                                 

@dataclasses.dataclass(frozen=True)

class TangentAOTInput(DifferentiableAOTInput):

    



    output: DifferentiableAOTOutput



    def __post_init__(self) -> None:

        assert isinstance(self.output, DifferentiableAOTOutput)



    def expr(self) -> str:

        return f"__output_tangent({self.output.expr()})"



    def is_tangent(self) -> bool:

        return True





              



           



              





@dataclasses.dataclass(frozen=True)

class PlainAOTOutput(DifferentiableAOTOutput):

    



    idx: int



    def expr(self) -> str:

        return f"output[{self.idx}]"





@dataclasses.dataclass(frozen=True)

class InputMutationAOTOutput(DifferentiableAOTOutput):

    



    mutated_input: AOTInput



    def expr(self) -> str:

        return f"__input_mutation({self.mutated_input.expr()})"





@dataclasses.dataclass(frozen=True)

class IntermediateBaseAOTOutput(DifferentiableAOTOutput):

    



    base_of: "AOTOutput"



    def expr(self) -> str:

        return f"__intermediate_base({self.base_of.expr()})"





                                                                          

                                  

@dataclasses.dataclass(frozen=True)

class MetadataMutationAOTOutput(DifferentiableAOTOutput):

    idx: int



    def expr(self) -> str:

        return f"__aliased_arg_with_metadata_mutation{self.idx}"





                                                                         

                                                                       

                                 

@dataclasses.dataclass(frozen=True)

class GradAOTOutput(DifferentiableAOTOutput):

    



    grad_of: DifferentiableAOTInput



    def __post_init__(self) -> None:

        assert isinstance(self.grad_of, DifferentiableAOTInput)



    def expr(self) -> str:

        return f"__grad({self.grad_of.expr()})"



    def is_grad(self) -> bool:

        return True





@dataclasses.dataclass(frozen=True)

class PhiloxUpdatedForwardOffsetAOTOutput(AOTOutput):

    



    def expr(self) -> str:

        return "__philox_updated_forward_offset"





@dataclasses.dataclass(frozen=True)

class PhiloxUpdatedBackwardOffsetAOTOutput(AOTOutput):

    



    def expr(self) -> str:

        return "__philox_updated_backward_offset"





@dataclasses.dataclass(frozen=True)

class ForwardTokenAOTOutput(AOTOutput):

    



    idx: int



    def expr(self) -> str:

        return f"__forward_token{self.idx}"





@dataclasses.dataclass(frozen=True)

class BackwardTokenAOTOutput(AOTOutput):

    



    idx: int



    def expr(self) -> str:

        return f"__backward_token{self.idx}"





                                                                             

                                                                            

                                                                    

                       

@dataclasses.dataclass(frozen=True)

class SubclassGetAttrAOTOutput(AOTOutput):

    



    base: AOTOutput

    attr: str



    def expr(self) -> str:

        return f"{self.base.expr()}.{self.attr}"



    def is_grad(self) -> bool:

        return self.base.is_grad()





@dataclasses.dataclass(frozen=True)

class SubclassSizeAOTOutput(AOTOutput):

    



    base: AOTOutput

    idx: int



    def expr(self) -> str:

        return f"{self.base.expr()}.size({self.idx})"





@dataclasses.dataclass(frozen=True)

class SubclassStrideAOTOutput(AOTOutput):

    



    base: AOTOutput

    idx: int



    def expr(self) -> str:

        return f"{self.base.expr()}.stride({self.idx})"





@dataclasses.dataclass(frozen=True)

class DummyAOTOutput(AOTOutput):

    



    idx: int



    def expr(self) -> str:

        return f"__dummy{self.idx}"





@dataclasses.dataclass(frozen=True)

class SavedForBackwardsAOTOutput(AOTOutput):

    idx: int



    def expr(self) -> str:

        return f"__saved_for_backwards_{self.idx}"

