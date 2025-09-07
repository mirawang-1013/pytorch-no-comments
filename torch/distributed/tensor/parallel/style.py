                          

                                                   

from abc import ABC, abstractmethod

from functools import partial

from typing import Any, Optional, Union



import torch

import torch.nn as nn

from torch.distributed.tensor import (

    DeviceMesh,

    distribute_module,

    distribute_tensor,

    DTensor,

    Replicate,

    Shard,

)

from torch.distributed.tensor.placement_types import Placement





__all__ = [

    "ParallelStyle",

    "RowwiseParallel",

    "SequenceParallel",

    "ColwiseParallel",

    "PrepareModuleInput",

    "PrepareModuleInputOutput",

    "PrepareModuleOutput",

]





class ParallelStyle(ABC):

    



    src_data_rank: Optional[int] = 0



    @abstractmethod

    def _apply(self, module: nn.Module, device_mesh: DeviceMesh) -> nn.Module: ...





class ColwiseParallel(ParallelStyle):

    



    def __init__(

        self,

        *,

        input_layouts: Optional[Placement] = None,

        output_layouts: Optional[Placement] = None,

        use_local_output: bool = True,

    ):

        super().__init__()

        self.input_layouts = (input_layouts or Replicate(),)

        self.output_layouts = (output_layouts or Shard(-1),)

                                                             

                                     

                                     

        self.desired_input_layouts = (Replicate(),)

        self.use_local_output = use_local_output



    @staticmethod

    def _prepare_input_fn(

        input_layouts, desired_input_layouts, mod, inputs, device_mesh

    ):

                                                                                                



                                                                      

        input_tensor = inputs[0]

        if not isinstance(input_tensor, DTensor):

            input_tensor = DTensor.from_local(

                input_tensor, device_mesh, input_layouts, run_check=False

            )



                                                                               

        if input_layouts != desired_input_layouts:

            input_tensor = input_tensor.redistribute(

                placements=desired_input_layouts, async_op=True

            )

        return input_tensor



    def _partition_linear_fn(self, name, module, device_mesh):

                                                                   

                                                                   

                                      

        for name, param in module.named_parameters():

            dist_param = nn.Parameter(

                distribute_tensor(

                    param, device_mesh, [Shard(0)], src_data_rank=self.src_data_rank

                )

            )

            module.register_parameter(name, dist_param)



    def _partition_embedding_fn(self, name, module, device_mesh):

                                                                        

        for name, param in module.named_parameters():

            dist_param = nn.Parameter(

                distribute_tensor(

                    param, device_mesh, [Shard(1)], src_data_rank=self.src_data_rank

                )

            )

            module.register_parameter(name, dist_param)



    @staticmethod

    def _prepare_output_fn(output_layouts, use_local_output, mod, outputs, device_mesh):

                                                                      

        if outputs.placements != output_layouts:

            outputs = outputs.redistribute(placements=output_layouts, async_op=True)

                              

        return outputs.to_local() if use_local_output else outputs



    def _apply(self, module: nn.Module, device_mesh: DeviceMesh) -> nn.Module:

        if isinstance(module, nn.Linear):

            partition_fn = self._partition_linear_fn

        elif isinstance(module, nn.Embedding):

            partition_fn = self._partition_embedding_fn

        else:

            raise NotImplementedError(

                "ColwiseParallel currently only support nn.Linear and nn.Embedding!"

            )



        return distribute_module(

            module,

            device_mesh,

            partition_fn,

            partial(

                self._prepare_input_fn, self.input_layouts, self.desired_input_layouts

            ),

            partial(

                self._prepare_output_fn, self.output_layouts, self.use_local_output

            ),

        )



    def __repr__(self) -> str:

        tmpstr = self.__class__.__name__ + "("

        tmpstr += f"input_layouts={self.input_layouts}, "

        tmpstr += f"output_layouts={self.output_layouts}, "

        tmpstr += f"use_local_output={self.use_local_output}"

        tmpstr += ")"

        return tmpstr





class RowwiseParallel(ParallelStyle):

    



    def __init__(

        self,

        *,

        input_layouts: Optional[Placement] = None,

        output_layouts: Optional[Placement] = None,

        use_local_output: bool = True,

    ):

        super().__init__()

        self.input_layouts = (input_layouts or Shard(-1),)

        self.output_layouts = (output_layouts or Replicate(),)

        self.use_local_output = use_local_output



    @staticmethod

    def _prepare_input_fn(

        input_layouts, desired_input_layouts, mod, inputs, device_mesh

    ):

        input_tensor = inputs[0]

        if not isinstance(input_tensor, DTensor):

            input_tensor = DTensor.from_local(

                input_tensor, device_mesh, input_layouts, run_check=False

            )



        if input_layouts != desired_input_layouts:

            input_tensor = input_tensor.redistribute(

                placements=desired_input_layouts, async_op=True

            )

        return input_tensor



    def _partition_linear_fn(self, name, module, device_mesh):

                                                                                   

                                                                      

                                      

        module.register_parameter(

            "weight",

            nn.Parameter(

                distribute_tensor(

                    module.weight,

                    device_mesh,

                    [Shard(1)],

                    src_data_rank=self.src_data_rank,

                )

            ),

        )

        if getattr(module, "bias", None) is not None:

                                        

            module.register_parameter(

                "bias",

                nn.Parameter(

                    distribute_tensor(

                        module.bias,

                        device_mesh,

                        [Replicate()],

                        src_data_rank=self.src_data_rank,

                    )

                ),

            )



    def _partition_embedding_fn(self, name, module, device_mesh):

                                                    

        for name, param in module.named_parameters():

            dist_param = nn.Parameter(

                distribute_tensor(

                    param, device_mesh, [Shard(0)], src_data_rank=self.src_data_rank

                )

            )

            module.register_parameter(name, dist_param)



    @staticmethod

    def _prepare_output_fn(output_layouts, use_local_output, mod, outputs, device_mesh):

                                                                                

                                      

                                       

        if outputs.placements != output_layouts:

            outputs = outputs.redistribute(placements=output_layouts, async_op=True)

                                                          

        return outputs.to_local() if use_local_output else outputs



    def _apply(self, module: nn.Module, device_mesh: DeviceMesh) -> nn.Module:

        if isinstance(module, nn.Linear):

            partition_fn = self._partition_linear_fn

                                                                                     

            self.desired_input_layouts: tuple[Placement, ...] = (Shard(-1),)

        elif isinstance(module, nn.Embedding):

            partition_fn = self._partition_embedding_fn

                                                                                 

            self.desired_input_layouts = (Replicate(),)

        else:

            raise NotImplementedError(

                "RowwiseParallel currently only support nn.Linear and nn.Embedding!"

            )



        return distribute_module(

            module,

            device_mesh,

            partition_fn,

            partial(

                self._prepare_input_fn, self.input_layouts, self.desired_input_layouts

            ),

            partial(

                self._prepare_output_fn, self.output_layouts, self.use_local_output

            ),

        )



    def __repr__(self) -> str:

        tmpstr = self.__class__.__name__ + "("

        tmpstr += f"input_layouts={self.input_layouts}, "

        tmpstr += f"output_layouts={self.output_layouts}, "

        tmpstr += f"use_local_output={self.use_local_output}"

        tmpstr += ")"

        return tmpstr





class SequenceParallel(ParallelStyle):

    



    def __init__(self, *, sequence_dim: int = 1, use_local_output: bool = False):

        super().__init__()

        self.sequence_sharding = (Shard(sequence_dim),)

        self.use_local_output = use_local_output



    def _replicate_module_fn(

        self, name: str, module: nn.Module, device_mesh: DeviceMesh

    ):

        for p_name, param in module.named_parameters():

                                                                                          

                                              

            replicated_param = torch.nn.Parameter(

                DTensor.from_local(param, device_mesh, [Replicate()], run_check=False)

            )

            module.register_parameter(p_name, replicated_param)



    @staticmethod

    def _prepare_input_fn(sequence_sharding, mod, inputs, device_mesh):

        input_tensor = inputs[0]

        if isinstance(input_tensor, DTensor):

                                                                                                           

            if input_tensor.placements != sequence_sharding:

                input_tensor = input_tensor.redistribute(

                    placements=sequence_sharding, async_op=True

                )

            return input_tensor

        elif isinstance(input_tensor, torch.Tensor):

                                                                                                   

            return DTensor.from_local(

                input_tensor, device_mesh, sequence_sharding, run_check=False

            )

        else:

            raise ValueError(

                f"expecting input of {mod} to be a torch.Tensor or DTensor, but got {input_tensor}"

            )



    @staticmethod

    def _prepare_output_fn(use_local_output, mod, outputs, device_mesh):

        return outputs.to_local() if use_local_output else outputs



    def _apply(self, module: nn.Module, device_mesh: DeviceMesh) -> nn.Module:

        return distribute_module(

            module,

            device_mesh,

            self._replicate_module_fn,

            partial(self._prepare_input_fn, self.sequence_sharding),

            partial(self._prepare_output_fn, self.use_local_output),

        )



    def __repr__(self) -> str:

        tmpstr = self.__class__.__name__ + "("

        if len(self.sequence_sharding) == 1:

            tmpstr += f"sequence_dim={self.sequence_sharding[0].dim}, "

        tmpstr += f"use_local_output={self.use_local_output}"

        tmpstr += ")"

        return tmpstr





class PrepareModuleInput(ParallelStyle):

    



    def __init__(

        self,

        *,

        input_layouts: Optional[Union[Placement, tuple[Optional[Placement]]]] = None,

        desired_input_layouts: Optional[

            Union[Placement, tuple[Optional[Placement]]]

        ] = None,

        input_kwarg_layouts: Optional[dict[str, Placement]] = None,

        desired_input_kwarg_layouts: Optional[dict[str, Placement]] = None,

        use_local_output: bool = False,

    ):

        self.input_layouts = (

            (input_layouts,) if isinstance(input_layouts, Placement) else input_layouts

        )

        self.desired_input_layouts = (

            (desired_input_layouts,)

            if isinstance(desired_input_layouts, Placement)

            else desired_input_layouts

        )

        self.use_local_output = use_local_output

        if self.input_layouts is not None:

            assert self.desired_input_layouts is not None, (

                "desired module inputs should not be None!"

            )

            assert len(self.input_layouts) == len(self.desired_input_layouts), (

                "input_layouts and desired_input_layouts should have same length!"

            )

        self.with_kwargs = input_kwarg_layouts is not None

        self.input_kwarg_layouts = input_kwarg_layouts or {}

        self.desired_input_kwarg_layouts = desired_input_kwarg_layouts or {}

        if self.with_kwargs:

            assert len(self.input_kwarg_layouts) == len(

                self.desired_input_kwarg_layouts

            ), (

                "input_kwarg_layouts and desired_input_kwarg_layouts should have same length!"

            )



    def _prepare_input_arg(

        self,

        input: Any,

        mesh: DeviceMesh,

        input_layout: Optional[Placement],

        desired_layout: Optional[Placement],

    ):

        if input_layout is not None:

            if isinstance(input, DTensor):

                                                                        

                                                          

                dt_inp = input

            else:

                assert isinstance(input, torch.Tensor), (

                    "expecting input to be a torch.Tensor!"

                )

                dt_inp = DTensor.from_local(

                    input, mesh, (input_layout,), run_check=False

                )



            if desired_layout is not None and input_layout != desired_layout:

                dt_inp = dt_inp.redistribute(placements=(desired_layout,))



            return dt_inp.to_local() if self.use_local_output else dt_inp

        else:

            return input



    def _prepare_input_fn(self, inputs, device_mesh):

        if self.input_layouts is None:

            return inputs

        prepared_inputs = []

        if not isinstance(inputs, tuple):

            inputs = (inputs,)

        if len(inputs) != len(self.input_layouts):

            raise ValueError("module inputs and input_layouts should have same length!")



        assert self.desired_input_layouts is not None, (

            "desired module inputs should not be None!"

        )

        for inp, input_layout, desired_layout in zip(

            inputs, self.input_layouts, self.desired_input_layouts

        ):

            prepared_inputs.append(

                self._prepare_input_arg(inp, device_mesh, input_layout, desired_layout)

            )

        return tuple(prepared_inputs)



    def _prepare_input_kwarg_fn(self, inputs, kwarg_inputs, device_mesh):

        prepared_arg_inputs = self._prepare_input_fn(inputs, device_mesh)

        prepared_kwarg_inputs = {}

        for kwarg_key in kwarg_inputs.keys():

            kwarg_val = kwarg_inputs[kwarg_key]

            input_layout = self.input_kwarg_layouts.get(kwarg_key)

            desired_input_layout = self.desired_input_kwarg_layouts.get(kwarg_key)



            prepared_kwarg_inputs[kwarg_key] = self._prepare_input_arg(

                kwarg_val, device_mesh, input_layout, desired_input_layout

            )



        return (prepared_arg_inputs, prepared_kwarg_inputs)



    def _apply(self, module: nn.Module, device_mesh: DeviceMesh) -> nn.Module:

        if self.with_kwargs:

            module.register_forward_pre_hook(

                lambda _, inputs, kwargs: self._prepare_input_kwarg_fn(

                    inputs, kwargs, device_mesh

                ),

                with_kwargs=True,

            )                      

        else:

            module.register_forward_pre_hook(

                lambda _, inputs: self._prepare_input_fn(inputs, device_mesh)

            )                                

        return module



    def __repr__(self) -> str:

        tmpstr = self.__class__.__name__ + "("

        tmpstr += f"input_layouts={self.input_layouts}, "

        tmpstr += f"desired_input_layouts={self.desired_input_layouts}, "

        tmpstr += f"input_kwarg_layouts={self.input_kwarg_layouts}, "

        tmpstr += f"desired_input_kwarg_layouts={self.desired_input_kwarg_layouts}, "

        tmpstr += f"use_local_output={self.use_local_output}"

        tmpstr += ")"

        return tmpstr





class PrepareModuleOutput(ParallelStyle):

    



    def __init__(

        self,

        *,

        output_layouts: Union[Placement, tuple[Placement]],

        desired_output_layouts: Union[Placement, tuple[Placement]],

        use_local_output: bool = True,

    ):

        self.output_layouts = (

            (output_layouts,)

            if isinstance(output_layouts, Placement)

            else output_layouts

        )

        self.desired_output_layouts = (

            (desired_output_layouts,)

            if isinstance(desired_output_layouts, Placement)

            else desired_output_layouts

        )

        self.use_local_output = use_local_output

        assert len(self.output_layouts) == len(self.desired_output_layouts), (

            "output_layouts and desired_output_layouts should have same length!"

        )



    def _prepare_out_fn(self, outputs, device_mesh):

        prepared_outputs = []

        if not isinstance(outputs, tuple):

            outputs = (outputs,)

        if len(outputs) != len(self.output_layouts):

            raise ValueError(

                "module outputs and output_layouts should have same length!"

            )

        for out, out_layout, desired_out_layout in zip(

            outputs, self.output_layouts, self.desired_output_layouts

        ):

            if out_layout is not None:

                if isinstance(out, DTensor):

                                                                            

                                                            

                    dt_out = out

                else:

                    dt_out = DTensor.from_local(

                        out, device_mesh, (out_layout,), run_check=False

                    )



                if out_layout != desired_out_layout:

                    dt_out = dt_out.redistribute(placements=(desired_out_layout,))

                prepared_outputs.append(

                    dt_out.to_local() if self.use_local_output else dt_out

                )

            else:

                prepared_outputs.append(out)

        if len(prepared_outputs) == 1:

            return prepared_outputs[0]

        else:

            return tuple(prepared_outputs)



    def _apply(self, module: nn.Module, device_mesh: DeviceMesh) -> nn.Module:

        module.register_forward_hook(

            lambda _, inputs, outputs: self._prepare_out_fn(outputs, device_mesh)

        )                                

        return module



    def __repr__(self) -> str:

        tmpstr = self.__class__.__name__ + "("

        tmpstr += f"output_layouts={self.output_layouts}, "

        tmpstr += f"desired_output_layouts={self.desired_output_layouts}, "

        tmpstr += f"use_local_output={self.use_local_output}"

        tmpstr += ")"

        return tmpstr





class PrepareModuleInputOutput(ParallelStyle):

    



    def __init__(

        self,

        *,

        input_layouts: Optional[Union[Placement, tuple[Optional[Placement]]]] = None,

        desired_input_layouts: Optional[

            Union[Placement, tuple[Optional[Placement]]]

        ] = None,

        input_kwarg_layouts: Optional[dict[str, Placement]] = None,

        desired_input_kwarg_layouts: Optional[dict[str, Placement]] = None,

        use_local_input: bool = False,

        output_layouts: Union[Placement, tuple[Placement]],

        desired_output_layouts: Union[Placement, tuple[Placement]],

        use_local_output: bool = True,

    ):

        self.prepare_module_input = PrepareModuleInput(

            input_layouts=input_layouts,

            desired_input_layouts=desired_input_layouts,

            input_kwarg_layouts=input_kwarg_layouts,

            desired_input_kwarg_layouts=desired_input_kwarg_layouts,

            use_local_output=use_local_input,

        )

        self.prepare_module_output = PrepareModuleOutput(

            output_layouts=output_layouts,

            desired_output_layouts=desired_output_layouts,

            use_local_output=use_local_output,

        )



    def _apply(self, module: nn.Module, device_mesh: DeviceMesh) -> nn.Module:

        self.prepare_module_input._apply(module, device_mesh)

        self.prepare_module_output._apply(module, device_mesh)



        return module



    def __repr__(self) -> str:

        tmpstr = self.__class__.__name__ + "("

        tmpstr += f"input_layouts={self.prepare_module_input.input_layouts}, "

        tmpstr += (

            f"desired_input_layouts={self.prepare_module_input.desired_input_layouts}, "

        )

        tmpstr += (

            f"input_kwarg_layouts={self.prepare_module_input.input_kwarg_layouts}, "

        )

        tmpstr += f"desired_input_kwarg_layouts={self.prepare_module_input.desired_input_kwarg_layouts}, "

        tmpstr += f"use_local_input={self.prepare_module_input.use_local_output}, "

        tmpstr += f"output_layouts={self.prepare_module_output.output_layouts}, "

        tmpstr += f"desired_output_layouts={self.prepare_module_output.desired_output_layouts}, "

        tmpstr += f"use_local_output={self.prepare_module_output.use_local_output}"

        tmpstr += ")"

        return tmpstr

