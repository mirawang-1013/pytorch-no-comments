



import argparse

import os

from typing import Callable, Union



import torch

import torch.nn as nn

from torch.distributed.tensor import DeviceMesh

from torch.distributed.tensor.debug import CommDebugMode

from torch.distributed.tensor.parallel import (

    ColwiseParallel,

    parallelize_module,

    RowwiseParallel,

)

from torch.testing._internal.distributed._tensor.common_dtensor import (

    MLPModule,

    MLPStacked,

    ModelArgs,

    NUM_DEVICES,

    Transformer,

)

from torch.utils.checkpoint import checkpoint





def get_device_type() -> str:

    device_type = "cpu"

    if torch.accelerator.device_count() >= 4:

        device_type = getattr(torch.accelerator.current_accelerator(), "type", "cpu")

    return device_type





c10d_functional = torch.ops.c10d_functional



aten = torch.ops.aten

supported_ops = [aten.view.default, aten._to_copy.default]





class CommDebugModeExample:

    



    def __init__(self, world_size: int, rank: int) -> None:

        self.world_size = world_size

        self.rank = rank

        self.device_type = get_device_type()



    def _MLP_model_setup(

        self, model_type: type, parallelize_plan: Union[None, dict] = None

    ) -> tuple[nn.Module, torch.Tensor]:

        



        if parallelize_plan is None:

            parallelize_plan = {

                "net1": ColwiseParallel(),

                "net2": RowwiseParallel(),

            }



        device_mesh = DeviceMesh(

            self.device_type,

            torch.arange(0, NUM_DEVICES),

        )



        inp_size = [8, 10]

        inp = torch.rand(*inp_size, device=self.device_type)



        model = model_type(self.device_type)

        model = parallelize_module(model, device_mesh, parallelize_plan)

        return model, inp



    def _transformer_model_setup(

        self, is_seq_parallel: bool = False

    ) -> tuple[nn.Module, torch.Tensor]:

        

        device_mesh = DeviceMesh(

            self.device_type,

            torch.arange(0, NUM_DEVICES),

        )



        model_args = ModelArgs()

        model = Transformer(model_args).to(device=self.device_type)

        model = Transformer.parallelize(model, device_mesh, is_seq_parallel)

        inp_size = [8, 8]



        inp = torch.randint(model_args.vocab_size, inp_size, device=self.device_type)



        return model, inp



    def example_MLP_distributed_sharding_display(self) -> None:

        



        torch.manual_seed(0)

        model, inp = self._MLP_model_setup(model_type=MLPModule)



        comm_mode = CommDebugMode()



        with comm_mode:

            output_tp = model(inp)

            output_tp.sum().backward()



        print(comm_mode.get_sharding_info())



    def example_MLPStacked_distributed_sharding_display(self) -> None:

        



        torch.manual_seed(0)



        parallelize_plan = {

            "MLPStacked.layers.0.net1": ColwiseParallel(),

            "MLPStacked.layers.0.net2": RowwiseParallel(),

            "MLPStacked.layers.1.net1": ColwiseParallel(),

            "MLPStacked.layers.1.net2": RowwiseParallel(),

        }



        model, inp = self._MLP_model_setup(

            model_type=MLPStacked, parallelize_plan=parallelize_plan

        )



        comm_mode = CommDebugMode()



        with comm_mode:

            output_tp = model(inp)

            output_tp.sum().backward()



        print(comm_mode.get_sharding_info())



    def example_MLP_module_tracing(self) -> None:

        



        torch.manual_seed(0)



        model, inp = self._MLP_model_setup(model_type=MLPModule)



        comm_mode = CommDebugMode()



        with comm_mode:

            output_tp = model(inp)

            output_tp.sum().backward()



                                                               

        print(comm_mode.generate_comm_debug_tracing_table(noise_level=0))

        comm_mode.log_comm_debug_tracing_table_to_file(noise_level=0)



    def example_transformer_module_tracing(self) -> None:

        



        torch.manual_seed(0)



        model, inp = self._transformer_model_setup()



        comm_mode = CommDebugMode()

        with comm_mode:

            model(inp)



                                                               

        print(comm_mode.generate_comm_debug_tracing_table(noise_level=0))

        comm_mode.log_comm_debug_tracing_table_to_file(noise_level=0)



    def example_MLP_operation_tracing(self) -> None:

        

        torch.manual_seed(0)



        model, inp = self._MLP_model_setup(model_type=MLPModule)



        comm_mode = CommDebugMode()



        with comm_mode:

            output_tp = model(inp)

            output_tp.sum().backward()



                                                                  

        print(comm_mode.generate_comm_debug_tracing_table(noise_level=3))

        comm_mode.log_comm_debug_tracing_table_to_file(noise_level=3)



    def example_transformer_operation_tracing(

        self, is_seq_parallel: bool = False

    ) -> None:

        



        torch.manual_seed(0)



        model, inp = self._transformer_model_setup()



        comm_mode = CommDebugMode()

        with comm_mode:

            model(inp)



                                                                  

        print(comm_mode.generate_comm_debug_tracing_table(noise_level=2))

        comm_mode.log_comm_debug_tracing_table_to_file(

            noise_level=1, file_name="transformer_operation_log.txt"

        )



    def example_MLP_json_dump(self) -> None:

        

        torch.manual_seed(0)



        model, inp = self._MLP_model_setup(model_type=MLPModule)



        comm_mode = CommDebugMode()

        with comm_mode:

            output_tp = model(inp)

            output_tp.sum().backward()



        comm_mode.generate_json_dump()



    def example_transformer_json_dump(self, is_seq_parallel: bool = False) -> None:

        



        torch.manual_seed(0)



        model, inp = self._transformer_model_setup()



        comm_mode = CommDebugMode()

        with comm_mode:

            model(inp)



        comm_mode.generate_json_dump(file_name="transformer_log.json", noise_level=1)

        comm_mode.generate_json_dump(file_name="transformer_log_2.json", noise_level=2)



    def example_activation_checkpointing(self) -> None:

        



        class Foo(torch.nn.Module):

            def __init__(self, n_layers: int, dim: int, use_ac: bool = False):

                super().__init__()

                self.linears = torch.nn.ModuleList()

                self.use_ac = use_ac

                for _ in range(n_layers):

                    self.linears.append(torch.nn.Linear(dim, dim))



            def forward(self, x: torch.Tensor) -> torch.Tensor:

                for i, block in enumerate(self.linears):

                    if i >= 1 and self.use_ac:

                        x = checkpoint(

                            block, x, preserve_rng_state=True, use_reentrant=False

                        )

                    else:

                        x = block(x)

                    assert x is not None

                    x = torch.nn.functional.relu(x)

                return x



        bsz = 2

        dim = 8

        n_layers = 2



        model = Foo(n_layers, dim, True)

        x = torch.randn(bsz, dim)



        comm_mode = CommDebugMode()

        with comm_mode:

            model(x).sum().backward()



        print(comm_mode.generate_comm_debug_tracing_table(noise_level=2))

        comm_mode.log_comm_debug_tracing_table_to_file(noise_level=2)

        comm_mode.generate_json_dump(noise_level=2)





def run_example(world_size: int, rank: int, example_name: str) -> None:

                     

                                                  

    instantiated_example = CommDebugModeExample(world_size, rank)

                                                  

    name_to_example_code: dict[str, Callable[[], None]] = {

        "MLP_distributed_sharding_display": instantiated_example.example_MLP_distributed_sharding_display,

        "MLPStacked_distributed_sharding_display": instantiated_example.example_MLPStacked_distributed_sharding_display,

        "MLP_module_tracing": instantiated_example.example_MLP_module_tracing,

        "transformer_module_tracing": instantiated_example.example_transformer_module_tracing,

        "MLP_operation_tracing": instantiated_example.example_MLP_operation_tracing,

        "transformer_operation_tracing": instantiated_example.example_transformer_operation_tracing,

        "MLP_json_dump": instantiated_example.example_MLP_json_dump,

        "transformer_json_dump": instantiated_example.example_transformer_json_dump,

        "activation_checkpointing": instantiated_example.example_activation_checkpointing,

    }



    name_to_example_code[example_name]()





if __name__ == "__main__":

                                                                                   

    rank = int(os.environ["RANK"])

    world_size = int(os.environ["WORLD_SIZE"])

    assert world_size == 4                                   



    parser = argparse.ArgumentParser(

        description="comm_mode_feature examples",

        formatter_class=argparse.RawTextHelpFormatter,

    )

    example_prompt = (

        "choose one comm_mode_feature example from below:\n"

        "\t1. MLP_distributed_sharding_display\n"

        "\t2. MLPStacked_distributed_sharding_display\n"

        "\t3. MLP_module_tracing\n"

        "\t4. transformer_module_tracing\n"

        "\t5. MLP_operation_tracing\n"

        "\t6. transformer_operation_tracing\n"

        "\t7. MLP_json_dump\n"

        "\t8. transformer_json_dump\n"

        "\t9. activation_checkpointing\n"

        "e.g. you want to try the MLPModule sharding display example, please input 'MLP_distributed_sharding_display'\n"

    )

    parser.add_argument("-e", "--example", help=example_prompt, required=True)

    example = parser.parse_args().example



    run_example(world_size, rank, example)

