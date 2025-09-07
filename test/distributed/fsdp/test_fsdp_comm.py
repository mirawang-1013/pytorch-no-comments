                                   

import sys

from contextlib import nullcontext

from enum import auto, Enum

from typing import Optional

from unittest.mock import patch



import torch

import torch.nn as nn

import torch.nn.functional as F

from torch import distributed as dist

from torch._utils import _get_device_module

from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from torch.distributed.fsdp.fully_sharded_data_parallel import ShardingStrategy

from torch.distributed.fsdp.wrap import ModuleWrapPolicy

from torch.nn.parallel.distributed import DistributedDataParallel as DDP

from torch.testing._internal.common_device_type import instantiate_device_type_tests

from torch.testing._internal.common_distributed import skip_if_lt_x_gpu

from torch.testing._internal.common_fsdp import (

    DEVICEInitMode,

    FSDPInitMode,

    FSDPTest,

    get_devtype,

    MLP,

    NestedWrappedModule,

    TransformerWithSharedParams,

)

from torch.testing._internal.common_utils import (

    parametrize,

    run_tests,

    TEST_WITH_DEV_DBG_ASAN,

)





device_type = torch.device(get_devtype())



if not dist.is_available():

    print("Distributed not available, skipping tests", file=sys.stderr)

    sys.exit(0)

if TEST_WITH_DEV_DBG_ASAN:

    print(

        "Skip dev-asan as torch + multiprocessing spawn have known issues",

        file=sys.stderr,

    )

    sys.exit(0)





class PassType(Enum):

    __order__ = "FWD BWD"

    FWD = auto()

    BWD = auto()





class TestCommunication(FSDPTest):

    



    def _init_model(

        self,

        device,

        nested_model: bool,

        sharding_strategy: ShardingStrategy,

    ):

        fsdp_kwargs = {

            "sharding_strategy": sharding_strategy,

            "device_id": device_type.type,

        }

        if nested_model:

            model = NestedWrappedModule.init(

                self.process_group,

                FSDPInitMode.RECURSIVE,

                DEVICEInitMode.DEVICE_AFTER,

                fsdp_kwargs,

            )

            fsdp_model: FSDP = FSDP(

                model,

                self.process_group,

                **fsdp_kwargs,

            )

        else:

            fsdp_model: FSDP = TransformerWithSharedParams.init(

                self.process_group,

                FSDPInitMode.RECURSIVE,

                DEVICEInitMode.DEVICE_BEFORE,

                fsdp_kwargs,

            )

        return fsdp_model



    def _run_iter(self, fsdp_model, batch, use_no_sync: bool):

        

        context = fsdp_model.no_sync() if use_no_sync else nullcontext()

        with context:

            output = fsdp_model(*batch)

            loss = fsdp_model.module.get_loss(batch, output)

            loss.backward()



    def _get_ref_num_reduce_scatters(

        self,

        num_fsdp: int,

        in_no_sync: bool,

    ) -> int:

        

        return num_fsdp if not in_no_sync else 0



    def _get_ref_num_all_gathers(

        self,

        num_fsdp: int,

        sharding_strategy: Optional[ShardingStrategy],

        is_first_iter: bool,

        is_last_iter_no_sync: bool,

    ) -> int:

        

        return sum(

            self._get_ref_num_all_gathers_in_pass(

                num_fsdp,

                sharding_strategy,

                pass_type,

                is_first_iter,

                is_last_iter_no_sync,

            )

            for pass_type in PassType

        )



    def _get_ref_num_all_gathers_in_pass(

        self,

        num_fsdp: int,

        sharding_strategy: Optional[ShardingStrategy],

        pass_type: PassType,

        is_first_iter: bool,

        is_last_iter_no_sync: bool,

    ):

        

        if sharding_strategy is None:

            sharding_strategy = ShardingStrategy.FULL_SHARD           

                       

        if (

            pass_type == PassType.FWD

            and sharding_strategy == ShardingStrategy.SHARD_GRAD_OP

            and is_last_iter_no_sync

        ):

                                                                 

                                                                

            num_all_gathers = 0

        elif pass_type == PassType.FWD:

                                                                          

                          

            num_all_gathers = num_fsdp

                        

        elif (

            pass_type == PassType.BWD

            and sharding_strategy == ShardingStrategy.FULL_SHARD

        ):

                                                                      

                          

            num_all_gathers = num_fsdp - 1

        elif (

            pass_type == PassType.BWD

            and sharding_strategy == ShardingStrategy.SHARD_GRAD_OP

        ):

                                                                       

                          

            num_all_gathers = 0

        else:

            assert 0, (

                f"Unsupported: add a branch for pass_type={pass_type} "

                f"is_first_iter={is_first_iter} "

                f"is_last_iter_no_sync={is_last_iter_no_sync} "

                f"sharding_strategy={sharding_strategy}"

            )

        if is_first_iter and pass_type == PassType.FWD:

                                                                              

                                                                             

                              

            num_all_gathers *= 3

        return num_all_gathers



    def _print_ref_num_all_gathers_in_pass(

        self,

        num_fsdp: int,

        sharding_strategy: ShardingStrategy,

        pass_type: PassType,

        is_first_iter: bool,

        is_last_iter_no_sync: bool,

    ):

        

        if self.rank != 0:

            return                          

        num_all_gathers = self._get_ref_num_all_gathers_in_pass(

            num_fsdp,

            sharding_strategy,

            pass_type,

            is_first_iter,

            is_last_iter_no_sync,

        )

        print(

            f"Pass: {pass_type}\n"

            f"Is First Iteration: {is_first_iter}\n"

            f"Sharding Strategy: {sharding_strategy}\n"

            f"Last iteration in `no_sync()`: {is_last_iter_no_sync}\n"

            f"Number of all-gathers: {num_all_gathers}"

        )



    @skip_if_lt_x_gpu(2)

    @parametrize("nested_model", [False, True])

    @parametrize("use_no_sync", [False, True])

    @parametrize("sharding_strategy", [ShardingStrategy.SHARD_GRAD_OP, None])

    def test_communication(

        self,

        device,

        nested_model: bool,

        use_no_sync: bool,

        sharding_strategy: Optional[ShardingStrategy],

    ):

        

                                         

        dist.set_debug_level(dist.DebugLevel.DETAIL)

                                         

        fsdp_model = self._init_model(device_type, nested_model, sharding_strategy)

        batch = fsdp_model.module.get_input(device_type)

                                                                             

                                                             

        num_fsdp = sum(

            (isinstance(m, FSDP) and len(m.params) > 0) for m in fsdp_model.modules()

        )

                                                                     

                                                                             

                                                                        

                             

        num_iters = 3

        with (

            patch("torch.distributed.all_gather_into_tensor") as mock_all_gather,

            patch("torch.distributed.reduce_scatter_tensor") as mock_reduce_scatter,

        ):



            def reset_mocks():

                mock_all_gather.reset_mock()

                mock_reduce_scatter.reset_mock()



                                                                 

            if use_no_sync:

                for i in range(num_iters):

                    reset_mocks()

                    self._run_iter(fsdp_model, batch, use_no_sync=True)

                    num_all_gathers = mock_all_gather.call_count

                    num_reduce_scatters = mock_reduce_scatter.call_count

                    ref_num_all_gathers = self._get_ref_num_all_gathers(

                        num_fsdp,

                        sharding_strategy,

                        is_first_iter=i == 0,

                        is_last_iter_no_sync=i > 0,

                    )

                    ref_num_reduce_scatters = self._get_ref_num_reduce_scatters(

                        num_fsdp,

                        in_no_sync=True,

                    )

                    self.assertEqual(num_all_gathers, ref_num_all_gathers)

                    self.assertEqual(num_reduce_scatters, ref_num_reduce_scatters)

                                                                              

            for i in range(num_iters):

                reset_mocks()

                self._run_iter(fsdp_model, batch, use_no_sync=False)

                num_all_gathers = mock_all_gather.call_count

                num_reduce_scatters = mock_reduce_scatter.call_count

                ref_num_all_gathers = self._get_ref_num_all_gathers(

                    num_fsdp,

                    sharding_strategy,

                    is_first_iter=not use_no_sync and i == 0,

                    is_last_iter_no_sync=use_no_sync and i == 0,

                )

                ref_num_reduce_scatters = self._get_ref_num_reduce_scatters(

                    num_fsdp,

                    in_no_sync=False,

                )

                self.assertEqual(num_all_gathers, ref_num_all_gathers)

                self.assertEqual(num_reduce_scatters, ref_num_reduce_scatters)





class TestExplicitUnshard(FSDPTest):

    @property

    def world_size(self) -> int:

        return min(_get_device_module(self.device_type).device_count(), 2)



    @skip_if_lt_x_gpu(2)

    @parametrize("use_orig_params", [False, True])

    def test_unshard_async(self, device, use_orig_params: bool):

        class ReduceModule(nn.Module):

            def __init__(self, dim: int, group: dist.ProcessGroup):

                super().__init__()

                self.group = group

                self.weight = nn.Parameter(torch.randn(dim, dim))



            def forward(self, x: torch.Tensor):

                y = F.relu(x @ self.weight)

                                                                             

                                          

                work = dist.all_reduce(y, group=self.group, async_op=True)

                return y, work



        class MLPs(nn.Module):

            def __init__(self, dim: int):

                super().__init__()

                self.mlp1 = MLP(dim)

                self.mlp2 = MLP(dim)

                self.mlp3 = MLP(dim)



            def forward(self, ys: list[torch.Tensor], works: list[dist.Work]):

                (y1, y2, y3), (work1, work2, work3) = ys, works

                work1.wait()

                z1 = self.mlp1(y1)

                work2.wait()

                z2 = self.mlp2(y2)

                work3.wait()

                z3 = self.mlp3(y3)

                return z1 + z2 + z3



        class ReduceModel(nn.Module):

            def __init__(self, dim: int, group: dist.ProcessGroup):

                super().__init__()

                self.reduce_module1 = ReduceModule(dim, group)

                self.reduce_module2 = ReduceModule(dim, group)

                self.reduce_module3 = ReduceModule(dim, group)

                self.mlps = MLPs(dim)



            def forward(self, x: torch.Tensor):

                y1, work1 = self.reduce_module1(x)

                if isinstance(self.mlps.mlp1, FSDP):

                    self.mlps.mlp1._unshard(async_op=True)

                y2, work2 = self.reduce_module2(x)

                if isinstance(self.mlps.mlp2, FSDP):

                    self.mlps.mlp2._unshard(async_op=True)

                y3, work3 = self.reduce_module3(x)

                if isinstance(self.mlps.mlp3, FSDP):

                    self.mlps.mlp3._unshard(async_op=True)

                return self.mlps([y1, y2, y3], [work1, work2, work3])



        group = self.process_group

        batch_size, dim = 2, 8

        torch.manual_seed(42)

        ref_model = DDP(ReduceModel(dim, group).to(device_type), device_ids=[self.rank])

        ref_optim = torch.optim.Adam(ref_model.parameters(), lr=1e-2)

        torch.manual_seed(42)

        model = ReduceModel(dim, group)

        model.mlps = FSDP(

            model.mlps,

            sharding_strategy=ShardingStrategy.SHARD_GRAD_OP,

            auto_wrap_policy=ModuleWrapPolicy((MLP,)),

            device_id=device_type.type,

            use_orig_params=use_orig_params,

        )

        model.mlps.check_is_root()

        mlp_params = set(model.mlps.parameters())

        mlp_param_names = {n for n, p in model.named_parameters() if p in mlp_params}

        DDP._set_params_and_buffers_to_ignore_for_model(model, mlp_param_names)

        model = DDP(model.to(device_type), device_ids=[self.rank])

        optim = torch.optim.Adam(model.parameters(), lr=1e-2)

        torch.manual_seed(42 + self.rank + 1)

        inp = torch.randn((batch_size, dim), device=device_type)

        for _ in range(10):

            losses: list[torch.Tensor] = []

            for _model, _optim in ((ref_model, ref_optim), (model, optim)):

                losses.append(_model(inp).sum())

                losses[-1].backward()

                _optim.step()

                _optim.zero_grad()

            self.assertEqual(losses[0], losses[1])

            model.module.mlps._wait_unshard_streams_on_current_stream()





devices = ("cuda", "hpu", "xpu")

instantiate_device_type_tests(

    TestCommunication, globals(), only_for=devices, allow_xpu=True

)

instantiate_device_type_tests(

    TestExplicitUnshard, globals(), only_for=devices, allow_xpu=True

)

if __name__ == "__main__":

    run_tests()

