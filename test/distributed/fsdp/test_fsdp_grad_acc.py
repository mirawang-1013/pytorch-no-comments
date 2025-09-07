                                   



import contextlib

import itertools

import sys

from dataclasses import dataclass

from typing import Any, Optional



import torch

from torch import distributed as dist

from torch.distributed.fsdp import CPUOffload, FullyShardedDataParallel as FSDP

from torch.distributed.fsdp.fully_sharded_data_parallel import (

    BackwardPrefetch,

    ShardingStrategy,

)

from torch.testing._internal.common_distributed import skip_if_lt_x_gpu

from torch.testing._internal.common_fsdp import (

    DEVICEInitMode,

    FSDPInitMode,

    FSDPTest,

    TransformerWithSharedParams,

)

from torch.testing._internal.common_utils import (

    instantiate_parametrized_tests,

    parametrize,

    run_tests,

    TEST_WITH_DEV_DBG_ASAN,

)





if not dist.is_available():

    print("Distributed not available, skipping tests", file=sys.stderr)

    sys.exit(0)



if TEST_WITH_DEV_DBG_ASAN:

    print(

        "Skip dev-asan as torch + multiprocessing spawn have known issues",

        file=sys.stderr,

    )

    sys.exit(0)





@dataclass

class _GradAccConfig:

    



    use_no_sync: bool

    num_iters: int



    def __repr__(self) -> str:

                                                                             

                                  

        return f"(use_no_sync={self.use_no_sync},num_iters={self.num_iters})"





@dataclass

class _GradAccConfigs:

    



    configs: list[_GradAccConfig]



    def __repr__(self) -> str:

                                                                             

                                  

        return "[" + ",".join(config.__repr__() for config in self.configs) + "]"





class TestGradAcc(FSDPTest):

    



    @property

    def world_size(self) -> int:

        return 2



    def _test_grad_acc(

        self,

        batch_dim: int,

        configs: list[_GradAccConfig],

        cpu_offload: CPUOffload,

        backward_prefetch: Optional[BackwardPrefetch],

        sharding_strategy: ShardingStrategy,

        use_orig_params: bool,

    ):

        

                                                 

        fsdp_kwargs = {

            "cpu_offload": cpu_offload,

            "backward_prefetch": backward_prefetch,

            "sharding_strategy": sharding_strategy,

            "use_orig_params": use_orig_params,

        }

        fsdp_model: FSDP = TransformerWithSharedParams.init(

            self.process_group,

            FSDPInitMode.RECURSIVE,

            DEVICEInitMode.DEVICE_BEFORE,

            fsdp_kwargs,

            deterministic=True,

            add_bn=False,                                                      

        )

        device = torch.device("cuda")

        optim = torch.optim.SGD(

            fsdp_model.parameters(),

            lr=0.01,

            momentum=0.9,

        )



                                                                         

                      

        def permute_tensor(x: torch.Tensor):

            return x.view(-1)[torch.randperm(x.numel())].view_as(x)



        batch: tuple[torch.Tensor, ...] = fsdp_model.module.get_input(device)

        batches: list[tuple[torch.Tensor, ...]] = [batch]

        num_iters_to_acc = sum(config.num_iters for config in configs)

        for _ in range(num_iters_to_acc - 1):

            batches.append(tuple(permute_tensor(t) for t in batch))

        for batch1, batch2 in itertools.combinations(batches, r=2):

            for t1, t2 in zip(batch1, batch2):

                assert not torch.all(t1 == t2), (

                    "Check the test to make sure that batches are distinct"

                )



                                                                 

        concat_batch: tuple[torch.Tensor, ...] = tuple(

            torch.cat(ts, dim=batch_dim) for ts in zip(*batches)

        )



                                                                    

        fsdp_model.zero_grad()

        output = fsdp_model(*concat_batch)

        ref_loss = fsdp_model.module.get_loss(concat_batch, output)

        ref_loss.backward()

        ref_grads = [

            p.grad.detach().clone()

            for p in fsdp_model.parameters()

            if p.grad is not None

        ]



                                              

        fsdp_model.zero_grad()

        losses = []

        batch_idx = 0

        for config in configs:

            sync_context = (

                fsdp_model.no_sync() if config.use_no_sync else contextlib.nullcontext()

            )

            with sync_context:

                for _ in range(config.num_iters):

                    if batch_idx == num_iters_to_acc - 1:

                        break                                     

                    batch = batches[batch_idx]

                    batch_idx += 1

                    output = fsdp_model(*batch)

                    loss = fsdp_model.module.get_loss(batch, output)

                    loss.backward()

                    losses.append(loss)

        output = fsdp_model(*batches[-1])

        loss = fsdp_model.module.get_loss(batches[-1], output)

        loss.backward()

        losses.append(loss)

        acc_loss = sum(losses)

        acc_grads = [

            p.grad.detach().clone()

            for p in fsdp_model.parameters()

            if p.grad is not None

        ]



                                          

        torch.testing.assert_close(ref_loss, acc_loss)

        self.assertEqual(len(ref_grads), len(acc_grads))

        for ref_grad, acc_grad in zip(ref_grads, acc_grads):

            self.assertEqual(ref_grad.device, acc_grad.device)

            self.assertEqual(ref_grad.size(), acc_grad.size())

            self.assertEqual(ref_grad.dtype, acc_grad.dtype)

            torch.testing.assert_close(ref_grad, acc_grad)



                                                      

        optim.step()



    def _get_subtest_config(self) -> dict[str, list[Any]]:

        

        return {

            "backward_prefetch": [

                None,

                BackwardPrefetch.BACKWARD_PRE,

                BackwardPrefetch.BACKWARD_POST,

            ],

            "sharding_strategy": [

                ShardingStrategy.FULL_SHARD,

                ShardingStrategy.SHARD_GRAD_OP,

                ShardingStrategy.NO_SHARD,

            ],

        }



    @skip_if_lt_x_gpu(2)

    @parametrize(

        "configs",

        [

            _GradAccConfigs(

                [

                    _GradAccConfig(use_no_sync=True, num_iters=3),

                    _GradAccConfig(use_no_sync=False, num_iters=3),

                    _GradAccConfig(use_no_sync=True, num_iters=3),

                ]

            ),

            _GradAccConfigs(

                [

                    _GradAccConfig(use_no_sync=False, num_iters=3),

                    _GradAccConfig(use_no_sync=True, num_iters=3),

                    _GradAccConfig(use_no_sync=False, num_iters=3),

                ]

            ),

        ],

    )

    @parametrize("use_orig_params", [False, True])

    def test_grad_acc(

        self,

        configs: _GradAccConfigs,

        use_orig_params: bool,

    ):

        

        subtest_config = self._get_subtest_config()

        subtest_config["cpu_offload"] = [CPUOffload(offload_params=False)]

        self.run_subtests(

            subtest_config,

            self._test_grad_acc,

            batch_dim=1,

            configs=configs.configs,

            use_orig_params=use_orig_params,

        )



    @skip_if_lt_x_gpu(2)

    @parametrize("use_orig_params", [False, True])

    def test_grad_acc_cpu_offload(

        self,

        use_orig_params: bool,

    ):

        

                                                                             

                                  

        configs = _GradAccConfigs([_GradAccConfig(use_no_sync=True, num_iters=3)])

        subtest_config = self._get_subtest_config()

        subtest_config["cpu_offload"] = [CPUOffload(offload_params=True)]

        self.run_subtests(

            subtest_config,

            self._test_grad_acc,

            batch_dim=1,

            configs=configs.configs,

            use_orig_params=use_orig_params,

        )





instantiate_parametrized_tests(TestGradAcc)



if __name__ == "__main__":

    run_tests()

