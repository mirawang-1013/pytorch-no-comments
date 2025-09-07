                                   



import bisect

import sys

from copy import deepcopy

from enum import auto, Enum

from typing import Any, Callable, Optional



import torch

import torch.nn as nn

from torch import distributed as dist

from torch.distributed._shard.sharded_tensor import ShardedTensor

from torch.distributed._state_dict_utils import _gather_state_dict

from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (

    _CHECKPOINT_WRAPPED_MODULE,

    apply_activation_checkpointing,

)

from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from torch.distributed.fsdp.api import ShardingStrategy

from torch.distributed.fsdp.fully_sharded_data_parallel import (

    FullOptimStateDictConfig,

    FullStateDictConfig,

    OptimStateKeyType,

    ShardedOptimStateDictConfig,

    ShardedStateDictConfig,

    StateDictSettings,

    StateDictType,

)

from torch.distributed.optim import _NamedOptimizer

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

    skipIfRocm,

    TEST_WITH_DEV_DBG_ASAN,

)





STATE_DICT_TYPES = [StateDictType.FULL_STATE_DICT, StateDictType.SHARDED_STATE_DICT]



if not dist.is_available():

    print("Distributed not available, skipping tests", file=sys.stderr)

    sys.exit(0)



if TEST_WITH_DEV_DBG_ASAN:

    print(

        "Skip dev-asan as torch + multiprocessing spawn have known issues",

        file=sys.stderr,

    )

    sys.exit(0)





class _OSDCommMethod(Enum):

    



    BROADCAST_OBJECT_LIST = auto()

    SCATTER_FULL_OSD = auto()

    FLATTEN_SHARDED_OSD = auto()

    OPTIM_STATE_DICT = auto()





class _ModelClass(Enum):

    



    NESTED = auto()

    TRANSFORMER = auto()





class Bias(torch.nn.Module):

    



    def __init__(self, dim: int) -> None:

        super().__init__()

        assert dim > 0

        torch.manual_seed(0)

        self.bias = torch.nn.Parameter(torch.randn((dim,)))



    def forward(self, x):

        return x + self.bias





class BlockA(torch.nn.Module):

    



    def __init__(self, in_dim: int, out_dim: int) -> None:

        super().__init__()

        assert all(v > 0 for v in (in_dim, out_dim))

        torch.manual_seed(0)

        self.bias_module0 = Bias(out_dim)

        self.weight = torch.nn.Parameter(torch.randn((in_dim, out_dim)))

        self.bias_module1 = Bias(out_dim)

        self.relu = torch.nn.ReLU()



    def forward(self, x):

        x = x @ self.weight

        x = self.bias_module0(x)

        x = self.relu(x)                                          

        x = self.bias_module1(x)

        return x





class BlockB(torch.nn.Module):

    



    def __init__(self, in_dim: int, out_dim: int) -> None:

        super().__init__()

        assert all(v > 0 for v in (in_dim, out_dim))

        torch.manual_seed(0)

        self.weight = torch.nn.Parameter(torch.randn((in_dim, out_dim)))

        self.bias_module0 = Bias(out_dim)

        self.bias_module1 = Bias(out_dim)

        self.relu = torch.nn.ReLU()



    def forward(self, x):

        x = x @ self.weight

        x = self.bias_module0(x)

        x = self.relu(x)                                          

        x = self.bias_module1(x)

        return x





class NestedModel(torch.nn.Module):

    def __init__(self) -> None:

        super().__init__()

        self.block0 = BlockB(5, 3)

        self.block1 = BlockB(3, 7)

        self.bias = torch.nn.Parameter(torch.randn((5,)))

        self.block2 = torch.nn.Sequential(

            BlockA(7, 9),

            BlockA(9, 9),

            BlockB(9, 5),

        )

        self.relu = torch.nn.ReLU()



    def forward(self, x) -> torch.Tensor:

        x = self.relu(self.block0(x))

        x = self.relu(self.block1(x))

        x = self.relu(self.block2(x))

        x = x + self.bias

        return x



    def get_input(self, device):

        BATCH_SIZE = 8

        return (torch.randn((BATCH_SIZE, 5)).to(device),)



    def get_loss(self, inp, output):

        return output.sum()



    def run_backward(self, loss):

        loss.backward()



    @staticmethod

    def wrap(

        model: torch.nn.Module,

        group: Optional[dist.ProcessGroup] = None,

        ignore_modules: bool = False,

        fsdp_kwargs: Optional[dict[str, Any]] = None,

    ) -> torch.nn.Module:

        if fsdp_kwargs is None:

            fsdp_kwargs = {}

                                                                             

        model.block1.bias_module0 = FSDP(

            model.block1.bias_module0,

            process_group=group,

            **fsdp_kwargs,

        )

        model.block1 = FSDP(model.block1, process_group=group, **fsdp_kwargs)

                                                                            

        model.block2[1].bias_module0 = FSDP(

            model.block2[1].bias_module0,

            process_group=group,

            **fsdp_kwargs,

        )

        model.block2[1].bias_module1 = FSDP(

            model.block2[1].bias_module1,

            process_group=group,

            **fsdp_kwargs,

        )

        model.block2[1] = FSDP(model.block2[1], process_group=group, **fsdp_kwargs)

                                                     

        ignored_modules = [model.block2[2].bias_module0] if ignore_modules else None

        model.block2[2] = FSDP(

            model.block2[2],

            process_group=group,

            ignored_modules=ignored_modules,

            **fsdp_kwargs,

        )

        return model



    @staticmethod

    def wrap_alt(

        model: torch.nn.Module,

        group: Optional[dist.ProcessGroup] = None,

        fsdp_kwargs: Optional[dict[str, Any]] = None,

    ) -> torch.nn.Module:

        if fsdp_kwargs is None:

            fsdp_kwargs = {}

        model.block0.bias_module0 = FSDP(

            model.block0.bias_module0,

            process_group=group,

            **fsdp_kwargs,

        )

        model.block0 = FSDP(model.block0, process_group=group, **fsdp_kwargs)

        return model



    @staticmethod

    def wrap_with_unmanaged_params(

        model,

        add_to_fsdp_module: bool,

        group=None,

    ) -> tuple[torch.nn.Module, list[torch.nn.Parameter]]:

        

        device = next(model.parameters()).device

        unmanaged_param = torch.nn.Parameter(torch.randn(5, 5, device=device))

                                                                           

                                                                               

        register_module = model.block2[2] if add_to_fsdp_module else model

        register_module.register_parameter(

            "unmanaged_param",

            unmanaged_param,

        )

                                                                              

                                         

        return NestedModel.wrap(model, group), [unmanaged_param]



    @staticmethod

    def add_unmanaged_param_entry(osd, unmanaged_param, step) -> None:

        

                                                                     

                                                                               

                                     

                                                          

        unmanaged_param_id = -1

        param_ids = osd["param_groups"][0]["params"]

        for i in range(1, len(param_ids)):

            diff = param_ids[i] - param_ids[i - 1]

            if diff != 1:

                assert diff > 1, f"Invalid IDs: {param_ids[i - 1]} {param_ids[i]}"

                unmanaged_param_id = param_ids[i - 1] + 1

                break

        if unmanaged_param_id == -1:

            unmanaged_param_id = len(param_ids)                   

        assert unmanaged_param_id >= 0, "One parameter ID should be skipped"

                                                       

        state_device = next(iter(next(iter(osd["state"].values())).values())).device

        osd["state"][unmanaged_param_id] = {

            "step": torch.tensor(float(step), device=state_device),

            "exp_avg": torch.randn(unmanaged_param.shape, device=state_device),

            "exp_avg_sq": torch.randn(unmanaged_param.shape, device=state_device),

        }

                                                         

        bisect.insort(osd["param_groups"][0]["params"], unmanaged_param_id)



                                                                          

                                                                          

    def param_group0(self) -> list[torch.nn.Parameter]:

                                                                            

                                             

        return list(self.block1.parameters())



    def param_group1(self) -> list[torch.nn.Parameter]:

                                                                            

                                                                  

        return list(self.block2.parameters()) + list(self.block0.parameters())





                                                                             

                                        

class TestDummyModel(torch.nn.Module):

    def __init__(self, no_grad: bool = False):

        super().__init__()

        torch.manual_seed(0)

        self.net1 = nn.Sequential(nn.Linear(8, 16), nn.ReLU())

        self.net1[0].weight.requires_grad = not no_grad

        self.net1[0].bias.requires_grad = not no_grad

        self.net2 = nn.Sequential(nn.Linear(16, 32), nn.ReLU())

        self.net3 = nn.Linear(32, 64)

        self.net4 = nn.Sequential(nn.ReLU(), nn.Linear(64, 8))



    def forward(self, x):

        return self.net4(self.net3(self.net2(self.net1(x))))



    def get_input(self):

        return torch.rand(8, 8, device="cuda")





class TestFSDPOptimState(FSDPTest):

    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        self._model_class = {

            _ModelClass.NESTED: self._init_nested_model,

            _ModelClass.TRANSFORMER: self._init_transformer_model,

        }



    def _init_nested_model(

        self,

        wrap: bool,

        wrap_alt: bool = False,                           

        device: torch.device = torch.device("cuda"),

        group=None,

        optim_class: type[torch.optim.Optimizer] = torch.optim.Adam,

        use_multiple_param_groups: bool = False,

        use_diff_optim_inputs: bool = False,

        fsdp_kwargs: Optional[dict[str, Any]] = None,

    ):

        model = NestedModel().to(device)

        if wrap:

            model = (

                NestedModel.wrap_alt(model, group, fsdp_kwargs)

                if wrap_alt

                else NestedModel.wrap(model, group, fsdp_kwargs=fsdp_kwargs)

            )

        if not use_multiple_param_groups:

            optim_input = list(model.parameters())

        else:

            optim_input = [

                {"params": model.param_group0()},

                {"params": model.param_group1(), "weight_decay": 0.9},

            ]

                                                                             

        if use_diff_optim_inputs and self.rank % 2 == 1:

            if isinstance(optim_input[0], dict):

                for param_group in optim_input:

                    param_group["params"] = list(reversed(param_group["params"]))

            else:

                optim_input = list(reversed(optim_input))

        optim = optim_class(optim_input, lr=0.01)

        return model, optim, optim_input



    def _init_transformer_model(

        self,

        wrap: bool,

        device: torch.device = torch.device("cuda"),

        group=None,

        optim_class: type[torch.optim.Optimizer] = torch.optim.Adam,

        use_multiple_param_groups: bool = False,

        use_diff_optim_inputs: bool = False,

    ):

        if use_multiple_param_groups or use_diff_optim_inputs:

                                                                             

                                                                         

                                                                           

                                                                         

            raise NotImplementedError

        if group is None:

            group = dist.distributed_c10d._get_default_group()

        model = TransformerWithSharedParams.init(

            group,

            FSDPInitMode.RECURSIVE if wrap else FSDPInitMode.NO_FSDP,

            DEVICEInitMode.DEVICE_BEFORE,

            deterministic=True,

        )

        optim = optim_class(model.parameters(), lr=0.01)

        return model, optim, None



    def _step_model(

        self,

        model: torch.nn.Module,

        optim: torch.optim.Optimizer,

        device: torch.device = torch.device("cuda"),

        num_iters: int = 1,

    ) -> list[float]:

        

        torch.manual_seed(0)                            

        losses = []

        module = getattr(model, "module", model)

        for _ in range(num_iters):

            optim.zero_grad()

            inp = module.get_input(device)

            output = model(*inp)

            loss = module.get_loss(inp, output).to(device)

            losses.append(loss.item())

            module.run_backward(loss)

            optim.step()

        return losses



    def _broadcast_full_osd(self, full_osd: dict[str, Any], group=None):

        

        obj_list = [full_osd]

        dist.broadcast_object_list(

            obj_list,

            src=0,

            group=group,

        )

        full_osd = obj_list[0]

        return full_osd



    def _are_equal_states(

        self,

        state1: dict[str, Any],

        state2: dict[str, Any],

    ) -> bool:

        

        if set(state1.keys()) != set(state2.keys()):

            return False

        for state_name, value1 in state1.items():

            value2 = state2[state_name]

            if type(value1) != type(value2):

                return False

            if torch.is_tensor(value1):                

                assert torch.is_tensor(value2)

                                                               

                value1 = value1.cpu()

                value2 = value2.cpu()

                if value1.shape != value2.shape or not torch.all(

                    torch.isclose(value1, value2)

                ):

                    return False

            else:                    

                if value1 != value2:

                    return False

        return True



    def _check_same_state(

        self,

        fsdp_osd,

        ref_osd,

        check_same_param_keys: bool,

    ):

        

        assert "state" in ref_osd

        self.assertTrue("state" in fsdp_osd)

        ref_osd_state = ref_osd["state"]

        fsdp_osd_state = {

            k: _gather_state_dict(v) for k, v in fsdp_osd["state"].items()

        }



        if check_same_param_keys:

                                                                          

            ref_osd_param_ids = set(ref_osd_state.keys())

            fsdp_osd_param_ids = set(fsdp_osd_state.keys())

            self.assertTrue(

                ref_osd_param_ids == fsdp_osd_param_ids,

                f"Rank {self.rank}: {(ref_osd_param_ids, fsdp_osd_param_ids)}",

            )

                                             

            for param_id, param_state in fsdp_osd_state.items():

                for state_name, value in param_state.items():

                    ref_value = ref_osd_state[param_id][state_name]

                    self.assertEqual(value, ref_value)

            return

                                                                           

                                

        ref_osd_states = list(ref_osd_state.values())

        fsdp_osd_states = list(fsdp_osd_state.values())

        self.assertEqual(len(ref_osd_states), len(fsdp_osd_states))

                                                                       

                                                     

        for fsdp_osd_state in fsdp_osd_states:

                                                                              

                                                                               

                                                                              

            self.assertTrue(

                any(

                    self._are_equal_states(fsdp_osd_state, ref_osd_state)

                    for ref_osd_state in ref_osd_states

                )

            )



    def _check_same_param_groups(

        self,

        full_osd,

        ref_osd,

        check_same_param_keys: bool,

    ):

        

        assert "param_groups" in ref_osd

        self.assertTrue("param_groups" in full_osd)

        ref_osd_param_groups = ref_osd["param_groups"]

        full_osd_param_groups = full_osd["param_groups"]

        self.assertTrue(len(full_osd_param_groups), len(ref_osd_param_groups))

        for full_osd_pg, ref_osd_pg in zip(

            full_osd_param_groups,

            ref_osd_param_groups,

        ):

            self.assertEqual(

                set(full_osd_pg.keys()),

                set(ref_osd_pg.keys()),

            )

            for name, full_osd_value in full_osd_pg.items():

                if name == "params" and not check_same_param_keys:

                    continue

                self.assertEqual(full_osd_value, ref_osd_pg[name])



    @skipIfRocm

    @skip_if_lt_x_gpu(2)

    @parametrize("state_dict_type", STATE_DICT_TYPES)

    @parametrize("use_multiple_param_groups", [False, True])

    @parametrize("rank0_only", [False, True])

    @parametrize("use_diff_optim_inputs", [False, True])

    def test_optim_state_dict_nested(

        self,

        state_dict_type: StateDictType,

        use_multiple_param_groups: bool,

        rank0_only: bool,

        use_diff_optim_inputs: bool,

    ) -> None:

        

        self.run_subtests(

            {"use_optim_input": [False, True]},

            self._test_optim_state_dict_nested,

            state_dict_type=state_dict_type,

            use_multiple_param_groups=use_multiple_param_groups,

            rank0_only=rank0_only,

            use_diff_optim_inputs=use_diff_optim_inputs,

        )



    def _test_optim_state_dict_nested(

        self,

        state_dict_type: StateDictType,

        use_multiple_param_groups: bool,

        rank0_only: bool,

        use_diff_optim_inputs: bool,

        use_optim_input: bool,

    ) -> None:

        if rank0_only and state_dict_type == StateDictType.SHARDED_STATE_DICT:

            return                 

        NUM_ITERS = 3

        model1, optim1, optim_input = self._init_nested_model(

            wrap=True,

            use_multiple_param_groups=use_multiple_param_groups,

            use_diff_optim_inputs=use_diff_optim_inputs,

        )

        losses1 = self._step_model(model1, optim1, num_iters=NUM_ITERS)

        if state_dict_type == StateDictType.FULL_STATE_DICT:

            if use_optim_input:

                fsdp_osd = FSDP.full_optim_state_dict(

                    model1,

                    optim1,

                    optim_input,

                    rank0_only=rank0_only,

                )

            else:

                fsdp_osd = FSDP.full_optim_state_dict(

                    model1,

                    optim1,

                    rank0_only=rank0_only,

                )

        else:

            fsdp_osd = FSDP.sharded_optim_state_dict(model1, optim1)

                                                  

        if rank0_only and self.rank != 0:

            self.assertEqual(len(fsdp_osd), 0)

            return

        model2, optim2, _ = self._init_nested_model(

            wrap=False,

            use_multiple_param_groups=use_multiple_param_groups,

            use_diff_optim_inputs=use_diff_optim_inputs,

        )

        losses2 = self._step_model(model2, optim2, num_iters=NUM_ITERS)

        ref_osd = optim2.state_dict()

                                                                        

        for i, (l1, l2) in enumerate(zip(losses1, losses2)):

            assert l1 == l2, f"Losses differ on iter {i}: {l1:.5f} {l2:.5f}"

                                                                                

                                                                          

                       

        check_same_param_keys = False

        self._check_same_param_groups(

            fsdp_osd,

            ref_osd,

            check_same_param_keys=check_same_param_keys,

        )

        self._check_same_state(

            fsdp_osd,

            ref_osd,

            check_same_param_keys=check_same_param_keys,

        )



    @skip_if_lt_x_gpu(2)

    def test_full_optim_state_dict_keys(self):

        

        device = torch.device("cuda")

        model = NestedModel().to(device)

        wrapped_model = NestedModel.wrap(model, ignore_modules=True)

                                                                               

                                 

        apply_activation_checkpointing(

            model, check_fn=lambda module: isinstance(module, torch.nn.Sequential)

        )

        optim = torch.optim.Adam(wrapped_model.parameters(), lr=1e-3)

        self._step_model(model, optim, device)

        optim_state_dict = FSDP.full_optim_state_dict(

            wrapped_model, optim, rank0_only=False

        )

        with FSDP.state_dict_type(wrapped_model, StateDictType.FULL_STATE_DICT):

            state_dict = wrapped_model.state_dict()

        self.assertEqual(optim_state_dict["state"].keys(), state_dict.keys())

                                                              

        for key in optim_state_dict["state"]:

            self.assertNotIn(_CHECKPOINT_WRAPPED_MODULE, key)



    @skip_if_lt_x_gpu(2)

    def test_full_optim_state_dict_nested_invalid(self):

        

        device = torch.device("cuda")

        model = NestedModel.wrap(NestedModel().to(device), None)

        optim_input = list(model.parameters())

        if self.rank != 0:

                                                                         

            optim_input = optim_input[:-1]

        optim = torch.optim.Adam(optim_input, lr=1e-3)

        self._step_model(model, optim, num_iters=3)

        error_regex = (

            "FSDP currently requires each rank to have at least the "

            "optimizer states needed by rank 0's optimizer but some ranks "

            "are missing some of those states"

        )

        with self.assertRaisesRegex(RuntimeError, error_regex):

            FSDP.full_optim_state_dict(model, optim)



    @skip_if_lt_x_gpu(2)

    @parametrize("use_multiple_param_groups", [False, True])

    @parametrize("wrap_alt", [False, True])

    @parametrize("use_diff_optim_inputs", [False, True])

    def test_shard_full_optim_state_dict_nested(

        self,

        use_multiple_param_groups: bool,

        wrap_alt: bool,

        use_diff_optim_inputs: bool,

    ):

        

        self.run_subtests(

            {"use_optim_input": [False, True]},

            self._test_load_optim_state,

            model_class=_ModelClass.NESTED,

            use_multiple_param_groups=use_multiple_param_groups,

            halve_world_size=False,

            osd_comm_method=_OSDCommMethod.BROADCAST_OBJECT_LIST,

            use_diff_optim_inputs=use_diff_optim_inputs,

            wrap_alt=wrap_alt,

            num_iters=3,

        )



        self._test_load_optim_state_with_optim_state_dict(

            _ModelClass.NESTED,

            state_dict_settings=StateDictSettings(

                StateDictType.FULL_STATE_DICT,

                FullStateDictConfig(),

                FullOptimStateDictConfig(),

            ),

            use_multiple_param_groups=False,

            halve_world_size=False,

            use_diff_optim_inputs=use_diff_optim_inputs,

            wrap_alt=wrap_alt,

            num_iters=3,

        )



    @skip_if_lt_x_gpu(2)

    def test_shard_full_optim_state_dict_nested_halve_world_size(self):

        

                                                               

        use_multiple_param_groups = True

        use_diff_optim_inputs = True

        wrap_alt = True

        self.run_subtests(

            {"use_optim_input": [False, True]},

            self._test_load_optim_state,

            model_class=_ModelClass.NESTED,

            use_multiple_param_groups=use_multiple_param_groups,

            halve_world_size=True,

            osd_comm_method=_OSDCommMethod.BROADCAST_OBJECT_LIST,

            use_diff_optim_inputs=use_diff_optim_inputs,

            wrap_alt=wrap_alt,

            num_iters=3,

        )



        self._test_load_optim_state_with_optim_state_dict(

            _ModelClass.NESTED,

            state_dict_settings=StateDictSettings(

                StateDictType.FULL_STATE_DICT,

                FullStateDictConfig(),

                FullOptimStateDictConfig(),

            ),

            use_multiple_param_groups=use_multiple_param_groups,

            halve_world_size=True,

            use_diff_optim_inputs=use_diff_optim_inputs,

            wrap_alt=wrap_alt,

            num_iters=3,

        )



    @skip_if_lt_x_gpu(2)

    def test_shard_full_optim_state_dict_transformer(self) -> None:

        

        self.run_subtests(

            {"use_optim_input": [False, True]},

            self._test_load_optim_state,

            model_class=_ModelClass.TRANSFORMER,

            use_multiple_param_groups=False,

            halve_world_size=True,

            osd_comm_method=_OSDCommMethod.BROADCAST_OBJECT_LIST,

            use_diff_optim_inputs=False,

            num_iters=3,

        )



        self._test_load_optim_state_with_optim_state_dict(

            _ModelClass.TRANSFORMER,

            state_dict_settings=StateDictSettings(

                StateDictType.FULL_STATE_DICT,

                FullStateDictConfig(),

                FullOptimStateDictConfig(),

            ),

            use_multiple_param_groups=False,

            halve_world_size=True,

            use_diff_optim_inputs=False,

            num_iters=3,

        )



    @skip_if_lt_x_gpu(2)

    @parametrize("use_multiple_param_groups", [False, True])

    @parametrize("wrap_alt", [False, True])

    @parametrize("use_diff_optim_inputs", [False, True])

    def test_scatter_full_optim_state_dict_nested(

        self,

        use_multiple_param_groups: bool,

        wrap_alt: bool,

        use_diff_optim_inputs: bool,

    ):

        

        self.run_subtests(

            {"use_optim_input": [False, True]},

            self._test_load_optim_state,

            model_class=_ModelClass.NESTED,

            use_multiple_param_groups=use_multiple_param_groups,

            halve_world_size=False,

            osd_comm_method=_OSDCommMethod.SCATTER_FULL_OSD,

            use_diff_optim_inputs=use_diff_optim_inputs,

            wrap_alt=wrap_alt,

            num_iters=3,

        )



        self._test_load_optim_state_with_optim_state_dict(

            _ModelClass.NESTED,

            state_dict_settings=StateDictSettings(

                StateDictType.FULL_STATE_DICT,

                FullStateDictConfig(),

                FullOptimStateDictConfig(rank0_only=True),

            ),

            use_multiple_param_groups=use_multiple_param_groups,

            halve_world_size=False,

            use_diff_optim_inputs=use_diff_optim_inputs,

            wrap_alt=wrap_alt,

            num_iters=3,

        )



    @skip_if_lt_x_gpu(2)

    def test_scatter_full_optim_state_dict_nested_halve_world_size(self):

        

                                                               

        use_multiple_param_groups = True

        use_diff_optim_inputs = True

        wrap_alt = True

        self.run_subtests(

            {"use_optim_input": [False, True]},

            self._test_load_optim_state,

            model_class=_ModelClass.NESTED,

            use_multiple_param_groups=use_multiple_param_groups,

            halve_world_size=True,

            osd_comm_method=_OSDCommMethod.SCATTER_FULL_OSD,

            use_diff_optim_inputs=use_diff_optim_inputs,

            wrap_alt=wrap_alt,

            num_iters=3,

        )



        self._test_load_optim_state_with_optim_state_dict(

            _ModelClass.NESTED,

            state_dict_settings=StateDictSettings(

                StateDictType.FULL_STATE_DICT,

                FullStateDictConfig(),

                FullOptimStateDictConfig(rank0_only=True),

            ),

            use_multiple_param_groups=use_multiple_param_groups,

            halve_world_size=True,

            use_diff_optim_inputs=use_diff_optim_inputs,

            wrap_alt=wrap_alt,

            num_iters=3,

        )



    @skip_if_lt_x_gpu(2)

    def test_scatter_full_optim_state_dict_transformer(self) -> None:

        

        self.run_subtests(

            {"use_optim_input": [False, True]},

            self._test_load_optim_state,

            model_class=_ModelClass.TRANSFORMER,

            use_multiple_param_groups=False,

            halve_world_size=True,

            osd_comm_method=_OSDCommMethod.SCATTER_FULL_OSD,

            use_diff_optim_inputs=False,

            num_iters=3,

        )



        self._test_load_optim_state_with_optim_state_dict(

            _ModelClass.TRANSFORMER,

            state_dict_settings=StateDictSettings(

                StateDictType.FULL_STATE_DICT,

                FullStateDictConfig(),

                FullOptimStateDictConfig(rank0_only=True),

            ),

            use_multiple_param_groups=False,

            halve_world_size=True,

            use_diff_optim_inputs=False,

            num_iters=3,

        )



    @skip_if_lt_x_gpu(2)

    def test_flatten_sharded_optim_state_dict_nested(self) -> None:

        

        self._test_load_optim_state(

            _ModelClass.NESTED,

            use_multiple_param_groups=False,

            halve_world_size=False,

            osd_comm_method=_OSDCommMethod.FLATTEN_SHARDED_OSD,

            use_diff_optim_inputs=False,

            use_optim_input=False,

            wrap_alt=True,

            num_iters=3,

        )



        self._test_load_optim_state_with_optim_state_dict(

            _ModelClass.NESTED,

            state_dict_settings=StateDictSettings(

                StateDictType.SHARDED_STATE_DICT,

                ShardedStateDictConfig(),

                ShardedOptimStateDictConfig(),

            ),

            use_multiple_param_groups=False,

            halve_world_size=False,

            use_diff_optim_inputs=False,

            wrap_alt=True,

            num_iters=3,

        )



    @skip_if_lt_x_gpu(2)

    def test_flatten_sharded_optim_state_dict_transformer(self) -> None:

        

        self._test_load_optim_state(

            _ModelClass.TRANSFORMER,

            use_multiple_param_groups=False,

            halve_world_size=False,

            osd_comm_method=_OSDCommMethod.FLATTEN_SHARDED_OSD,

            use_diff_optim_inputs=False,

            use_optim_input=False,

            num_iters=3,

        )



        self._test_load_optim_state_with_optim_state_dict(

            _ModelClass.TRANSFORMER,

            state_dict_settings=StateDictSettings(

                StateDictType.SHARDED_STATE_DICT,

                ShardedStateDictConfig(),

                ShardedOptimStateDictConfig(),

            ),

            use_multiple_param_groups=False,

            halve_world_size=False,

            use_diff_optim_inputs=False,

            num_iters=3,

        )



    @skip_if_lt_x_gpu(2)

    def test_use_orig_params(self) -> None:

        

        self.run_subtests(

            {

                "halve_world_size": [True, False],

                "wrap_alt": [True, False],

            },

            self._test_load_optim_state_with_optim_state_dict,

            model_class=_ModelClass.NESTED,

            state_dict_settings=StateDictSettings(

                StateDictType.FULL_STATE_DICT,

                FullStateDictConfig(),

                FullOptimStateDictConfig(),

            ),

            use_multiple_param_groups=False,

            use_diff_optim_inputs=False,

            num_iters=3,

            fsdp_kwargs={"use_orig_params": True},

        )



        self.run_subtests(

            {

                "halve_world_size": [True, False],

                "wrap_alt": [True, False],

            },

            self._test_load_optim_state_with_optim_state_dict,

            model_class=_ModelClass.NESTED,

            state_dict_settings=StateDictSettings(

                StateDictType.FULL_STATE_DICT,

                FullStateDictConfig(),

                FullOptimStateDictConfig(rank0_only=True),

            ),

            use_multiple_param_groups=False,

            use_diff_optim_inputs=False,

            num_iters=3,

            fsdp_kwargs={"use_orig_params": True},

        )



        self.run_subtests(

            {

                "wrap_alt": [True, False],

            },

            self._test_load_optim_state_with_optim_state_dict,

            model_class=_ModelClass.NESTED,

            state_dict_settings=StateDictSettings(

                StateDictType.SHARDED_STATE_DICT,

                ShardedStateDictConfig(),

                ShardedOptimStateDictConfig(),

            ),

            use_multiple_param_groups=False,

                                                                      

            halve_world_size=False,

            use_diff_optim_inputs=False,

            num_iters=3,

            fsdp_kwargs={"use_orig_params": True},

        )



    def _test_load_optim_state(

        self,

        model_class: _ModelClass,

        use_multiple_param_groups: bool,

        halve_world_size: bool,

        osd_comm_method: _OSDCommMethod,

        use_diff_optim_inputs: bool,

        use_optim_input: bool,

        num_iters: int,

        **new_model_kwargs,

    ):

        

        initializer = self._model_class[model_class]

        if osd_comm_method == _OSDCommMethod.OPTIM_STATE_DICT:

            osd_method = FSDP.optim_state_dict

        elif osd_comm_method == _OSDCommMethod.FLATTEN_SHARDED_OSD:

            osd_method = FSDP.sharded_optim_state_dict

        else:

            osd_method = FSDP.full_optim_state_dict



                                                                              

        model1, optim1, optim_input1 = initializer(

            wrap=True,

            use_multiple_param_groups=use_multiple_param_groups,

        )

        self._step_model(model1, optim1, num_iters=num_iters)

        fsdp_osd1 = (

            osd_method(model1, optim1, optim_input1)

            if use_optim_input

            else osd_method(model1, optim1)

        )

        if halve_world_size:

                                                               

            new_group_ranks = [r for r in range(self.world_size) if r % 2 == 0]

            new_group = dist.new_group(ranks=new_group_ranks)

            if self.rank not in new_group_ranks:

                return

        else:

                                                                

            new_group = dist.distributed_c10d._get_default_group()

                                                                           

                                                         

        model2, optim2, optim_input2 = initializer(

            wrap=True,

            group=new_group,

            use_multiple_param_groups=use_multiple_param_groups,

            use_diff_optim_inputs=use_diff_optim_inputs,

            **new_model_kwargs,                                         

        )

        self._step_model(model2, optim2, num_iters=num_iters)

        fsdp_osd2 = (

            osd_method(model2, optim2, optim_input2, group=new_group)

            if use_optim_input

            else osd_method(model2, optim2, group=new_group)

        )

                                                                        

                                                                              

                             

        if osd_comm_method == _OSDCommMethod.BROADCAST_OBJECT_LIST:

            fsdp_osd1 = self._broadcast_full_osd(fsdp_osd1, group=new_group)

            sharded_osd1 = (

                FSDP.shard_full_optim_state_dict(

                    fsdp_osd1, model2, optim_input=optim_input2

                )

                if use_optim_input

                else FSDP.shard_full_optim_state_dict(fsdp_osd1, model2, optim=optim2)

            )

            fsdp_osd2 = self._broadcast_full_osd(fsdp_osd2, group=new_group)

            sharded_osd2 = (

                FSDP.shard_full_optim_state_dict(

                    fsdp_osd2, model2, optim_input=optim_input2

                )

                if use_optim_input

                else FSDP.shard_full_optim_state_dict(fsdp_osd2, model2, optim=optim2)

            )

        elif osd_comm_method == _OSDCommMethod.SCATTER_FULL_OSD:

            sharded_osd1 = (

                FSDP.scatter_full_optim_state_dict(

                    fsdp_osd1 if self.rank == 0 else None,

                    model2,

                    optim_input=optim_input2,

                    group=new_group,

                )

                if use_optim_input

                else FSDP.scatter_full_optim_state_dict(

                    fsdp_osd1 if self.rank == 0 else None,

                    model2,

                    optim=optim2,

                    group=new_group,

                )

            )

            sharded_osd2 = (

                FSDP.scatter_full_optim_state_dict(

                    fsdp_osd2 if self.rank == 0 else None,

                    model2,

                    optim_input=optim_input2,

                    group=new_group,

                )

                if use_optim_input

                else FSDP.scatter_full_optim_state_dict(

                    fsdp_osd2 if self.rank == 0 else None,

                    model2,

                    optim=optim2,

                    group=new_group,

                )

            )

        elif osd_comm_method == _OSDCommMethod.FLATTEN_SHARDED_OSD:

            sharded_osd1 = FSDP.flatten_sharded_optim_state_dict(

                fsdp_osd1,

                model2,

                optim=optim2,

            )

            sharded_osd2 = FSDP.flatten_sharded_optim_state_dict(

                fsdp_osd2,

                model2,

                optim=optim2,

            )

        elif osd_comm_method == _OSDCommMethod.OPTIM_STATE_DICT:

            sharded_osd1 = FSDP.optim_state_dict_to_load(model2, optim2, fsdp_osd1)

            sharded_osd2 = FSDP.optim_state_dict_to_load(model2, optim2, fsdp_osd2)



                                                                                

                                                                             

                                

        local_osd2 = optim2.state_dict()

        check_same_param_keys = True                                          

        self._check_same_param_groups(

            sharded_osd2,

            local_osd2,

            check_same_param_keys=check_same_param_keys,

        )

        self._check_same_state(

            sharded_osd2,

            local_osd2,

            check_same_param_keys=check_same_param_keys,

        )

                                                                                 

                                                                           

                                    

        self._check_same_param_groups(

            sharded_osd1,

            local_osd2,

            check_same_param_keys=check_same_param_keys,

        )

        self._check_same_state(

            sharded_osd1,

            local_osd2,

            check_same_param_keys=check_same_param_keys,

        )

                                                                            

        optim2.load_state_dict(sharded_osd2)

        self._step_model(model2, optim2, num_iters=num_iters)



    @skip_if_lt_x_gpu(2)

    @parametrize("state_dict_type", STATE_DICT_TYPES)

    @parametrize("add_to_fsdp_module", [False, True])

    def test_shard_full_optim_state_dict_unmanaged_params(

        self,

        state_dict_type: StateDictType,

        add_to_fsdp_module: bool,

    ):

        

        if state_dict_type == StateDictType.SHARDED_STATE_DICT:

            use_optim_input = [False]

        else:

            use_optim_input = [False, True]

        self.run_subtests(

            {"use_optim_input": use_optim_input},

            self._test_shard_full_optim_state_dict_unmanaged_params,

            state_dict_type=state_dict_type,

            add_to_fsdp_module=add_to_fsdp_module,

        )



    def _test_shard_full_optim_state_dict_unmanaged_params(

        self,

        state_dict_type: StateDictType,

        add_to_fsdp_module: bool,

        use_optim_input: bool,

    ):

        NUM_ITERS = 1

                                       

        model, optim, optim_input = self._init_nested_model(wrap=True)

        self._step_model(model, optim, num_iters=NUM_ITERS)



        if state_dict_type == StateDictType.FULL_STATE_DICT:

            fsdp_osd = (

                FSDP.full_optim_state_dict(model, optim, optim_input, rank0_only=False)

                if use_optim_input

                else FSDP.full_optim_state_dict(model, optim, rank0_only=False)

            )                                                              

        else:

            fsdp_osd = FSDP.sharded_optim_state_dict(model, optim)

                                                                             

                                                                      

        device = torch.device("cuda")

        model = NestedModel().to(device)

        model, unmanaged_params = NestedModel.wrap_with_unmanaged_params(

            model,

            add_to_fsdp_module,

        )

        optim_input = list(model.parameters())

        optim = torch.optim.Adam(optim_input, lr=1e-3)

        if add_to_fsdp_module:

                                                                               

                                                                           

                                                                              

                                                                       

                                                                  

            error_prefix = (

                "^(All unflattened parameters comprising a "

                "single flat parameter must have scalar state with the "

                "same value and dtype)"

            )

            with self.assertRaisesRegex(ValueError, error_prefix):

                if state_dict_type == StateDictType.FULL_STATE_DICT:

                    (

                        FSDP.shard_full_optim_state_dict(

                            fsdp_osd, model, optim_input=optim_input

                        )

                        if use_optim_input

                        else FSDP.shard_full_optim_state_dict(

                            fsdp_osd, model, optim=optim

                        )

                    )

                else:

                    FSDP.flatten_sharded_optim_state_dict(fsdp_osd, model, optim=optim)

        else:

                                                                             

                                                                         

                                                                            

                                

            if state_dict_type == StateDictType.FULL_STATE_DICT:

                flattened_osd = (

                    FSDP.shard_full_optim_state_dict(

                        fsdp_osd, model, optim_input=optim_input

                    )

                    if use_optim_input

                    else FSDP.shard_full_optim_state_dict(fsdp_osd, model, optim=optim)

                )

            else:

                flattened_osd = FSDP.flatten_sharded_optim_state_dict(

                    fsdp_osd, model, optim=optim

                )

                                                                         

            for unmanaged_param in unmanaged_params:

                NestedModel.add_unmanaged_param_entry(

                    flattened_osd,

                    unmanaged_param,

                    NUM_ITERS,

                )

                                                             

            optim.load_state_dict(flattened_osd)



    @skip_if_lt_x_gpu(2)

    @parametrize("state_dict_type", STATE_DICT_TYPES)

    @parametrize("use_multiple_param_groups", [False, True])

    def test_rekey_optim_state_dict_to_ids(

        self,

        state_dict_type: StateDictType,

        use_multiple_param_groups: bool,

    ):

        

        if state_dict_type == StateDictType.SHARDED_STATE_DICT:

            use_optim_input = [False]

        else:

            use_optim_input = [False, True]

        self.run_subtests(

            {"use_optim_input": use_optim_input},

            self._test_rekey_optim_state_dict_to_ids,

            state_dict_type=state_dict_type,

            use_multiple_param_groups=use_multiple_param_groups,

        )



    @skip_if_lt_x_gpu(2)

    def _test_rekey_optim_state_dict_to_ids(

        self,

        state_dict_type: StateDictType,

        use_multiple_param_groups: bool,

        use_optim_input: bool,

    ):

        NUM_ITERS = 3

                                                  

        model1, optim1, optim_input1 = self._init_nested_model(

            wrap=True,

            use_multiple_param_groups=use_multiple_param_groups,

        )

        self._step_model(model1, optim1, num_iters=NUM_ITERS)

        if state_dict_type == StateDictType.FULL_STATE_DICT:

            fsdp_osd = (

                FSDP.full_optim_state_dict(model1, optim1, optim_input1)

                if use_optim_input

                else FSDP.full_optim_state_dict(model1, optim1)

            )

                                                                                  

                                      

            fsdp_osd = self._broadcast_full_osd(fsdp_osd)

        else:

            fsdp_osd = FSDP.sharded_optim_state_dict(model1, optim1)

                                                      

        model2, optim2, optim_input2 = self._init_nested_model(

            wrap=False,

            use_multiple_param_groups=use_multiple_param_groups,

        )

        self._step_model(model2, optim2, num_iters=NUM_ITERS)

                                                                             

                                            

        rekeyed_osd = (

            FSDP.rekey_optim_state_dict(

                fsdp_osd,

                OptimStateKeyType.PARAM_ID,

                model2,

                optim_input=optim_input2,

            )

            if use_optim_input

            else FSDP.rekey_optim_state_dict(

                fsdp_osd,

                OptimStateKeyType.PARAM_ID,

                model2,

                optim=optim2,

            )

        )

                                                                   

        osd = optim2.state_dict()

        check_same_param_keys = True

        self._check_same_param_groups(

            rekeyed_osd,

            osd,

            check_same_param_keys=check_same_param_keys,

        )

        self._check_same_state(

            rekeyed_osd,

            osd,

            check_same_param_keys=check_same_param_keys,

        )

                                                                            

        if state_dict_type != StateDictType.SHARDED_STATE_DICT:

            optim2.load_state_dict(rekeyed_osd)

            self._step_model(model2, optim2, num_iters=NUM_ITERS)



    @skip_if_lt_x_gpu(2)

    def test_rekey_optim_state_dict_to_names(self):

        

        self.run_subtests(

            {"use_optim_input": [False, True]},

            self._test_rekey_optim_state_dict_to_names,

            use_multiple_param_groups=False,

        )



    def _test_rekey_optim_state_dict_to_names(

        self,

        use_multiple_param_groups: bool,

        use_optim_input: bool,

    ):

        NUM_ITERS = 3

                                                  

        model1, optim1, optim_input1 = self._init_nested_model(

            wrap=True,

            use_multiple_param_groups=use_multiple_param_groups,

        )

        self._step_model(model1, optim1, num_iters=NUM_ITERS)

                                                      

        model2, optim2, optim_input2 = self._init_nested_model(

            wrap=False,

            use_multiple_param_groups=use_multiple_param_groups,

        )

        self._step_model(model2, optim2, num_iters=NUM_ITERS)

                                                                             

                                           

        osd2 = optim2.state_dict()

        rekeyed_osd = (

            FSDP.rekey_optim_state_dict(

                osd2,

                OptimStateKeyType.PARAM_NAME,

                model2,

                optim_input=optim_input2,

            )

            if use_optim_input

            else FSDP.rekey_optim_state_dict(

                osd2,

                OptimStateKeyType.PARAM_NAME,

                model2,

                optim=optim2,

            )

        )

                                                                            

                                                

        sharded_osd = (

            FSDP.shard_full_optim_state_dict(

                rekeyed_osd,

                model1,

                optim_input=optim_input1,

            )

            if use_optim_input

            else FSDP.shard_full_optim_state_dict(

                rekeyed_osd,

                model1,

                optim=optim1,

            )

        )

                                                                          

                                               

        osd1 = optim1.state_dict()

        check_same_param_keys = True

        self._check_same_param_groups(

            sharded_osd,

            osd1,

            check_same_param_keys=check_same_param_keys,

        )

        self._check_same_state(

            sharded_osd,

            osd1,

            check_same_param_keys=check_same_param_keys,

        )

                                                                            

        optim1.load_state_dict(sharded_osd)

        self._step_model(model1, optim1, num_iters=NUM_ITERS)



    @skip_if_lt_x_gpu(2)

    def test_optim_input_warning(self):

        



        def should_check_method(method_name: str):

                                                                    

            return method_name not in (

                "sharded_optim_state_dict",

                "flatten_sharded_optim_state_dict",

            )



        def get_warning_context():

            warning_regex = "`optim_input` argument is deprecated"

            return self.assertWarnsRegex(

                expected_warning=FutureWarning, expected_regex=warning_regex

            )



        self._run_on_all_optim_state_apis(

            should_check_method, get_warning_context, fsdp_kwargs=None

        )



    def _run_on_all_optim_state_apis(

        self,

        should_check_method_fn: Callable[[str], bool],

        context_fn: Callable,

        fsdp_kwargs: Optional[dict[str, Any]],

    ):

        

        wrapped_model, wrapped_optim, wrapped_optim_input = self._init_nested_model(

            wrap=True,

            use_multiple_param_groups=False,

            fsdp_kwargs=fsdp_kwargs,

        )

        self._step_model(wrapped_model, wrapped_optim, num_iters=2)



                                  

        if should_check_method_fn("sharded_optim_state_dict"):

            with context_fn():

                fsdp_osd = FSDP.sharded_optim_state_dict(

                    wrapped_model,

                    wrapped_optim,

                )

        if "fsdp_osd" not in locals():

            fsdp_osd = {}                                                      

        if should_check_method_fn("flatten_sharded_optim_state_dict"):

            with context_fn():

                FSDP.flatten_sharded_optim_state_dict(

                    fsdp_osd,

                    wrapped_model,

                    wrapped_optim,

                )

                               

        if should_check_method_fn("full_optim_state_dict"):

            with context_fn():

                fsdp_osd = FSDP.full_optim_state_dict(

                    wrapped_model,

                    wrapped_optim,

                    optim_input=wrapped_optim_input,

                    rank0_only=False,

                )

        if should_check_method_fn("shard_full_optim_state_dict"):

            with context_fn():

                FSDP.shard_full_optim_state_dict(

                    fsdp_osd,

                    wrapped_model,

                    optim_input=wrapped_optim_input,

                )

        if should_check_method_fn("scatter_full_optim_state_dict"):

            with context_fn():

                FSDP.scatter_full_optim_state_dict(

                    fsdp_osd,

                    wrapped_model,

                    optim_input=wrapped_optim_input,

                )

                                

        (

            nonwrapped_model,

            nonwrapped_optim,

            nonwrapped_optim_input,

        ) = self._init_nested_model(wrap=False, use_multiple_param_groups=False)

        if should_check_method_fn("rekey_optim_state_dict"):

            with context_fn():

                FSDP.rekey_optim_state_dict(

                    fsdp_osd,                                  

                    OptimStateKeyType.PARAM_ID,

                    nonwrapped_model,

                    optim_input=nonwrapped_optim_input,

                )

        self._step_model(nonwrapped_model, nonwrapped_optim, num_iters=2)

        osd = nonwrapped_optim.state_dict()

        if should_check_method_fn("rekey_optim_state_dict"):

            with context_fn():

                FSDP.rekey_optim_state_dict(

                    osd,

                    OptimStateKeyType.PARAM_NAME,

                    nonwrapped_model,

                    optim_input=nonwrapped_optim_input,

                )



    @skip_if_lt_x_gpu(2)

    @parametrize("state_dict_type", STATE_DICT_TYPES)

    def test_save_load_without_0th_param_state(self, state_dict_type: StateDictType):

        



        class Model(nn.Module):

            def __init__(self) -> None:

                super().__init__()

                self.lin1 = nn.Linear(5, 5)

                self.lin2 = nn.Linear(5, 5)

                self.relu = nn.ReLU()



            def forward(self, x: torch.Tensor) -> torch.Tensor:

                                                                         

                                                                             

                                    

                return self.relu(self.lin2(x))



        model = Model().cuda()

        model.lin1 = FSDP(model.lin1)

        model.lin2 = FSDP(model.lin2)

        fsdp_model = FSDP(model)

        optim = torch.optim.Adam(

            fsdp_model.parameters(), lr=1e-2

        )                                



                                                       

        device = torch.device("cuda")

        inp = torch.randn((2, 5), device=device)

        loss = fsdp_model(inp).sum()

        loss.backward()

        optim.step()



                                                 

        if state_dict_type == StateDictType.FULL_STATE_DICT:

            fsdp_osd = FSDP.full_optim_state_dict(fsdp_model, optim, rank0_only=False)

            flattened_osd = FSDP.shard_full_optim_state_dict(fsdp_osd, fsdp_model)

        elif state_dict_type == StateDictType.SHARDED_STATE_DICT:

            fsdp_osd = FSDP.sharded_optim_state_dict(fsdp_model, optim)

            flattened_osd = FSDP.flatten_sharded_optim_state_dict(

                fsdp_osd, fsdp_model, optim

            )

        optim.load_state_dict(flattened_osd)

                                                                           

                                                                              

                       



                                            

        inp = torch.randn((2, 5), device=device)

        loss = fsdp_model(inp).sum()

        loss.backward()

        optim.step()



    @skip_if_lt_x_gpu(2)

    def test_compatible_with_trec(self):

        class DenseModel(torch.nn.Module):

            def __init__(self) -> None:

                super().__init__()

                self.net1 = nn.Sequential(nn.Linear(8, 16), nn.ReLU())

                self.net2 = nn.Sequential(nn.Linear(16, 32), nn.ReLU())

                self.net3 = nn.Linear(32, 64)

                self.net4 = nn.Sequential(nn.ReLU(), nn.Linear(64, 8))



            def forward(self, x):

                return self.net4(self.net3(self.net2(self.net1(x))))



        class FakeMPModel(torch.nn.Module):

            def __init__(self) -> None:

                super().__init__()

                torch.manual_seed(0)

                self.dense = FSDP(DenseModel().cuda(), use_orig_params=True)

                if dist.get_rank() == 0:

                    self.sparse0 = nn.Sequential(nn.Linear(8, 8), nn.ReLU())

                else:

                    self.sparse1 = nn.Sequential(nn.Linear(8, 8), nn.ReLU())



            def forward(self, x):

                if dist.get_rank() == 0:

                    sparse = self.sparse0(x)

                else:

                    sparse = self.sparse1(x)

                dist.all_reduce(sparse)

                return self.dense(sparse)



        models = [FakeMPModel().cuda(), FakeMPModel().cuda()]

        optims = [

            torch.optim.Adam(models[0].parameters(), lr=1e-2),

            _NamedOptimizer(

                models[1].named_parameters(),

                torch.optim.Adam,

                [{"params": models[1].parameters()}],

                models[1],

                lr=1e-2,

            ),

        ]

        state_dicts = []



                                                                   

        batch = torch.rand(5, 8, device=torch.device("cuda"))

        for model, optim in zip(models, optims):

                                           

            for param in model.parameters():

                if param.requires_grad:

                    t = torch.zeros_like(param)

                    param.grad = torch.autograd.Variable(t)

            optim.step()

            loss = model(batch).sum()

            loss.backward()

            optim.step()

            state_dicts.append(deepcopy(FSDP.optim_state_dict(model, optim)))



        self._check_same_param_groups(

            state_dicts[0], state_dicts[1], check_same_param_keys=False

        )

        self._check_same_state(

            state_dicts[0], state_dicts[1], check_same_param_keys=True

        )



                                            

        for _ in range(5):

            batch = torch.rand(5, 8).cuda()

            loss = models[1](batch).sum()

            loss.backward()

            optims[1].step()



                                                                    

        state_dict_to_load = FSDP.optim_state_dict_to_load(

            models[1], optims[1], state_dicts[1], is_named_optimizer=True

        )

        optims[1].load_state_dict(state_dict_to_load)

        state_dicts[1] = FSDP.optim_state_dict(models[1], optims[1])



        self._check_same_param_groups(

            state_dicts[0], state_dicts[1], check_same_param_keys=False

        )

        self._check_same_state(

            state_dicts[0], state_dicts[1], check_same_param_keys=True

        )



    @skip_if_lt_x_gpu(2)

    def test_optim_state_without_param_groups(self):

        class SimpleModel(torch.nn.Module):

            def __init__(self) -> None:

                super().__init__()

                torch.manual_seed(0)

                self.net1 = nn.Sequential(nn.Linear(2, 4), nn.ReLU())



            def forward(self, x):

                return self.net1(x)



        model = FSDP(SimpleModel().cuda())

        optim = torch.optim.Adam(model.parameters(), lr=1e-2)



                                                                                                   

        batch = torch.rand(3, 2, device=torch.device("cuda"))

        for param in model.parameters():

            if param.requires_grad:

                t = torch.zeros_like(param)

                param.grad = torch.autograd.Variable(t)

        optim.step()

        loss = model(batch).sum()

        loss.backward()



        original_osd = deepcopy(optim.state_dict())

        original_osd_no_param_groups = deepcopy(original_osd)

                                                                

        original_param_groups = deepcopy(

            original_osd_no_param_groups.pop("param_groups")

        )

                                                      

        original_fsdp_optim_state_dict = deepcopy(

            FSDP.optim_state_dict(

                model, optim, optim_state_dict=original_osd_no_param_groups

            )

        )

                                                                             

        self.assertEqual(None, original_fsdp_optim_state_dict.get("param_groups"))



                                                             

        for param in model.parameters():

            if param.requires_grad:

                t = torch.zeros_like(param)

                param.grad = torch.autograd.Variable(t)

        optim.step()

        loss = model(batch).sum()

        loss.backward()



        state_dict_to_load = FSDP.optim_state_dict_to_load(

            model, optim, original_fsdp_optim_state_dict

        )

                                                                                            

        state_dict_to_load["param_groups"] = original_param_groups

        optim.load_state_dict(state_dict_to_load)

        self.assertEqual(original_osd, optim.state_dict())



        fsdp_optim_state = FSDP.optim_state_dict(model, optim)

        self._check_same_state(

            original_fsdp_optim_state_dict, fsdp_optim_state, check_same_param_keys=True

        )

        self.assertEqual(original_param_groups, optim.state_dict()["param_groups"])



    @skip_if_lt_x_gpu(2)

    def test_with_empty_optimizer_state(self):

        model = FSDP(TestDummyModel().cuda())

        optim = torch.optim.Adam(model.parameters(), lr=1e-2)

        state_dict = optim.state_dict()

        gathered_state_dict = FSDP.optim_state_dict(model, optim)

        self.assertEqual(gathered_state_dict["state"], state_dict["state"])



    def _test_load_optim_state_with_optim_state_dict(

        self,

        model_class: _ModelClass,

        state_dict_settings: StateDictSettings,

        use_multiple_param_groups: bool,

        halve_world_size: bool,

        use_diff_optim_inputs: bool,

        num_iters: int,

        **new_model_kwargs,

    ):

        

        initializer = self._model_class[model_class]



                                                                              

        model1, optim1, _ = initializer(

            wrap=True,

            use_multiple_param_groups=use_multiple_param_groups,

        )

        FSDP.set_state_dict_type(

            model1,

            state_dict_settings.state_dict_type,

            state_dict_settings.state_dict_config,

            state_dict_settings.optim_state_dict_config,

        )

        self._step_model(model1, optim1, num_iters=num_iters)

        fsdp_osd1 = FSDP.optim_state_dict(model1, optim1)

        if halve_world_size:

                                                               

            new_group_ranks = [r for r in range(self.world_size) if r % 2 == 0]

            new_group = dist.new_group(ranks=new_group_ranks)

            if self.rank not in new_group_ranks:

                return

        else:

                                                                

            new_group = dist.distributed_c10d._get_default_group()

                                                                           

                                                         

        model2, optim2, _ = initializer(

            wrap=True,

            group=new_group,

            use_multiple_param_groups=use_multiple_param_groups,

            use_diff_optim_inputs=use_diff_optim_inputs,

            **new_model_kwargs,                                         

        )

        FSDP.set_state_dict_type(

            model2,

            state_dict_settings.state_dict_type,

            state_dict_settings.state_dict_config,

            state_dict_settings.optim_state_dict_config,

        )

        self._step_model(model2, optim2, num_iters=num_iters)

        fsdp_osd2 = FSDP.optim_state_dict(model2, optim2, group=new_group)

                                                                        

                                                                              

                             

        sharded_osd2 = FSDP.optim_state_dict_to_load(

            model2, optim2, fsdp_osd2, group=new_group

        )



                                                                                

                                                                             

                                

        local_osd2 = optim2.state_dict()

        self._check_same_param_groups(

            sharded_osd2,

            local_osd2,

            check_same_param_keys=True,

        )

        self._check_same_state(

            sharded_osd2,

            local_osd2,

            check_same_param_keys=True,

        )

                                                                                 

                                                                           

                                    

        sharded_osd1 = FSDP.optim_state_dict_to_load(

            model2, optim2, fsdp_osd1, group=new_group

        )

        self._check_same_param_groups(

            sharded_osd1,

            local_osd2,

            check_same_param_keys=True,

        )

        self._check_same_state(

            sharded_osd1,

            local_osd2,

            check_same_param_keys=True,

        )

                                                                            

        optim2.load_state_dict(sharded_osd2)

        self._step_model(model2, optim2, num_iters=num_iters)



    @skip_if_lt_x_gpu(2)

    def test_interface_arguments(self):

        model = FSDP(TestDummyModel().cuda())

        optim = torch.optim.Adam(model.parameters(), lr=1e-2)



        def step():

            loss = model(model.get_input())

            loss.backward(loss)

            optim.step()



        step()

        original_osd = deepcopy(optim.state_dict())

        osd = FSDP.optim_state_dict(model, optim, optim_state_dict=original_osd)

        self._check_same_state(

            FSDP.optim_state_dict(model, optim), osd, check_same_param_keys=True

        )

        step()



        FSDP.optim_state_dict_to_load(model, optim, osd, load_directly=True)

        self._check_same_state(

            optim.state_dict(), original_osd, check_same_param_keys=True

        )



                                   

        osd = FSDP.optim_state_dict(model, optim, optim_state_dict=original_osd)

        for state in osd["state"].values():

            for s in state.values():

                self.assertFalse(isinstance(s, ShardedTensor))

                self.assertFalse(s.is_cuda)



                                                        

        with FSDP.state_dict_type(

            model,

            StateDictType.SHARDED_STATE_DICT,

            ShardedStateDictConfig(),

            ShardedOptimStateDictConfig(offload_to_cpu=False),

        ):

            osd = FSDP.optim_state_dict(model, optim, optim_state_dict=original_osd)

            for state in osd["state"].values():

                for s in state.values():

                    if s.dim() == 0:

                        continue

                    self.assertTrue(isinstance(s, ShardedTensor))

                    if s._local_shards[0]:

                        self.assertTrue(s._local_shards[0].tensor.is_cuda)



                                              

        with FSDP.state_dict_type(

            model,

            StateDictType.FULL_STATE_DICT,

            FullStateDictConfig(),

            FullOptimStateDictConfig(

                offload_to_cpu=True,

                rank0_only=True,

            ),

        ):

            osd = FSDP.optim_state_dict(model, optim, optim_state_dict=original_osd)

            if dist.get_rank() > 0:

                self.assertEqual(osd, {})

            else:

                for state in osd["state"].values():

                    for s in state.values():

                        if s.dim() == 0:

                            continue

                        self.assertFalse(s.is_cuda)

                        self.assertFalse(isinstance(s, ShardedTensor))



    @skip_if_lt_x_gpu(2)

    def test_state_dict_with_none_tensor_state(self):

        def _run_test(use_orig_params, optimizer_has_tensor_state):

            model = FSDP(TestDummyModel().cuda(), use_orig_params=use_orig_params)

            optimizer_cls = (

                torch.optim.Adam if optimizer_has_tensor_state else torch.optim.SGD

            )

            optim = optimizer_cls(model.parameters(), lr=1e-2)



            def step():

                loss = model(model.get_input())

                loss.backward(loss)

                optim.step()



            step()

            original_osd = deepcopy(optim.state_dict())

            for state in original_osd["state"].values():

                                      

                state["value1"] = 2.74

                state["value2"] = None



            osd = FSDP.optim_state_dict(model, optim, optim_state_dict=original_osd)

            osd_to_load = FSDP.optim_state_dict_to_load(model, optim, osd)

            for state in osd_to_load["state"].values():

                self.assertEqual(state["value1"], 2.74)

                self.assertEqual(state["value2"], None)



        self.run_subtests(

            {

                "use_orig_params": [False, True],

                "optimizer_has_tensor_state": [False, True],

            },

            _run_test,

        )



    @skip_if_lt_x_gpu(2)

    def test_with_no_shard(self):

        def _run_test(use_orig_params: bool) -> None:

            model = FSDP(

                TestDummyModel().cuda(),

                sharding_strategy=ShardingStrategy.NO_SHARD,

                use_orig_params=use_orig_params,

            )

            optim = torch.optim.Adam(model.parameters(), lr=1e-2)



            def step():

                loss = model(model.get_input())

                loss.backward(loss)

                optim.step()



            step()



            original_osd = deepcopy(optim.state_dict())



            osd = FSDP.optim_state_dict(model, optim)

            osd_to_load = FSDP.optim_state_dict_to_load(model, optim, osd)

            optim.load_state_dict(osd_to_load)



            new_osd = optim.state_dict()



            self.assertEqual(original_osd, new_osd)



        self.run_subtests({"use_orig_params": [False, True]}, _run_test)



    @skip_if_lt_x_gpu(2)

    def test_no_grad(self):

        model = TestDummyModel(no_grad=True).cuda()

        fsdp_model = FSDP(deepcopy(model), use_orig_params=True)

        fsdp_optim = torch.optim.Adam(fsdp_model.parameters(), lr=1e-2)



        for i in range(5):

            if i % 2 == 1:

                fsdp_model.net1[0].weight.requires_grad = True

                fsdp_model.net1[0].bias.requires_grad = True

            else:

                fsdp_model.net1[0].weight.requires_grad = False

                fsdp_model.net1[0].bias.requires_grad = False

            batch = fsdp_model.get_input()

            loss = fsdp_model(batch).sum()

            loss.backward()

            fsdp_optim.step()

            orig_state_dict = deepcopy(fsdp_optim.state_dict())

            FSDP.optim_state_dict(fsdp_model, fsdp_optim)

            FSDP.optim_state_dict_to_load(

                fsdp_model,

                fsdp_optim,

                FSDP.optim_state_dict(fsdp_model, fsdp_optim),

                load_directly=True,

            )



            self._check_same_state(

                fsdp_optim.state_dict(),

                orig_state_dict,

                check_same_param_keys=True,

            )





instantiate_parametrized_tests(TestFSDPOptimState)



if __name__ == "__main__":

    run_tests()

