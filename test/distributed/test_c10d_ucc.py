                                   



import copy

import logging

import math

import operator

import os

import random

import sys

import tempfile

from functools import reduce



import torch

import torch.distributed as c10d





if not c10d.is_available() or not c10d.is_ucc_available():

    print("c10d UCC not available, skipping tests", file=sys.stderr)

    sys.exit(0)



import test_c10d_common

from test_c10d_common import (

    gpus_for_rank,

    ModuleForDdpCommHook,

    SparseGradientModule,

    Task,

)



import torch.distributed as dist

import torch.nn.functional as F

import torch.testing._internal.common_utils as common

from torch import nn

from torch.nn.parallel import DistributedDataParallel

from torch.testing._internal.common_distributed import (

    MultiProcessTestCase,

    requires_ucc,

    skip_if_lt_x_gpu,

    verify_ddp_error_logged,

)

from torch.testing._internal.common_utils import (

    retry_on_connect_failures,

    run_tests,

    skip_but_pass_in_sandcastle,

    TestCase,

)





def simple_reduce_tests(rank, world_size):

    tests = [

        (

            c10d.ReduceOp.SUM,

            torch.tensor([rank + 1.0]),

            torch.tensor([float(world_size * (world_size + 1) / 2)]),

        ),

        (

            c10d.ReduceOp.PRODUCT,

            torch.tensor([rank + 1.0]),

            torch.tensor([float(math.factorial(world_size))]),

        ),

        (

            c10d.ReduceOp.MIN,

            torch.tensor([rank + 1.0]),

            torch.tensor([1.0]),

        ),

        (

            c10d.ReduceOp.MAX,

            torch.tensor([rank + 1.0]),

            torch.tensor([world_size]),

        ),

    ]



                              

                                                             

                                          

    for i in range(4):

        vin = rank | (1 << i)

        vout = 1 << i

        tests.append(

            (

                c10d.ReduceOp.BAND,

                torch.tensor([vin], dtype=torch.int32),

                torch.tensor([vout], dtype=torch.int32),

            ),

        )



                             

                                                                     

                                                         

    for i in range(1, 5):

        vin = reduce(operator.or_, [rank * i + j for j in range(i)])

        vout = reduce(operator.or_, range(world_size * i))

        tests.append(

            (

                c10d.ReduceOp.BOR,

                torch.tensor([vin], dtype=torch.int32),

                torch.tensor([vout], dtype=torch.int32),

            ),

        )



                             

                                                                     

                                                          

    for i in range(1, 5):

        vin = reduce(operator.xor, [rank * i + j for j in range(i)])

        vout = reduce(operator.xor, range(world_size * i))

        tests.append(

            (

                c10d.ReduceOp.BXOR,

                torch.tensor([vin], dtype=torch.int32),

                torch.tensor([vout], dtype=torch.int32),

            ),

        )



    return tests





class RendezvousEnvTest(TestCase):

    @requires_ucc()

    @retry_on_connect_failures

    def test_logging_init(self):

        os.environ["WORLD_SIZE"] = "1"

        os.environ["MASTER_ADDR"] = "127.0.0.1"

        os.environ["MASTER_PORT"] = str(common.find_free_port())

        os.environ["RANK"] = "0"



        previous_handlers = logging.root.handlers



        c10d.init_process_group(backend="ucc", init_method="env://")



        current_handlers = logging.root.handlers

        self.assertEqual(len(previous_handlers), len(current_handlers))

        for current, previous in zip(current_handlers, previous_handlers):

            self.assertEqual(current, previous)



        c10d.destroy_process_group()





class TimeoutTest(test_c10d_common.AbstractTimeoutTest, TestCase):

    @requires_ucc()

    @retry_on_connect_failures

    def test_default_store_timeout_ucc(self):

        self._test_default_store_timeout("ucc")





class ProcessGroupUCCTest(MultiProcessTestCase):

    def _create_process_group_ucc(self):

        store = c10d.FileStore(self.file_name, self.world_size)

        return c10d.ProcessGroupUCC(store, self.rank, self.world_size)



    def setUp(self):

        super().setUp()

        self._spawn_processes()



    def tearDown(self):

        super().tearDown()

        try:

            os.remove(self.file_name)

        except OSError:

            pass



    @requires_ucc()

    def test_empty_tensors(self):

        pg = self._create_process_group_ucc()



        xs = [torch.FloatTensor([])]

        fut = pg.broadcast(xs).get_future()

        fut.wait()

        output = fut.value()

        self.assertEqual(0, output[0].numel())

        self.assertEqual(xs[0], output[0], exact_dtype=False)



                                   



    def _test_broadcast_basics(self, fn):

        pg = self._create_process_group_ucc()



        def broadcast(xs, rootRank, rootTensor):

            opts = c10d.BroadcastOptions()

            opts.rootRank = rootRank

            opts.rootTensor = rootTensor

            fut = pg.broadcast(xs, opts).get_future()

            fut.wait()

            return fut.value()



                                 

        for i in range(self.world_size):

                                     

            x = fn(torch.tensor([self.rank]))

            output = broadcast([x], i, 0)

            self.assertEqual(torch.tensor([i]), output[0], exact_dtype=False)



                                                                     



                                              

        x = torch.tensor([self.rank + 1.0])

        fut = pg.broadcast(x, root=0).get_future()

        fut.wait()

        result = fut.value()

        self.assertEqual(torch.tensor([1.0]), result[0])



    @requires_ucc()

    def test_broadcast_basics(self):

        self._test_broadcast_basics(lambda t: t.clone())



                                                        



    def _test_allreduce_basics(self, fn):

        pg = self._create_process_group_ucc()



                            

        tests = simple_reduce_tests(self.rank, self.world_size)

        for op, input, expected in tests:

            opts = c10d.AllreduceOptions()

            opts.reduceOp = op

            tensor = fn(input)

            fut = pg.allreduce([tensor], opts).get_future()

            fut.wait()

            result = fut.value()

            self.assertEqual(expected, result[0], exact_dtype=False)



                                                                 



                                                                      

        x = fn(torch.tensor([self.rank + 1.0]))

        fut = pg.allreduce(x).get_future()

        fut.wait()

        result = fut.value()

        self.assertEqual(

            torch.tensor([float(self.world_size * (self.world_size + 1) / 2)]),

            result[0],

        )



    @requires_ucc()

    def test_allreduce_basics(self):

        self._test_allreduce_basics(lambda t: t.clone())



                                                        



    def _test_allgather_basics(self, fn):

        pg = self._create_process_group_ucc()



                                                                                                       

        for n in [1]:

            input = [fn(torch.tensor([n * self.rank + i])) for i in range(n)]

            output = [

                [fn(torch.tensor([-1])) for _ in range(n * self.world_size)]

                for _ in range(n)

            ]

            expected_output = [

                [fn(torch.tensor([i])) for i in range(n * self.world_size)]

                for _ in range(n)

            ]

            fut = pg.allgather(output, input).get_future()

            fut.wait()

            result = fut.value()

            if n == 1:

                result = [result]

            self.assertEqual(expected_output, result)



    def test_allgather_basics(self):

        self._test_allgather_basics(lambda t: t.clone())



    def _test_reduce_basics(self, fn):

        pg = self._create_process_group_ucc()

        for op, input, output in simple_reduce_tests(self.rank, self.world_size):

            for root in range(self.world_size):

                opts = c10d.ReduceOptions()

                opts.reduceOp = op

                opts.rootRank = root

                tmp = fn(input)

                fut = pg.reduce([tmp], opts).get_future()

                fut.wait()

                result = fut.value()

                if root == self.rank:

                    self.assertEqual(output, result[0], exact_dtype=False)



    @requires_ucc()

    def test_reduce_basics(self):

        self._test_reduce_basics(lambda t: t.clone())



                                                     



    @requires_ucc()

    def test_send_recv_all_to_all(self):

        pg = self._create_process_group_ucc()



                                              

        inputs = [torch.tensor([self.rank]) for _ in range(self.world_size)]

        outputs = [torch.tensor([-1]) for _ in range(self.world_size)]



                     

        send_work = []

        for i in range(self.world_size):

            if i == self.rank:

                continue

            send_work.append(pg.send([inputs[i]], i, 0))



                     

        recv_work = []

        for i in range(self.world_size):

            if i == self.rank:

                continue

            recv_work.append(pg.recv([outputs[i]], i, 0))



                                    

        for work in send_work:

            work.wait()

            self.assertTrue(work.is_completed())



                                    

        for work in recv_work:

            work.wait()

            self.assertTrue(work.is_completed())



                                                                                

        for i in range(self.world_size):

            if i == self.rank:

                continue

            self.assertEqual(torch.tensor([i]), outputs[i])



                                                                                           

    @skip_but_pass_in_sandcastle("fails with numerical mismatch, skip for now")

    @requires_ucc()

    def test_barrier_implies_wait(self):

        pg = self._create_process_group_ucc()



                                       

        size = (100, 100)

        num = 16

        tensors = [torch.full(size, float(i)) for i in range(num)]

        for tensor in tensors:

                                                 

            pg.allreduce(tensor)



                                                               

        pg.barrier().get_future().wait()



        for i, tensor in enumerate(tensors):

            self.assertEqual(torch.full(size, float(i * self.world_size)), tensor)



    @requires_ucc()

    def _test_reduce_scatter_base_basics(self, fn):

        pg = self._create_process_group_ucc()

        n = self.world_size

        input = fn(torch.ones(n, n, 10) * (self.rank + 1.0))

        output = fn(torch.zeros(10))

        expected_output = fn(torch.ones(10) * (n + 1) * n / 2)

        fut = pg._reduce_scatter_base(output, input).get_future()

        fut.wait()

        result = fut.value()

        self.assertEqual(result[0], expected_output)



    def test_reduce_scatter_base_basics(self):

        self._test_reduce_scatter_base_basics(lambda t: t.clone())





class DistributedDataParallelTest(

    test_c10d_common.CommonDistributedDataParallelTest, MultiProcessTestCase

):

    def setUp(self):

        super().setUp()

        self._spawn_processes()



    def _get_process_group(self):

        store = self._get_store()

        c10d.init_process_group(

            "ucc", store=store, rank=self.rank, world_size=self.world_size

        )

        return c10d.distributed_c10d._get_default_group()



    def _test_ucc_backend(

        self, devices, device_ids, multi_device=False, gradient_as_bucket_view=False

    ):

        process_group = self._get_process_group()

        self._test_ddp_with_process_group(

            process_group, devices, device_ids, multi_device, gradient_as_bucket_view

        )



    @requires_ucc()

    def test_ucc_backend_cpu_module(self):

        self._test_ucc_backend([torch.device("cpu")], None)



    @requires_ucc()

    def test_ucc_backend_cpu_module_grad_is_view(self):

        self._test_ucc_backend(

            [torch.device("cpu")], None, gradient_as_bucket_view=True

        )



    @requires_ucc()

    @skip_if_lt_x_gpu(2)

    def test_ucc_backend_1gpu_module_device_ids_integer_list(self):

        int_devices = gpus_for_rank(self.world_size)[self.rank][:1]

        devices = [torch.device("cuda:" + str(i)) for i in int_devices]

        self._test_ucc_backend(devices, int_devices)



    @requires_ucc()

    @skip_if_lt_x_gpu(2)

    def test_ucc_backend_1gpu_module_device_ids_torch_device_list(self):

        int_devices = gpus_for_rank(self.world_size)[self.rank][:1]

        devices = [torch.device("cuda:" + str(i)) for i in int_devices]

        self._test_ucc_backend(devices, devices)



                                                                         

                                                                         

    @skip_but_pass_in_sandcastle(

        "requires broadcast coalesced, which is not supported by ucc currently"

    )

    @requires_ucc()

    @skip_if_lt_x_gpu(4)

    def test_ucc_backend_2gpu_module(self):

        int_devices = gpus_for_rank(self.world_size)[self.rank][:2]

        devices = [torch.device("cuda:" + str(i)) for i in int_devices]

        self._test_ucc_backend(devices, None, multi_device=True)



    @skip_but_pass_in_sandcastle(

        "requires broadcast coalesced, which is not supported by ucc currently"

    )

    @requires_ucc()

    @skip_if_lt_x_gpu(8)

    def test_ucc_backend_4gpu_module(self):

        int_devices = gpus_for_rank(self.world_size)[self.rank][:4]

        devices = [torch.device("cuda:" + str(i)) for i in int_devices]

        self._test_ucc_backend(devices, None, multi_device=True)



    def _test_global_local_unused_params_grad(

        self, gradient_as_bucket_view=False, static_graph=False

    ):

        



        class GlobalLocalUnusedParamModule(nn.Module):

            def __init__(self) -> None:

                super().__init__()

                self.t0 = Task()

                self.t1 = Task()

                self.task_unused = Task()



            def task_parameters(self):

                return (self.t0.p, self.t1.p, self.task_unused.p)



            def forward(self, x, rank):

                return self.t0(x) if rank == 0 else self.t1(x)



        def run_and_verify_grad(model):

                         

            output = model(8, self.rank)



                                                                       

            t0_p, t1_p, task_unused_p = model.module.task_parameters()

            self.assertIsNone(t0_p.grad)

            self.assertIsNone(t1_p.grad)

            self.assertIsNone(task_unused_p.grad)



                          

            output.mean().backward()



                                                                                 

                                                                                

            self.assertIsNotNone(t0_p.grad)

            self.assertIsNotNone(t1_p.grad)

            self.assertIsNone(task_unused_p.grad)



        process_group = self._get_process_group()



                     

        cpu_model = DistributedDataParallel(

            GlobalLocalUnusedParamModule().cpu(),

            process_group=process_group,

            find_unused_parameters=True,

            gradient_as_bucket_view=gradient_as_bucket_view,

            static_graph=static_graph,

        )

        run_and_verify_grad(cpu_model)



                     

        device_id = gpus_for_rank(self.world_size)[self.rank][0]

        gpu_model = DistributedDataParallel(

            GlobalLocalUnusedParamModule().to(device_id),

            device_ids=[device_id],

            process_group=process_group,

            find_unused_parameters=True,

            gradient_as_bucket_view=gradient_as_bucket_view,

            static_graph=static_graph,

        )

        run_and_verify_grad(gpu_model)



                     

    @skip_but_pass_in_sandcastle("times out")

    @requires_ucc()

    @skip_if_lt_x_gpu(2)

    def test_global_local_unused_params_grad(self):

        self._test_global_local_unused_params_grad()



                     

    @skip_but_pass_in_sandcastle("times out")

    @requires_ucc()

    @skip_if_lt_x_gpu(2)

    def test_global_local_unused_params_grad_with_grad_is_view(self):

        self._test_global_local_unused_params_grad(gradient_as_bucket_view=True)



                     

    @skip_but_pass_in_sandcastle("times out")

    @requires_ucc()

    @skip_if_lt_x_gpu(2)

    def test_global_local_unused_params_grad_with_static_graph(self):

        self._test_global_local_unused_params_grad(static_graph=True)



                     

    @skip_but_pass_in_sandcastle("times out")

    @requires_ucc()

    @skip_if_lt_x_gpu(2)

    def test_find_unused_parameters_when_unused_parameters_empty(self):

        



        class FindUnusedParamModule(nn.Module):

            def __init__(self) -> None:

                super().__init__()

                self.t0 = Task()

                self.t1 = Task()



            def task_parameters(self):

                return (self.t0.p, self.t1.p)



            def forward(self, x, rank):

                return self.t1(self.t0(x)) if rank == 0 else self.t1(x)



        def run_and_verify_grad(model):

                         

            output = model(8, self.rank)



                                                                       

            [self.assertIsNone(t_p.grad) for t_p in model.module.task_parameters()]



                          

            output.mean().backward()



                                                                                 

            [self.assertIsNotNone(t_p.grad) for t_p in model.module.task_parameters()]



        process_group = self._get_process_group()



                     

        cpu_model = DistributedDataParallel(

            FindUnusedParamModule().cpu(),

            process_group=process_group,

            find_unused_parameters=True,

        )

        run_and_verify_grad(cpu_model)



                     

        device_id = gpus_for_rank(self.world_size)[self.rank][0]

        gpu_model = DistributedDataParallel(

            FindUnusedParamModule().to(device_id),

            device_ids=[device_id],

            process_group=process_group,

            find_unused_parameters=True,

        )

        run_and_verify_grad(gpu_model)



    @requires_ucc()

    def test_ignored_output(self):

        

        process_group = self._get_process_group()



        class IgnoredOutput(nn.Module):

            def __init__(self) -> None:

                super().__init__()

                self.fc1 = nn.Linear(2, 10, bias=False)

                self.fc2 = nn.Linear(10, 4, bias=False)

                self.relu = nn.ReLU()



            def forward(self, x):

                x = self.relu(self.fc1(x))

                x = self.relu(self.fc2(x))

                return F.softmax(x, dim=1)



        model = DistributedDataParallel(

            IgnoredOutput().float(),

            process_group=process_group,

        )



        batch_size = 4

        criterion = nn.CrossEntropyLoss()

        input = torch.rand([batch_size, 2], dtype=torch.float)

        target = torch.LongTensor([random.randrange(4) for _ in range(batch_size)])



                                                          

        for _ in range(4):

            output = model(input)

            del output



                                                       

        for _ in range(4):

            output = model(input)

            loss = criterion(output, target)

            loss.backward()



    @requires_ucc()

    def test_ignored_output_with_unused_parameters(self):

        

        process_group = self._get_process_group()



        class IgnoredOutputWithUnusedParameters(nn.Module):

            def __init__(self) -> None:

                super().__init__()

                self.fc1 = nn.Linear(2, 10, bias=False)

                self.fc2 = nn.Linear(10, 4, bias=False)

                self.fc3 = nn.Linear(4, 4, bias=False)

                self.relu = nn.ReLU()



            def forward(self, x):

                x = self.relu(self.fc1(x))

                x = self.relu(self.fc2(x))

                return F.softmax(x, dim=1)



        model = DistributedDataParallel(

            IgnoredOutputWithUnusedParameters().float(),

            process_group=process_group,

            find_unused_parameters=True,

        )



        batch_size = 4

        criterion = nn.CrossEntropyLoss()

        input = torch.rand([batch_size, 2], dtype=torch.float)

        target = torch.LongTensor([random.randrange(4) for _ in range(batch_size)])



                                                          

        for _ in range(4):

            output = model(input)

            del output



                                                       

        for _ in range(4):

            output = model(input)

            loss = criterion(output, target)

            loss.backward()



    def _run_and_verify_sparse_gradients(self, vanilla_model, ddp_model):

        mult = 2

        batch_size = mult * self.world_size

        criterion = nn.CrossEntropyLoss()

        input = torch.randint(0, 10, [batch_size, 2])

        target = torch.randint(0, 10, [batch_size])



                                                              

        criterion(vanilla_model(input), target).backward()



                                                              

        partial_input = input.split(mult)[self.rank]

        partial_target = target.split(mult)[self.rank]

        criterion(ddp_model(partial_input), partial_target).backward()



                                                           

        vanilla_parameter = next(vanilla_model.parameters())

        ddp_parameter = next(ddp_model.parameters())

        self.assertEqual(

            vanilla_parameter.grad.coalesce(), ddp_parameter.grad.coalesce()

        )



    @requires_ucc()

    @skip_if_lt_x_gpu(2)

    def test_save_load_checkpoint(self):

        dist.init_process_group(

            "ucc",

            init_method=f"file://{self.file_name}",

            world_size=self.world_size,

            rank=self.rank,

        )



        class TestModel(nn.Module):

            def __init__(self) -> None:

                super().__init__()

                self.fc1 = nn.Linear(2, 10, bias=False)

                self.fc2 = nn.Linear(10, 4, bias=False)

                self.relu = nn.ReLU()



            def forward(self, x):

                x = self.relu(self.fc1(x))

                x = self.relu(self.fc2(x))

                return F.softmax(x, dim=1)



        def train_loop(model, optimizer, iterations):

            for _ in range(iterations):

                optimizer.zero_grad()

                output = model(input)

                loss = criterion(output, target)

                loss.backward()

                optimizer.step()



        device_id = gpus_for_rank(self.world_size)[self.rank][0]



        model_withload = TestModel().float().to(device_id)

        model_withoutload = TestModel().float().to(device_id)



        ddp_withload = DistributedDataParallel(

            model_withload,

            device_ids=[device_id],

        )

        ddp_withoutload = DistributedDataParallel(

            model_withoutload,

            device_ids=[device_id],

        )



                                                                                                                                

        for p in ddp_withload.parameters():

            with torch.no_grad():

                p.zero_()

        for p in model_withload.parameters():

            with torch.no_grad():

                p.zero_()

        for p in ddp_withoutload.parameters():

            with torch.no_grad():

                p.zero_()



        batch_size = 4

        criterion = nn.CrossEntropyLoss()



        optimizer_withload = torch.optim.SGD(ddp_withload.parameters(), lr=0.001)

        optimizer_non_ddp_withload = torch.optim.SGD(

            model_withload.parameters(), lr=0.001

        )

        optimizer_withoutload = torch.optim.SGD(ddp_withoutload.parameters(), lr=0.001)



        input = torch.rand([batch_size, 2], dtype=torch.float).to(device_id)

        target = torch.LongTensor([random.randrange(4) for _ in range(batch_size)]).to(

            device_id

        )



                                                                         

        train_loop(ddp_withload, optimizer_withload, 3)



                                                                                                    

        checkpoint_path = tempfile.gettempdir() + "/model.checkpoint"

        if self.rank == 0:

            torch.save(ddp_withload.state_dict(), checkpoint_path)



        dist.barrier()

        map_location = {"cuda:0": f"cuda:{self.rank:d}"}

        ddp_state_dict = torch.load(checkpoint_path, map_location=map_location)



        for model in [ddp_withload, model_withload]:

            for p in model.parameters():

                with torch.no_grad():

                    p.zero_()

        ddp_withload.load_state_dict(ddp_state_dict)

                                                                                                 

        torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(

            ddp_state_dict, "module."

        )

        model_withload.load_state_dict(ddp_state_dict)



        train_loop(ddp_withload, optimizer_withload, 3)

        train_loop(model_withload, optimizer_non_ddp_withload, 3)



                                                                                   

        train_loop(ddp_withoutload, optimizer_withoutload, 6)



        for p_withload, p_withoutload, p_non_ddp_withload in zip(

            ddp_withload.parameters(),

            ddp_withoutload.parameters(),

            model_withload.parameters(),

        ):

            self.assertEqual(p_withload, p_withoutload)

            self.assertEqual(p_non_ddp_withload, p_withoutload)



    def _test_sparse_gradients(self, gradient_as_bucket_view=False):

        process_group = self._get_process_group()



                                                                              

        torch.manual_seed(1337)



        vanilla_model = SparseGradientModule()

        ddp_model = DistributedDataParallel(

            copy.deepcopy(vanilla_model),

            process_group=process_group,

            gradient_as_bucket_view=gradient_as_bucket_view,

        )



        self._run_and_verify_sparse_gradients(vanilla_model, ddp_model)



                                                       

    @skip_but_pass_in_sandcastle("backward pass: input tensor has to be dense")

    @requires_ucc()

    def test_sparse_gradients(self):

        self._test_sparse_gradients()



                                                       

    @skip_but_pass_in_sandcastle("backward pass: input tensor has to be dense")

    @requires_ucc()

    def test_sparse_gradients_grad_is_view(self):

        self._test_sparse_gradients(gradient_as_bucket_view=True)



    @requires_ucc()

    def test_ddp_comm_hook_future_passing_cpu(self):

        

        process_group = self._get_process_group()



                     

        cpu_model = DistributedDataParallel(

            ModuleForDdpCommHook().cpu(), process_group=process_group

        )



                                         

        cpu_model.register_comm_hook(None, self._simple_hook)



                                                                          

                                                                         

        self._run_and_verify_hook(cpu_model, 8, 2 * torch.ones(2, 2))



    def _gpu_model_with_ddp_comm_hook(

        self, process_group, hook=None, gradient_as_bucket_view=False, state=None

    ):

        device_id = gpus_for_rank(self.world_size)[self.rank][0]

        gpu_model = DistributedDataParallel(

            ModuleForDdpCommHook().to(device_id),

            device_ids=[device_id],

            process_group=process_group,

            gradient_as_bucket_view=gradient_as_bucket_view,

        )



                                                   

        if hook is not None:

            gpu_model.register_comm_hook(state, hook)



        return gpu_model



    @requires_ucc()

    @skip_if_lt_x_gpu(2)

    def test_ddp_comm_hook_future_passing_gpu_ucc(self):

        

        process_group = self._get_process_group()



                                                    

        gpu_model = self._gpu_model_with_ddp_comm_hook(process_group, self._simple_hook)



                                                                                        

                                                                         

        self._run_and_verify_hook(gpu_model, 8, 2 * torch.ones(2, 2))



    @requires_ucc()

    def test_ddp_invalid_comm_hook_init(self):

        

        process_group = self._get_process_group()



        model = DistributedDataParallel(

            ModuleForDdpCommHook(), process_group=process_group

        )



        with self.assertRaisesRegex(TypeError, "Communication hook must be callable."):

            model.register_comm_hook(state=None, hook=1)



        with self.assertRaisesRegex(

            ValueError, "bucket annotation should be dist.GradBucket."

        ):



            def comm_hook(

                state: object, bucket: int

            ) -> torch.futures.Future[torch.Tensor]:

                return torch.futures.Future()



            model.register_comm_hook(state=None, hook=comm_hook)



    @requires_ucc()

    def test_ddp_invalid_comm_hook_return_type(self):

        

        process_group = self._get_process_group()



        model = DistributedDataParallel(

            ModuleForDdpCommHook(), process_group=process_group

        )



        expected_err = (

            "Communication hook: return annotation should be torch.futures.Future"

        )

        with self.assertRaisesRegex(

            ValueError,

            expected_err,

        ):



            def comm_hook(state: object, bucket: dist.GradBucket) -> int:

                return torch.futures.Future()



            model.register_comm_hook(state=None, hook=comm_hook)



        verify_ddp_error_logged(model, expected_err)



        with self.assertRaisesRegex(

            RuntimeError,

            "callback must return a torch.futures.Future object, but got",

        ):



            def comm_hook(state: object, bucket: dist.GradBucket):

                return 1



            model.register_comm_hook(state=None, hook=comm_hook)



                         

            output = model(8, self.rank)



                          

            output.mean().backward()



    @requires_ucc()

    def test_ddp_comm_hook_register_just_once(self):

        

        process_group = self._get_process_group()



        model = DistributedDataParallel(

            ModuleForDdpCommHook(), process_group=process_group

        )



        def dummy_hook(state, bucket):

            fut = torch.futures.Future()

            fut.set_result([bucket.buffer()])

            return fut



        model.register_comm_hook(None, dummy_hook)



        with self.assertRaisesRegex(

            RuntimeError,

            "register_comm_hook or register_builtin_comm_hook can only be called once.",

        ):

            model.register_comm_hook(None, dummy_hook)



                                                     

    @skip_but_pass_in_sandcastle("backward pass: input tensor has to be dense")

    @requires_ucc()

    def test_ddp_comm_hook_sparse_gradients(self):

        

        process_group = self._get_process_group()



                                                                              

        torch.manual_seed(1337)



        vanilla_model = SparseGradientModule()

        ddp_model = DistributedDataParallel(

            copy.deepcopy(vanilla_model),

            process_group=process_group,

        )



        def allreduce_hook_ucc(

            state: object, bucket: dist.GradBucket

        ) -> torch.futures.Future[torch.Tensor]:

            def div_by_world_size(fut):

                                                      

                return fut.wait()[0] / self.world_size



                                                                              

            fut = process_group.allreduce([bucket.buffer()]).get_future()

            return fut.then(div_by_world_size)



        ddp_model.register_comm_hook(None, allreduce_hook_ucc)



        self._run_and_verify_sparse_gradients(vanilla_model, ddp_model)





class CommTest(test_c10d_common.AbstractCommTest, MultiProcessTestCase):

    @property

    def device(self):

        return "cpu"



    def setUp(self):

        super().setUp()

        self._spawn_processes()



    def tearDown(self):

        super().tearDown()

        try:

            os.remove(self.file_name)

        except OSError:

            pass



    @requires_ucc()

    @skip_if_lt_x_gpu(2)

    def test_sequence_num_set_default_pg_ucc(self):

        self._test_sequence_num_set_default_pg(backend="ucc")



    @requires_ucc()

    @skip_if_lt_x_gpu(2)

    def test_sequence_num_set_ucc_new_group(self):

        self._test_sequence_num_set_new_group(backend="ucc")



    @skip_if_lt_x_gpu(2)

    @requires_ucc()

    def test_sequence_num_incremented_ucc_default(self):

        self._test_sequence_num_incremented_default_group("ucc")



    @skip_if_lt_x_gpu(4)

    @requires_ucc()

    def test_sequence_num_incremented_ucc_subgroup(self):

        if self.world_size < 4:

            return skip_but_pass_in_sandcastle("Test requires world_size of at least 4")

        self._test_sequence_num_incremented_subgroup("ucc")



    @skip_but_pass_in_sandcastle("Fails on M60")

    @requires_ucc()

    def test_ucc_barrier_device_ids(self):

        store = c10d.FileStore(self.file_name, self.world_size)

        c10d.init_process_group(

            backend="ucc", rank=self.rank, world_size=self.world_size, store=store

        )



        with self.assertRaisesRegex(RuntimeError, "device_ids not supported"):

            c10d.barrier(device_ids=[self.rank])



    @skip_but_pass_in_sandcastle("Fails on M60")

    @skip_if_lt_x_gpu(2)

    @requires_ucc()

    def test_ucc_warn_not_in_group(self):

        self._test_warn_not_in_group(backend="ucc")



    @skip_if_lt_x_gpu(2)

    @requires_ucc()

    def test_ucc_rank_membership(self):

        self._test_rank_membership(backend="ucc")



    @skip_if_lt_x_gpu(2)

    @requires_ucc()

    def test_tensor_dtype_mismatch(self):

        self._test_tensor_dtype_mismatch(backend="ucc")



    @skip_if_lt_x_gpu(2)

    @requires_ucc()

    def test_tensor_dtype_complex(self):

        self._test_tensor_dtype_complex(backend="ucc")





class UccProcessGroupWithDispatchedCollectivesTests(

    test_c10d_common.ProcessGroupWithDispatchedCollectivesTests

):

    @skip_but_pass_in_sandcastle("Fails on M60")

    @requires_ucc()

    @skip_if_lt_x_gpu(1)

    def test_collectives(self):

                                                                                                          

        self._test_collectives(backend="ucc")



    @skip_but_pass_in_sandcastle("Fails on M60")

    @requires_ucc()

    @skip_if_lt_x_gpu(1)

    def test_allgather_base(self):

        store = dist.FileStore(self.file_name, self.world_size)

        dist.init_process_group(

            "ucc",

            world_size=self.world_size,

            rank=self.rank,

            store=store,

        )

        device = "cuda"

        tensor = torch.ones(10, 10, device=torch.device(device))

        output_tensor = torch.zeros(10, 10, device=torch.device(device))

        dist.all_gather_into_tensor(output_tensor, tensor)

        self.assertEqual(output_tensor, tensor)





if __name__ == "__main__":

    assert not torch.cuda._initialized, (

        "test_distributed must not have initialized CUDA context on main process"

    )



    run_tests()

