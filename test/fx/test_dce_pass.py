                          

import copy

import unittest

from typing import Optional



import torch

import torch.fx

from torch.testing._internal.common_utils import (

    IS_MACOS,

    raise_on_run_directly,

    TestCase,

)





class TestDCE(TestCase):

    def _custom_is_impure_node(self, node: torch.fx.Node) -> bool:

        if node.is_impure():

            return True

                                                                 

        if node.target == torch.ops.aten.add:

            return True

        return False



    def _has_nodes_without_users(self, m: torch.fx.GraphModule, custom: bool = False):

        for node in m.graph.nodes:

            if (not custom and node.is_impure()) or (

                custom and self._custom_is_impure_node(node)

            ):

                continue

            if len(node.users) == 0:

                return True

        return False



    def _get_num_placeholders(self, m: torch.fx.GraphModule) -> int:

        count = 0

        for node in m.graph.nodes:

            if node.op == "placeholder":

                count += 1

        return count



    def _run_dce_and_test(

        self,

        m: torch.nn.Module,

        expect_dce_changes: bool,

        modules_to_be_leafs: Optional[set[type]] = None,

        custom: bool = False,

    ):

        class TestTracer(torch.fx.Tracer):

            def is_leaf_module(self, m, qualname):

                if modules_to_be_leafs and type(m) in modules_to_be_leafs:

                    return True

                return super().trace(m, qualname)



        traced: torch.fx.GraphModule = torch.fx.GraphModule(m, TestTracer().trace(m))

        print(str(traced.graph))



                                                             

        has_nodes_without_users = self._has_nodes_without_users(traced, custom=custom)

        if expect_dce_changes:

            self.assertTrue(has_nodes_without_users)

        else:

            self.assertFalse(has_nodes_without_users)



                                                                             

                     

        orig_num_phs = self._get_num_placeholders(traced)

        if custom:

            changed = traced.graph.eliminate_dead_code(

                is_impure_node=self._custom_is_impure_node

            )

        else:

            changed = traced.graph.eliminate_dead_code()



        self.assertTrue(changed if expect_dce_changes else not changed)



                                                                   

        self.assertFalse(self._has_nodes_without_users(traced, custom=custom))

        new_num_phs = self._get_num_placeholders(traced)

        self.assertEqual(orig_num_phs, new_num_phs)



        traced.recompile()

                                                                     

        inputs = [torch.tensor([1.5])] * new_num_phs

        inputs_copy = copy.deepcopy(inputs)

        self.assertTrue(torch.equal(m(*inputs), traced(*inputs_copy)))



    def test_simple(self):

        



        class TestModule(torch.nn.Module):

            def __init__(self) -> None:

                super().__init__()

                self.attr_1 = torch.nn.Parameter(torch.tensor([-0.9]))



            def forward(self, x):

                a = x + 1              

                return x + self.attr_1



        self._run_dce_and_test(TestModule(), expect_dce_changes=True)



    def test_dead_chain(self):

        



        class TestModule(torch.nn.Module):

            def __init__(self) -> None:

                super().__init__()

                self.attr_1 = torch.nn.Parameter(torch.tensor([-0.9]))



            def forward(self, x):

                a = x + 1

                b = a * 7              

                return x + self.attr_1



        self._run_dce_and_test(TestModule(), expect_dce_changes=True)



    def test_dead_getattr(self):

        



        class TestModule(torch.nn.Module):

            def __init__(self) -> None:

                super().__init__()

                self.attr_1 = torch.nn.Parameter(torch.tensor([-0.9]))



            def forward(self, x):

                a = x + 1

                b = a * self.attr_1              

                return x + 11



        self._run_dce_and_test(TestModule(), expect_dce_changes=True)



    def test_dead_placeholder(self):

        



        class TestModule(torch.nn.Module):

            def forward(self, x, y):

                return x + 7



        self._run_dce_and_test(TestModule(), expect_dce_changes=False)



    def test_dead_placeholder_with_user(self):

        



        class TestModule(torch.nn.Module):

            def forward(self, x, y):

                a = y + 2              

                return x + 7



        self._run_dce_and_test(TestModule(), expect_dce_changes=True)



    def test_keep_module_with_side_effects(self):

        



        class ReLUImpure(torch.nn.ReLU):

            _is_impure = True



        class TestModule(torch.nn.Module):

            def __init__(self) -> None:

                super().__init__()

                self.relu = ReLUImpure()



            def forward(self, a: torch.Tensor) -> torch.Tensor:

                r = self.relu(a)              

                return a * 2



        self._run_dce_and_test(

            TestModule(), expect_dce_changes=False, modules_to_be_leafs={ReLUImpure}

        )



    def test_keep_torch_assert(self):

        



        class TestModule(torch.nn.Module):

            def forward(self, a: torch.Tensor) -> torch.Tensor:

                torch._assert(torch.equal(a, a), "a must equal a")

                return a * 2



                                                                          

                                

        self._run_dce_and_test(TestModule(), expect_dce_changes=False)



    def test_keep_setitem(self):

        



        class TestModule(torch.nn.Module):

            def forward(self, a: torch.Tensor) -> torch.Tensor:

                a[0, 0, 0, 0] *= 2.0

                return a * 2



        def dce_backend(gm, inputs, **kwargs):

            import torch._inductor.constant_folding



            torch._inductor.constant_folding.constant_fold(gm)

            return gm



        x = torch.randn(1, 3, 224, 224)

        dce_x = x.detach().clone()

        model = TestModule().eval()

        dce_mod = torch.compile(copy.deepcopy(model), backend=dce_backend)



        with torch.inference_mode():

            eager_out = model(x)

            out = dce_mod(dce_x)

        self.assertEqual(eager_out, out, atol=1e-5, rtol=1e-5)



    def test_impure_nodes_args(self):

        



        class TestModule(torch.nn.Module):

            def forward(self, a: torch.Tensor) -> torch.Tensor:

                torch._ops.ops.aten.add_.Tensor(a, 1)

                return a * 2



                                                                       

        self._run_dce_and_test(TestModule(), expect_dce_changes=False)



    def test_impure_random(self):

        



        class TestModule(torch.nn.Module):

            def forward(self, a: torch.Tensor) -> torch.Tensor:

                x = torch.rand([10])              

                return a * 2



                               

        self._run_dce_and_test(TestModule(), expect_dce_changes=False)



                                                                

        class ComprehensiveRandomModule(torch.nn.Module):

            def forward(self, x: torch.Tensor) -> torch.Tensor:

                                                                        

                a = torch.rand(1)              

                b = torch.randn(1)              

                c = torch.randint(0, 10, (1,))              

                d = torch.randperm(5)              

                e = torch.normal(0, 1, (1,))              

                f = torch.poisson(torch.tensor([1.0]))              

                g = torch.rand(1)        



                                                                                         

                gen = torch.Generator().manual_seed(123)

                h = torch.rand(1, generator=gen)              

                i = torch.randn(1, generator=gen)              

                j = torch.rand(1, generator=gen)        

                return x + g + j



        def aot_backend(gm, example_inputs):

            def count_random_ops():

                return len(

                    [

                        n

                        for n in gm.graph.nodes

                        if n.op == "call_function"

                        and any(

                            fn in str(n.target)

                            for fn in [

                                "rand",

                                "randn",

                                "randint",

                                "randperm",

                                "normal",

                                "poisson",

                            ]

                        )

                    ]

                )



            rand_count = count_random_ops()

            gm.graph.eliminate_dead_code()

            self.assertEqual(

                count_random_ops(), rand_count, "Random ops should be preserved"

            )

            return gm.forward



        model = ComprehensiveRandomModule()

        torch.manual_seed(42)

        eager_result = model(torch.tensor([1.0]))

        torch.manual_seed(42)

        compiled_result = torch.compile(model, backend=aot_backend)(torch.tensor([1.0]))

        self.assertEqual(eager_result, compiled_result)



    def test_impure_kwargs(self):

        



        class TestModule(torch.nn.Module):

            def forward(self, a: torch.Tensor) -> torch.Tensor:

                b = a + 1

                torch._ops.ops.aten.add.out(b, b, out=a, alpha=2)

                return a



                                                                          

        self._run_dce_and_test(TestModule(), expect_dce_changes=False)



    def test_impure_custom(self):

        



        class TestModule(torch.nn.Module):

            def forward(self, a: torch.Tensor) -> torch.Tensor:

                b = a + 1

                c = torch._ops.ops.aten.add(b, b)              

                return a



                                                                          

        self._run_dce_and_test(TestModule(), expect_dce_changes=False, custom=True)



    @unittest.skipIf(IS_MACOS, "Not working on macos")

    def test_keep_collectives(self):

        



        from torch.testing._internal.distributed.fake_pg import FakeStore



        class TestModule(torch.nn.Module):

            def forward(

                self, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor

            ) -> torch.Tensor:

                d = torch.ops.aten.mul.Tensor(a, b)

                e = torch.ops.aten.mul.Tensor(a, c)

                future = torch.ops._c10d_functional.all_reduce.default(e, "sum", "0")

                torch.ops._c10d_functional.wait_tensor.default(future)

                return d



        torch.distributed.init_process_group(

            backend="fake",

            world_size=2,

            rank=0,

            store=FakeStore(),

        )

                                                                                

        self._run_dce_and_test(TestModule(), expect_dce_changes=False, custom=False)

        torch.distributed.destroy_process_group()



    @unittest.skipIf(IS_MACOS, "Not working on macos")

    def test_keep_collectives_no_overload(self):

        



        from torch.testing._internal.distributed.fake_pg import FakeStore



        class TestModule(torch.nn.Module):

            def forward(

                self, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor

            ) -> torch.Tensor:

                d = torch.ops.aten.mul(a, b)

                e = torch.ops.aten.mul(a, c)

                future = torch.ops._c10d_functional.all_reduce(e, "sum", "0")

                torch.ops._c10d_functional.wait_tensor(future)

                return d



        torch.distributed.init_process_group(

            backend="fake",

            world_size=2,

            rank=0,

            store=FakeStore(),

        )

                                                                                

        self._run_dce_and_test(TestModule(), expect_dce_changes=False, custom=False)

        torch.distributed.destroy_process_group()





if __name__ == "__main__":

    raise_on_run_directly("test/test_fx.py")

