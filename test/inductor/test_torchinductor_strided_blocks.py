                                

                  

import contextlib

import dataclasses

import importlib

import math

import unittest

from typing import Any, Callable, Optional, Union



import torch

import torch.utils._pytree as pytree

from torch._dynamo.debug_utils import InputReader

from torch._inductor import config

from torch._inductor.choices import InductorChoices

from torch._inductor.codegen.triton import FixedTritonConfig

from torch._inductor.runtime.hints import TRITON_MAX_BLOCK

from torch._inductor.runtime.runtime_utils import get_max_y_grid, is_power_of_2

from torch._inductor.test_case import TestCase as InductorTestCase

from torch._inductor.utils import run_and_get_code

from torch._inductor.virtualized import V

from torch.testing._internal.common_utils import (

    decorateIf,

    instantiate_parametrized_tests,

    parametrize,

    skipIfXpu,

    subtest,

)

from torch.testing._internal.inductor_utils import (

    GPU_TYPE,

    HAS_CUDA_AND_TRITON,

    HAS_GPU,

    requires_gpu,

    skip_windows_ci,

    TRITON_HAS_CPU,

)





try:

    from . import test_torchinductor

except ImportError:

    import test_torchinductor





skip_windows_ci(__name__, __file__)



importlib.import_module("filelock")



max_block: int = TRITON_MAX_BLOCK["X"]



                  

tiled_reduction_config = {

    "triton.prefer_nd_tiling": True,

    "triton.tile_reductions": True,

}





                                                                               

                                                                                                 

                                                                                       

def xfail_if_use_tensor_descriptor(fn):

    fn._expected_failure_use_tensor_descriptor = True

    return fn





TMA_XFAIL = test_torchinductor.TestFailure(GPU_TYPE, is_skip=False)

TMA_TEST_XFAIL = dict.fromkeys(

    (

        "test_pointwise_prefer_nd_tiling_False_full_size1_view_size1_stride1_offset1_require_block_ptr_True",

        "test_pointwise_prefer_nd_tiling_False_full_size4_view_size4_stride4_offset4_require_block_ptr_True",

        "test_pointwise_prefer_nd_tiling_False_full_size6_view_size6_stride6_offset6_require_block_ptr_True",

        "test_pointwise_prefer_nd_tiling_True_full_size1_view_size1_stride1_offset1_require_block_ptr_True",

        "test_pointwise_prefer_nd_tiling_True_full_size4_view_size4_stride4_offset4_require_block_ptr_True",

        "test_pointwise_prefer_nd_tiling_True_full_size6_view_size6_stride6_offset6_require_block_ptr_True",

        "test_reduction_prefer_nd_tiling_False_view_size4_num_block_pointers_3_num_triton_kernels_2",

        "test_reduction_prefer_nd_tiling_False_view_size6_num_block_pointers_3_num_triton_kernels_2",

        "test_reduction_prefer_nd_tiling_True_view_size4_num_block_pointers_3_num_triton_kernels_2",

        "test_reduction_prefer_nd_tiling_True_view_size6_num_block_pointers_3_num_triton_kernels_2",

        "test_2d_reduction_odd_shapes_view_size1_num_block_pointers_3_num_triton_kernels_2_reduction_op1",

        "test_broadcast_prefer_nd_tiling_False_x_size0_y_size0",

        "test_broadcast_prefer_nd_tiling_False_x_size2_y_size2",

        "test_broadcast_prefer_nd_tiling_True_x_size0_y_size0",

        "test_broadcast_prefer_nd_tiling_True_x_size2_y_size2",

        "test_broadcast_with_singleton_dims",

    ),

    TMA_XFAIL,

)





class BlockDescriptorTestBase(InductorTestCase):

    block_descriptor_constructor_str = "tl.make_block_ptr"



    def _discontiguous_tensor(

        self, view_size: tuple[int, ...], device: Union[torch.device, str]

    ) -> torch.Tensor:

        

        if isinstance(device, str):

            device = torch.device(device)

        full_size = tuple(2 * dim for dim in view_size)

        full = torch.randn(full_size).to(device)

        view = torch.as_strided(full, view_size, full.stride())

        return view



    def _assert_pointwise_ndims(self, code, num_dims: int) -> None:

        pointwise_blocks = ["XBLOCK", "YBLOCK", "ZBLOCK"]

        return self._assert_tiling_ndims(code, pointwise_blocks, num_dims)



    def _assert_reduction_ndims(self, code, num_dims: int) -> None:

        reduction_blocks = ["R0_BLOCK", "R1_BLOCK"]

        return self._assert_tiling_ndims(code, reduction_blocks, num_dims)



    def _assert_tiling_ndims(self, code, blocks: list[str], num_dims: int) -> None:

        for expected_block in blocks[:num_dims]:

            self.assertIn(expected_block, code)

        for unexpected_block in blocks[num_dims:]:

            self.assertNotIn(unexpected_block, code)



    def _get_lines_containing_substr(self, code: str, substr: str) -> str:

        return "\n".join(line for line in code.split("\n") if substr in line)



    def _run_and_compare(

        self: InductorTestCase,

        func: Callable[..., Any],

        *args,

        compile_kwargs: Optional[dict] = None,

        expected_num_block_pointers: Optional[int] = None,

        expected_num_programs: int = 1,

        expected_num_triton_kernels: int = 1,

        config_patches: Optional[dict] = None,

        rtol: Optional[float] = None,

        atol: Optional[float] = None,

    ):

        

        if compile_kwargs is None:

            compile_kwargs = {}

        if config_patches is None:

            config_patches = {}



        def flatten_tensors(tensors):

            flat, spec = pytree.tree_flatten(tensors)

            return flat



        with config.patch(config_patches):

            compiled = torch.compile(func, backend="inductor", **compile_kwargs)

            result, code = run_and_get_code(compiled, *args)



                                  

        ref_tensors = flatten_tensors(func(*args))

        actual_tensors = flatten_tensors(result)

        for ref, actual in zip(ref_tensors, actual_tensors):

                                                        

            tol = {

                t: v for t, v in {"rtol": rtol, "atol": atol}.items() if v is not None

            }

            self.assertTrue(torch.allclose(ref, actual, **tol))



        def count_code(substr: str, expected: Optional[int]):

            count = sum(prog.count(substr) for prog in code)

            if expected is not None:

                self.assertEqual(count, expected)



                        

        self.assertEqual(len(code), expected_num_programs)

        count_code("@triton.jit", expected_num_triton_kernels)

        count_code(self.block_descriptor_constructor_str, expected_num_block_pointers)



        return result, code





@instantiate_parametrized_tests

class CommonTemplate:

    @parametrize(

        "expected_num_block_pointers,raises",

        [

            (3, False),                    

            (9, True),                    

        ],

    )

    def test_expected_num_block_pointers(

        self, expected_num_block_pointers: int, raises: bool

    ):

        



        def foo(x, y):

            return x + y



        device = torch.device(self.device)

        inputs = [torch.randn(8).to(device) for arg_idx in range(2)]



                                       

        with self.assertRaises(AssertionError) if raises else contextlib.nullcontext():

                                                        

            self._run_and_compare(

                foo,

                *inputs,

                expected_num_block_pointers=expected_num_block_pointers,

            )



    @parametrize("prefer_nd_tiling", [False, True])

    @parametrize(

        "full_size,view_size,stride,offset,require_block_ptr",

        [

            ((64, 32, 32), (32, 16, 8), None, None, True),

            ((16, 8, 8, 8), (8, 8, 4, 2), None, None, True),

            ((8, 8, 8, 8), (4, 4, 4, 4), None, None, True),

            ((8, 8), (4, 4), None, 10, True),                  

            ((8, 8), (4, 4), (16, 2), None, True),                       

            ((8, 8), (4, 4), (1, 8), None, True),                      

            (

                (5, 9),

                (5, 8),

                None,

                None,

                True,

            ),                                         

            (

                (15, 9),

                (15, 3),

                None,

                None,

                False,

            ),                                            

            ((1, 1, 1), (1, 1, 1), None, None, False),                         

            subtest(

                arg_values=(

                    (2, 4 * max_block),

                    (2, 3 * max_block),

                    None,

                    None,

                    True,

                ),                                   

                decorators=[

                    test_torchinductor.skip_if_triton_cpu("Triton CPU: slow test")

                ],

            ),

        ],

    )

    def test_pointwise(

        self,

        full_size: tuple[int],

        view_size: tuple[int],

        stride: Optional[tuple[int]],

        offset: Optional[int],

        require_block_ptr: bool,

        prefer_nd_tiling: bool,

    ):

        



        def get_input() -> torch.Tensor:

            device = torch.device(self.device)

            full = torch.randn(full_size).to(device)



                                                         

            view_stride = full.stride() if stride is None else stride



            return torch.as_strided(full, view_size, view_stride, storage_offset=offset)



        args = [get_input() for arg_idx in range(2)]



                                                    

        self._run_and_compare(

            torch.add,

            *args,

            expected_num_block_pointers=3 if require_block_ptr else None,

            config_patches={"triton.prefer_nd_tiling": prefer_nd_tiling},

        )



    @parametrize("prefer_nd_tiling", [False, True])

    @parametrize(

        "x_size,y_size",

        [

            ((8, 8), (8, 1)),

            ((8, 8), (1, 8)),

            (

                (4, 1, 4),

                (1, 4, 1),

            ),                                                      

            (

                (1, 1, 1, 4),

                (4, 4, 4, 4),

            ),                                     

        ],

    )

    def test_broadcast(

        self, x_size: tuple[int], y_size: tuple[int], prefer_nd_tiling: bool

    ):

        



        def foo(x, y):

            a = x + 1

            b = y * 2

            return a + b



        x, y = (

            self._discontiguous_tensor(size, self.device) for size in (x_size, y_size)

        )



                                                 

        self.assertNotEqual(x.shape, y.shape)



                                                          

        all_dims = x.shape + y.shape

        self.assertIn(1, all_dims)



                                                      

        self._run_and_compare(

            foo,

            x,

            y,

            expected_num_block_pointers=3,

            config_patches={"triton.prefer_nd_tiling": prefer_nd_tiling},

        )



    def test_broadcast_with_singleton_dims(self):

                                                                                

                                                                            

                                                                               

                             



                                                                      

                         

                                         

                                                 

                                     

                                                                            

                                         

                                                                                   

           

                                                             

                                                                     

                                                          

        def forward(expand_4, permute_4, mul_7):

            clone = torch.ops.aten.clone.default(

                expand_4, memory_format=torch.contiguous_format

            )

            expand_4 = None

            view_4 = torch.ops.aten.view.default(clone, [1, 4, 64])

            clone = None

            cos = torch.ops.aten.cos.default(view_4)

            view_4 = None

            mul = torch.ops.aten.mul.Tensor(cos, 1.0)

            cos = None

            unsqueeze_4 = torch.ops.aten.unsqueeze.default(mul, 1)

            mul = None

            mul_6 = torch.ops.aten.mul.Tensor(permute_4, unsqueeze_4)

            permute_4 = unsqueeze_4 = None

            add_3 = torch.ops.aten.add.Tensor(mul_6, mul_7)

            mul_6 = mul_7 = None

            unsqueeze_6 = torch.ops.aten.unsqueeze.default(add_3, 2)

            add_3 = None

            return (unsqueeze_6,)



        def load_args(reader):

            buf0 = reader.storage(storage_hash=None, nbytes=512, device=self.device)

            reader.tensor(buf0, (1, 4, 2, 32), (128, 1, 0, 4), is_leaf=True)            

            buf1 = reader.storage(storage_hash=None, nbytes=3072, device=self.device)

            reader.tensor(

                buf1, (1, 3, 4, 64), (768, 64, 192, 1), is_leaf=True

            )             

            buf2 = reader.storage(storage_hash=None, nbytes=3072, device=self.device)

            reader.tensor(buf2, (1, 3, 4, 64), is_leaf=True)         



        load_args._version = 0



        input_reader = InputReader()

        load_args(input_reader)

        args = input_reader.args



        self._run_and_compare(

            forward,

            *args,

            expected_num_block_pointers=4,

        )



    @parametrize(

        "x_size,y_size",

        [

            ((32, 1), (32, 32)),

            ((1, 8), (8, 8)),

                                                        

            ((4, 1, 3), (4, 4, 3)),

            ((1, 5, 5), (5, 5, 5)),

            ((5, 5, 1), (5, 5, 5)),

            ((5, 1, 1), (5, 5, 5)),

            ((1, 1, 5), (5, 5, 5)),

            ((1, 5, 1), (5, 5, 5)),

            ((7, 1, 1, 4), (7, 3, 4, 4)),

            ((5, 6, 1, 1), (5, 6, 4, 3)),

        ],

    )

    def test_expand_broadcast(self, x_size: tuple[int], y_size: tuple[int]):

        



        def foo(x, y_size):

            return x.expand(y_size).clone()



        def get_input(size: tuple[int]) -> torch.Tensor:

            device = torch.device(self.device)

            full = torch.randn(size).to(device)

            view = torch.as_strided(full, size, full.stride())

            return view



        x = get_input(x_size)

        y = y_size



                                                 

        self.assertNotEqual(x_size, y_size)



                                       

        self.assertEqual(len(x_size), len(y_size))

        for i, j in zip(x_size, y_size):

            if i != 1:

                self.assertEqual(i, j)



        result, (triton_code,) = self._run_and_compare(foo, x, y)



    @xfail_if_use_tensor_descriptor

    @parametrize("prefer_nd_tiling", [False, True])

    @config.patch("triton.skip_l1_cache", False)

    def test_pointwise_broadcast_nonzero_strides(self, prefer_nd_tiling: bool):

        



        full_shape = (8, 8)

        col_shape = (full_shape[1], 1)

        device = torch.device(self.device)

        full = torch.randn(full_shape).to(device)

        col = torch.as_strided(full, col_shape, full.stride())



                                                      

        result, (triton_code,) = self._run_and_compare(

            torch.add,

            full,

            col,

            expected_num_block_pointers=3,

            config_patches={

                "triton.prefer_nd_tiling": prefer_nd_tiling,

            },

        )



                                        

                                            

        load_lines, store_lines = tuple(

            self._get_lines_containing_substr(triton_code, substr)

            for substr in ("tl.load", "tl.store")

        )

        if prefer_nd_tiling:

            self.assertExpectedInline(

                load_lines,

                """\
    tmp0 = tl.load(tl.make_block_ptr(in_ptr0, shape=[8, 8], strides=[8, 1], block_shape=[YBLOCK, XBLOCK], order=[1, 0], offsets=[yoffset, xoffset]), boundary_check=[0, 1])
    tmp1 = tl.load(tl.make_block_ptr(in_ptr1, shape=[8], strides=[8], block_shape=[YBLOCK], order=[0], offsets=[yoffset]), boundary_check=[0], eviction_policy='evict_last')[:, None]""",              

            )

            self.assertExpectedInline(

                store_lines,

                """    tl.store(tl.make_block_ptr(out_ptr0, shape=[8, 8], strides=[8, 1], block_shape=[YBLOCK, XBLOCK], order=[1, 0], offsets=[yoffset, xoffset]), tl.broadcast_to(tmp2, [YBLOCK, XBLOCK]).to(tl.float32), boundary_check=[0, 1])""",              

            )

        else:

            self.assertExpectedInline(

                load_lines,

                """\
    tmp0 = tl.load(tl.make_block_ptr(in_ptr0, shape=[64], strides=[1], block_shape=[XBLOCK], order=[0], offsets=[xoffset]), boundary_check=[0])
    tmp1 = tl.reshape(tl.broadcast_to(tl.load(tl.make_block_ptr(in_ptr1, shape=[8], strides=[8], block_shape=[(7 + XBLOCK) // 8], order=[0], offsets=[xoffset // 8]), boundary_check=[0], eviction_policy='evict_last')[:, None, None], [(7 + XBLOCK) // 8, ((1) * ((1) <= ((7 + XBLOCK) // 8)) + ((7 + XBLOCK) // 8) * (((7 + XBLOCK) // 8) < (1))), ((8) * ((8) <= (XBLOCK)) + (XBLOCK) * ((XBLOCK) < (8)))]), [XBLOCK])""",              

            )

            self.assertExpectedInline(

                store_lines,

                """    tl.store(tl.make_block_ptr(out_ptr0, shape=[64], strides=[1], block_shape=[XBLOCK], order=[0], offsets=[xoffset]), tl.broadcast_to(tmp2, [XBLOCK]).to(tl.float32), boundary_check=[0])""",              

            )



    @parametrize("prefer_nd_tiling", [False, True])

    @parametrize(

        "view_size,num_block_pointers,num_triton_kernels",

        [

            ((4, 4), 1, 1),

            ((4, 4, 4), 1, 1),

            ((8, 8, 8), 1, 1),

            ((15, 15), None, 1),                  

                                                

            subtest(

                arg_values=((3 * max_block, 2), 3, 2),

                decorators=[

                    test_torchinductor.skip_if_triton_cpu("Triton CPU: slow test")

                ],

            ),

            (

                (2, 3 * max_block),

                2,

                2,

            ),                                      

            ((128, 128), 3, 2),                                  

        ],

    )

    def test_reduction(

        self,

        view_size: tuple[int],

        num_block_pointers: int,

        num_triton_kernels: int,

        prefer_nd_tiling: bool,

    ):

        

        if self.device == "cpu" and all(

                                                

            [

                view_size == (3 * max_block, 2),

                num_block_pointers == 3,

                num_triton_kernels == 2,

                prefer_nd_tiling is False,

            ]

        ):

            raise unittest.SkipTest(

                "Long test and raises BrokenProcessPool Error if triton CPU"

            )



        device = torch.device(self.device)



        view = self._discontiguous_tensor(view_size, self.device)



        if num_triton_kernels == 2 and config.triton.cooperative_reductions:

                                                       

            num_triton_kernels = 1

            num_block_pointers -= 2



                                                        

                                              

        result, (code,) = self._run_and_compare(

            torch.sum,

            view,

            expected_num_block_pointers=num_block_pointers,

            expected_num_triton_kernels=num_triton_kernels,

            config_patches={"triton.prefer_nd_tiling": prefer_nd_tiling},

        )



    @parametrize(

        "view_size,num_block_pointers,num_triton_kernels",

        [

            ((8, 8), 2, 1),                                  

            (

                (128, 128),

                None,

                None,

            ),                                                       

        ],

    )

    def test_mixed_pointwise_reduction(

        self, view_size: tuple[int], num_block_pointers: int, num_triton_kernels: int

    ):

        



        def foo(x, y):

            return torch.sum(x + y)



        inputs = [

            self._discontiguous_tensor(view_size, self.device) for input_idx in range(2)

        ]



                                         

        result, (code,) = self._run_and_compare(

            foo,

            *inputs,

            expected_num_block_pointers=num_block_pointers,

            expected_num_triton_kernels=num_triton_kernels,

        )



    @xfail_if_use_tensor_descriptor

    def test_multiple_max_block_non_power_of_2(self):

        



        def foo(x):

            return x - 1



        device = torch.device(self.device)

        full_size = (3 * max_block, 3)

        view_size = (3 * max_block, 2)

        full = torch.randn(full_size).to(device)

        view = torch.as_strided(full, view_size, full.stride())



                                                                 

        have_np2_dim = not all(is_power_of_2(dim) for dim in view_size)

        self.assertTrue(have_np2_dim)



                                                                         

        nontrivial_dims = [dim for dim in view_size if dim > 1]

        self.assertTrue(len(nontrivial_dims) > 1)



                                                   

        self._run_and_compare(foo, view, expected_num_block_pointers=2)



    @parametrize(

        "nd_tiling,num_block_pointers",

        [

            subtest(

                (True, 2), decorators=[xfail_if_use_tensor_descriptor]

            ),                                     

            (False, 1),                                                 

        ],

    )

    def test_dynamic_shapes_pointwise(self, nd_tiling: bool, num_block_pointers: int):

        



        view_size = (4, 4)

        view = self._discontiguous_tensor(view_size, self.device)



        self._run_and_compare(

            torch.div,

            view,

            view,

            expected_num_block_pointers=num_block_pointers,

            config_patches={"triton.prefer_nd_tiling": nd_tiling},

            compile_kwargs={"dynamic": True},

        )



    @parametrize(

        "with_tiling,num_block_pointers",

        [

            subtest(

                (True, 1), decorators=[xfail_if_use_tensor_descriptor]

            ),                                     

            (False, 0),                                                 

        ],

    )

    @skipIfXpu(msg="Remove this after Intel triton issue #4000 resolved.")

    def test_dynamic_shapes_reduction(self, with_tiling: bool, num_block_pointers: int):

        



        view_size = (4, 4)

        view = self._discontiguous_tensor(view_size, self.device)



        self._run_and_compare(

            torch.prod,

            view,

            expected_num_block_pointers=num_block_pointers,

            config_patches={

                "triton.prefer_nd_tiling": with_tiling,

                "triton.tile_reductions": with_tiling,

            },

            compile_kwargs={"dynamic": True},

        )



    @unittest.skip(reason="Dynamo tracing error")

    def test_dynamic_shapes_pointwise_multiple_max_block(self):

        



        def foo(x):

            tile_dims = (3 * max_block * x.shape[0], 3 * x.shape[1])

            view_size = (3 * max_block * x.shape[0], 2 * x.shape[1])

            full = x.tile(tile_dims)

            view = torch.as_strided(full, view_size, full.stride())

            return view + view



        device = torch.device(self.device)

        x_size = (1, 1)

        x = torch.randn(x_size).to(device)



                                                   

        self._run_and_compare(

            x, compile_kwargs={"dynamic": True}, expected_num_block_pointers=2

        )



    @decorateIf(

        xfail_if_use_tensor_descriptor,

        lambda param_kwargs: not (

            param_kwargs["num_block_pointers"] == 3 and param_kwargs["num_tiles"] == 1

        ),

    )

    @parametrize(

        "full_size,view_size,num_block_pointers,num_tiles",

        [

            (

                (32, 32),

                (16, 32),

                3,

                1,

            ),                                                  

            ((5, 9), (3, 7), 3, 2),                                       

            ((11, 13, 7), (9, 13, 5), 3, 2),                                           

            subtest(

                arg_values=(

                    (3, 11, 13, 7),

                    (2, 9, 13, 7),

                    3,

                    2,

                ),

                decorators=[

                    test_torchinductor.skip_if_triton_cpu("Triton CPU: slow test")

                ],

            ),                                           

            (

                (3, 11, 13, 7),

                (2, 11, 9, 7),

                3,

                2,

            ),

                                                     

            (

                (5, 5, 5, 5, 5),

                (3, 3, 5, 3, 5),

                1,

                2,

            ),                                                                          

        ],

    )

    def test_nd_tiling_odd_shapes_pointwise(

        self,

        full_size: tuple[int],

        view_size: tuple[int],

        num_block_pointers: int,

        num_tiles: int,

    ):

        



        def get_input() -> torch.Tensor:

            device = torch.device(self.device)

            full = torch.randn(full_size).to(device)

            return torch.as_strided(full, view_size, full.stride())



        args = [get_input() for arg_idx in range(2)]



                                                           

        result, code = self._run_and_compare(

            torch.add,

            *args,

            expected_num_block_pointers=num_block_pointers,

            config_patches={

                "triton.prefer_nd_tiling": True,

            },

        )



                                                 

        all_tiles = ("XBLOCK", "YBLOCK", "ZBLOCK")

        expected_tiles = set(all_tiles[:num_tiles])

        for tile_name in all_tiles:

            for program in code:

                if tile_name in expected_tiles:

                    self.assertIn(tile_name, program)

                else:

                    self.assertNotIn(tile_name, program)



    @xfail_if_use_tensor_descriptor

    @parametrize(

        "view_size,num_block_pointers,num_triton_kernels,reduction_op",

        [

            ((15, 15), 1, 1, torch.sum),                          

            ((129, 129), 3, 2, torch.sum),                           

            ((3, 3), 1, 1, torch.argmax),

            ((129, 129), 1, 1, torch.argmax),

            ((5, 5), 1, 1, torch.var_mean),                                 

        ],

    )

    def test_2d_reduction_odd_shapes(

        self,

        view_size: tuple[int],

        num_block_pointers: int,

        num_triton_kernels: int,

        reduction_op: Callable,

    ):

        

        view = self._discontiguous_tensor(view_size, self.device)



                                                        

                                              

        result, (code,) = self._run_and_compare(

            reduction_op,

            view,

            expected_num_block_pointers=num_block_pointers,

            expected_num_triton_kernels=num_triton_kernels,

            config_patches=tiled_reduction_config,

        )



                                                

        self._assert_reduction_ndims(code, 2)



    @parametrize(

        "size,expected_num_block_pointers,expected_num_triton_kernels,expect_fallback",

        [

            ((8, 8), 1, 1, True),                               

            subtest(

                ((128, 128), 9, 2, False), decorators=[xfail_if_use_tensor_descriptor]

            ),                            

        ],

    )

    def test_2d_welford_reduction(

        self,

        size: tuple[int],

        expected_num_block_pointers: int,

        expected_num_triton_kernels: int,

        expect_fallback: bool,

    ):

        

        view = self._discontiguous_tensor(size, self.device)



                                                     

        result, (code,) = self._run_and_compare(

            torch.var_mean,

            view,

            expected_num_block_pointers=expected_num_block_pointers,

            expected_num_triton_kernels=expected_num_triton_kernels,

            config_patches=tiled_reduction_config,

        )



                                        

        self.assertEqual("welford" in code, not expect_fallback)



                                           

        self._assert_reduction_ndims(code, 2)



    @test_torchinductor.skip_if_triton_cpu("Triton CPU: slow test")

    def test_welford_non_block_pointer(

        self,

    ):

        

                                                                          

                                                    

        view = self._discontiguous_tensor((259, 311), self.device)



                                                     

        result, (code,) = self._run_and_compare(

            torch.var_mean,

            view,

            expected_num_block_pointers=6,

            expected_num_triton_kernels=2,

            config_patches={"triton.prefer_nd_tiling": True},

        )



                                        

        self.assertIn("welford", code)



                                                 

        self._assert_reduction_ndims(code, 1)



    def test_reduction_multiple_discontiguous_dims(self):

        

                                                             

        view = self._discontiguous_tensor((3, 7, 11), self.device)



        result, (code,) = self._run_and_compare(

            torch.sum,

            view,

            expected_num_block_pointers=0,

            expected_num_triton_kernels=1,

            config_patches=tiled_reduction_config,

        )



                                           

        self._assert_reduction_ndims(code, 2)



    @xfail_if_use_tensor_descriptor                                                     

    @test_torchinductor.skip_if_triton_cpu                                                                      

    def test_2d_reduction_multi_kernel(self):

        

        view = self._discontiguous_tensor((2, 4, 1024), self.device)



        def foo(x):

            

            x = x.reshape(x.shape[0], -1)

            return torch.softmax(x, -1)



        result, (code,) = self._run_and_compare(

            foo,

            view,

            expected_num_block_pointers=6,

            expected_num_triton_kernels=2,

            config_patches={

                "triton.multi_kernel": True,

                **tiled_reduction_config,

            },

        )



                                      

        self.assertIn("multi_kernel", code)



                                           

        self._assert_reduction_ndims(code, 2)



    @xfail_if_use_tensor_descriptor

    def test_fused_2d_reduction(

        self,

    ):

        



        def foo(x):

            return torch.sum(x) + torch.argmax(x)



        view_size = (5, 7)

        view = self._discontiguous_tensor(view_size, self.device)



                                                        

        result, (code,) = self._run_and_compare(

            foo,

            view,

            expected_num_block_pointers=1,

            expected_num_triton_kernels=1,

            config_patches=tiled_reduction_config,

        )



                                                

        self._assert_reduction_ndims(code, 2)



    @parametrize("reduction_op", [torch.sum, torch.argmax])

    def test_2d_reductions_mixed_indexing(

        self,

        reduction_op: Callable,

    ):

        



        def foo(*args):

            return sum(reduction_op(arg) for arg in args)



        view_size = (5, 7)

        arg0 = self._discontiguous_tensor(view_size, self.device)

        arg1 = torch.empty(view_size)



                                                             

        result, (code,) = self._run_and_compare(

            foo,

            arg0,

            arg1,

            config_patches=tiled_reduction_config,

        )



                                                

        self._assert_reduction_ndims(code, 2)



    @parametrize(

        "tile_reductions",

        [False, subtest(True, decorators=[xfail_if_use_tensor_descriptor])],

    )

    def test_enable_tiled_reductions(self, tile_reductions: bool):

        

        view = self._discontiguous_tensor((9, 11), self.device)



                                                            

        result, (code,) = self._run_and_compare(

            torch.sum,

            view,

            expected_num_block_pointers=1 if tile_reductions else 0,

            expected_num_triton_kernels=1,

            config_patches={

                "triton.prefer_nd_tiling": True,

                "triton.tile_reductions": tile_reductions,

            },

        )



                                                

        self._assert_reduction_ndims(code, 2 if tile_reductions else 1)



    @xfail_if_use_tensor_descriptor

    def test_complex_reshape_block_ptr(self):

        def func(x, y):

            add_ = x + y

            reshape_0 = add_.reshape([8, 16, 128])

            permute_0 = reshape_0.permute([0, 2, 1])

            reshape_1 = permute_0.reshape([1024, 16])

            clone_0 = reshape_1.clone(memory_format=torch.contiguous_format)

            permute_1 = clone_0.permute([1, 0])

            clone_1 = permute_1.clone(memory_format=torch.contiguous_format)



            return clone_0, clone_1



        inps = (torch.rand((8, 2048), device=self.device, dtype=torch.float32),) * 2

        result, code = self._run_and_compare(

            func,

            *inps,

            expected_num_triton_kernels=2,

            expected_num_block_pointers=4,

        )

        self.assertTrue("Min" not in code[0])



    @xfail_if_use_tensor_descriptor

    @requires_gpu()                                        

    def test_3d_permute_tiling(self):

        



        def foo(x, y, z):

            dims = [0, 2, 1]

            a = x.permute(dims=dims) + y

            b = (z + y).permute(dims=dims)

            return a + b



        inps = (torch.rand((51, 51, 51), device=self.device, dtype=torch.float32),) * 3

        result, (code,) = self._run_and_compare(

            foo,

            *inps,

            expected_num_triton_kernels=1,

            expected_num_block_pointers=3,

            config_patches={

                "triton.max_tiles": 3,

                "triton.prefer_nd_tiling": True,

            },

        )



                             

        self._assert_pointwise_ndims(code, 3)



    @torch._dynamo.config.patch({"capture_scalar_outputs": True})

    @parametrize("num_tile_candidates", (1, 2))

    def test_unbacked_size_on_non_contig_dim(self, num_tile_candidates: int):

                                                             

        NUM_REPEAT = 2 if num_tile_candidates == 2 else 8



        def foo(x, length):

            unbacked = length.item()

            torch._check_is_size(unbacked)



            repeated = x.repeat(1, unbacked, NUM_REPEAT)

                                                                                     

                                                   

            permute120 = repeated.permute([1, 2, 0])

            return permute120.cos()



        inps = (

            torch.rand((64, 33, 1), device=self.device, dtype=torch.float32),

            torch.scalar_tensor(16, device=self.device, dtype=torch.int32),

        )



        with torch._dynamo.config.patch({"capture_scalar_outputs": True}):

            self._run_and_compare(

                foo,

                *inps,

                expected_num_triton_kernels=1,

                expected_num_block_pointers=0,

                config_patches={

                    "triton.max_tiles": 3,

                    "triton.prefer_nd_tiling": True,

                },

            )



                                                                  

                                                

                                                                          

                                                                            

                         

                                                               

    @test_torchinductor.xfail_if_triton_cpu

    def test_removed_buffers(self):

        from torch.ops import aten



        def fn(a):

            return aten.bernoulli(a).sum() / torch.prod(torch.tensor(a.size()))



        p = 0.3

        result, code = self._run_and_compare(

            fn,

            *[torch.ones(200, 200, device=self.device) * p],

            expected_num_triton_kernels=2,

            expected_num_block_pointers=3,

            atol=p * 0.06,

            rtol=0.06,

        )



    @xfail_if_use_tensor_descriptor

    def test_pointwise_index_order(self):

        



        inps = [

            self._discontiguous_tensor((5, 5, 5), device=self.device) for _ in range(2)

        ]



        result, (triton_code,) = self._run_and_compare(

            torch.add,

            *inps,

            expected_num_triton_kernels=1,

            expected_num_block_pointers=3,

            config_patches={

                "triton.max_tiles": 3,

                "triton.prefer_nd_tiling": True,

            },

        )



                                                             

        load_lines, store_lines, index_lines = tuple(

            self._get_lines_containing_substr(triton_code, substr)

            for substr in ("tl.load", "tl.store", "index =")

        )

        self.assertExpectedInline(

            load_lines,

            """\
    tmp0 = tl.load(tl.make_block_ptr(in_ptr0, shape=[5, 5, 5], strides=[100, 10, 1], block_shape=[ZBLOCK, YBLOCK, XBLOCK], order=[2, 1, 0], offsets=[zoffset, yoffset, xoffset]), boundary_check=[0, 1, 2])
    tmp1 = tl.load(tl.make_block_ptr(in_ptr1, shape=[5, 5, 5], strides=[100, 10, 1], block_shape=[ZBLOCK, YBLOCK, XBLOCK], order=[2, 1, 0], offsets=[zoffset, yoffset, xoffset]), boundary_check=[0, 1, 2])""",              

        )



        self.assertExpectedInline(

            store_lines,

            """    tl.store(tl.make_block_ptr(out_ptr0, shape=[5, 5, 5], strides=[25, 5, 1], block_shape=[ZBLOCK, YBLOCK, XBLOCK], order=[2, 1, 0], offsets=[zoffset, yoffset, xoffset]), tl.broadcast_to(tmp2, [ZBLOCK, YBLOCK, XBLOCK]).to(tl.float32), boundary_check=[0, 1, 2])""",              

        )



                                                                   

        self.assertExpectedInline(

            index_lines,

            """\
    zindex = zoffset + tl.arange(0, ZBLOCK)[:, None, None]
    yindex = yoffset + tl.arange(0, YBLOCK)[None, :, None]
    xindex = xoffset + tl.arange(0, XBLOCK)[None, None, :]""",              

        )



    def test_expand_clone_broadcast(self):

        

        base_size = (1, 32)

        expanded_size = (32, 32)



        def foo(x):

            return x.expand(*expanded_size).clone()



        inps = [torch.randn(base_size, device=self.device)]

        result, (triton_code,) = self._run_and_compare(

            foo,

            *inps,

            expected_num_triton_kernels=1,

            expected_num_block_pointers=2,

            config_patches={

                "triton.max_tiles": 3,

                "triton.prefer_nd_tiling": True,

            },

        )



                                            

        num_broadcasts = triton_code.count("tl.broadcast_to")

        self.assertEqual(num_broadcasts, 1)



    def test_mul_broadcast_multi_output(self):

        def foo(x, y, z):

            a = x * y

            b = 128.0

            c = a * b

            d = a * z

            e = x * z

            return a, c, d, e



        inps = [

            torch.randn((8, 11, 128), device=self.device),

            torch.randn((128,), device=self.device),

            torch.randn((8, 11, 128), device=self.device),

        ]

        result, (triton_code,) = self._run_and_compare(

            foo,

            *inps,

            expected_num_triton_kernels=1,

            expected_num_block_pointers=7,

            config_patches={

                "triton.max_tiles": 3,

                "triton.prefer_nd_tiling": True,

            },

        )



                                                                     

                                               

        self._assert_pointwise_ndims(triton_code, 2)



                                                                                    

                                                                                     

                                                                                 

                                                         

             

                                                                      

                                                                                        

       

                                                                              

    @xfail_if_use_tensor_descriptor

    @skipIfXpu(

        msg="Triton issue exposed by new driver, will be resolved after next triton update."

    )

    def test_ensure_integral_dims_and_strides(self):

        def model(data, *args):

            return torch.nn.functional.unfold(data, *args)



        data = torch.zeros(

            [2, 3, 5, 5], dtype=torch.float16, requires_grad=True, device=self.device

        )

        args = [2, 1, 0, 1]

        self._run_and_compare(

            model,

            data,

            *args,

            expected_num_triton_kernels=2,

            expected_num_block_pointers=4,

            compile_kwargs={"fullgraph": True},

        )



                                                                          

                       

                                             

                                                                                         

                                                    

                                                                                                          

                                                  

                      

                        

                                                                                      

                                

                                                                                               

         

                            

    @xfail_if_use_tensor_descriptor

    def test_negative_strides(self):

        def model(x, y):

                                                          

            return torch.flip(x, [0, 1, 2]) + y



        x, y = (

            self._discontiguous_tensor((8, 8, 8), device=self.device) for _ in range(2)

        )

        self._run_and_compare(

            model,

            x,

            y,

            expected_num_triton_kernels=1,

            expected_num_block_pointers=3,

        )



    @config.patch("triton.prefer_nd_tiling", True)

    @config.patch("triton.max_tiles", 3)

    @parametrize(

        "block_multiple, ynumel_exceed_ygrid_size, include_z",

        [

                                                 

            [True, False, True],

                                                                       

                                                      

            [True, True, False],

                                              

                                                    

            subtest(

                [False, False, True], decorators=[test_torchinductor.skip_if_triton_cpu]

            ),

        ],

    )

    @xfail_if_use_tensor_descriptor

    def test_boundary_check(self, block_multiple, ynumel_exceed_ygrid_size, include_z):

        @dataclasses.dataclass

        class InputShape:

            x: int

            y: int

            z: Optional[int] = None



            def to_list(self):

                out = [self.y, self.x]

                if self.z is not None:

                    out.insert(0, self.z)

                return out



        BLOCK_SIZE = 8

        DIM_SIZE = BLOCK_SIZE if block_multiple else BLOCK_SIZE + 1

        shape = InputShape(DIM_SIZE, DIM_SIZE, DIM_SIZE if include_z else None)

        if ynumel_exceed_ygrid_size:

            shape.y = math.ceil(get_max_y_grid()) * shape.y + shape.y



                                                                                    

        class FixedBlockSizeChoices(InductorChoices):

            def triton_kernel_kwargs(self, kernel_cls, features, groups, kernel_kwargs):

                block_sizes = {

                    f"{prefix.upper()}BLOCK": BLOCK_SIZE

                    for prefix, size in dataclasses.asdict(shape).items()

                    if size is not None

                }

                kernel_kwargs["fixed_config"] = FixedTritonConfig(block_sizes)

                return kernel_kwargs



        a = self._discontiguous_tensor(shape.to_list(), device=self.device)

        b_shape = shape.to_list()

        b_shape[-1] = 1

        b = self._discontiguous_tensor(b_shape, device=self.device)



        def func(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:

            return a + b



        with V.set_choices_handler(FixedBlockSizeChoices()):

            result, code = self._run_and_compare(

                func,

                a,

                b,

                expected_num_triton_kernels=1,

                expected_num_block_pointers=3,

            )



            code = code[0]

            if block_multiple:

                if ynumel_exceed_ygrid_size:

                    self.assertIn(

                        "yoffset = (tl.program_id(1) + tl.program_id(2) * tl.num_programs(1)) * YBLOCK",

                        code,

                    )

                                                                     

                                      

                    self.assertEqual(code.count("boundary_check=[0]"), 3)

                else:

                                          

                    self.assertNotIn("boundary_check", code)

            else:

                           

                self.assertTrue("boundary_check=[0, 1, 2]" in code)

                           

                self.assertTrue("boundary_check=[0, 1]" in code)





@unittest.skipIf(not TRITON_HAS_CPU, "requires triton CPU backend")

@config.patch(cpu_backend="triton")

@config.patch("triton.use_block_ptr", True)

class TritonBlockPointerTestCPU(BlockDescriptorTestBase):

    device = "cpu"





test_torchinductor.copy_tests(

    CommonTemplate,

    TritonBlockPointerTestCPU,

    "cpu",

    xfail_prop="_expected_failure_triton_cpu",

)





@unittest.skipIf(not HAS_GPU, "requires triton GPU backend")

@config.patch("triton.use_block_ptr", True)

class TritonBlockPointerTestGPU(BlockDescriptorTestBase):

    device = GPU_TYPE





test_torchinductor.copy_tests(CommonTemplate, TritonBlockPointerTestGPU, GPU_TYPE)





@unittest.skipIf(

    not (

        HAS_CUDA_AND_TRITON

        and torch.cuda.get_device_capability()[0] >= 9

        and torch.version.hip is None

    ),

    "Requires Triton CUDA backend and CUDA compute capability >= 9.0",

)

@config.patch({"triton.use_tensor_descriptor": True, "assume_aligned_inputs": True})

class TritonTensorDescriptorTestCUDA(BlockDescriptorTestBase):

    block_descriptor_constructor_str = "tl.make_tensor_descriptor"

    device = GPU_TYPE





test_torchinductor.copy_tests(

    CommonTemplate,

    TritonTensorDescriptorTestCUDA,

    GPU_TYPE,

    xfail_prop="_expected_failure_use_tensor_descriptor",

    test_failures=TMA_TEST_XFAIL,

)



if __name__ == "__main__":

    from torch._inductor.test_case import run_tests



    if HAS_GPU or TRITON_HAS_CPU:

        run_tests(needs="filelock")

