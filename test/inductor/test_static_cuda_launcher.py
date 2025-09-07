                                

import os

import random

import tempfile

from unittest import mock



import torch

from torch._dynamo.device_interface import get_interface_for_device

from torch._inductor.codecache import PyCodeCache

from torch._inductor.runtime import triton_helpers

from torch._inductor.runtime.static_cuda_launcher import StaticallyLaunchedCudaKernel

from torch._inductor.runtime.triton_compat import CompiledKernel, tl, triton

from torch._inductor.runtime.triton_helpers import libdevice

from torch._inductor.test_case import TestCase

from torch.testing._internal.common_utils import skipIfRocm

from torch.testing._internal.triton_utils import requires_cuda_and_triton





@requires_cuda_and_triton

class TestStaticCudaLauncher(TestCase):

    def setUp(self):

        super().setUp()

        self.tmp_files = []



    def tearDown(self):

        super().tearDown()

        for tmp_file in self.tmp_files:

            try:

                os.remove(tmp_file.name)

            except OSError:

                pass



    def write_cubin_to_tmp(self, kernel: CompiledKernel) -> str:

        

        if hasattr(kernel, "_cubin_path"):

            return

                                     

                                                                                     

        tmp_file = tempfile.NamedTemporaryFile(mode="wb", delete=False)

        with tmp_file:

            tmp_file.write(kernel.asm["cubin"])

        self.tmp_files.append(tmp_file)

        return tmp_file.name



    def _make_launcher(

        self,

        compiled_kernel: CompiledKernel,

    ) -> StaticallyLaunchedCudaKernel:

        

        cubin_file = self.write_cubin_to_tmp(compiled_kernel)

        compiled_kernel._cubin_path = cubin_file

        result = StaticallyLaunchedCudaKernel(compiled_kernel)

                                         

        old_cubin_path = result.cubin_path

        assert old_cubin_path is not None

        result.cubin_path = None

        result.reload_cubin_from_raw(old_cubin_path)

        device_interface = get_interface_for_device("cuda")

        result.load_kernel(device_interface.current_device())

        return result



    @skipIfRocm

    def test_basic(self):

        @triton.jit

        def simple_kernel(arg0, arg1):

            x = tl.load(arg0)

            y = arg1

            tl.store(arg0, x + y)



        arg0 = torch.zeros(1, dtype=torch.int32, device="cuda")

        arg1 = 5

        args = (arg0, arg1)

        compiled_kernel = simple_kernel[(1,)](*args)

        launcher = self._make_launcher(compiled_kernel)

        self.assertEqual(arg0, torch.tensor([5], dtype=torch.int32, device="cuda"))

        self.assertEqual(launcher.arg_tys, "Oi")

        new_arg0 = torch.zeros(1, dtype=torch.int32, device="cuda")

        device_interface = get_interface_for_device("cuda")

        stream = device_interface.get_raw_stream(device_interface.current_device())



        launcher.run(1, 1, 1, stream, new_arg0, arg1)

        self.assertEqual(new_arg0, arg0)



                                                                                    

                                                               

                                                                        

                                                            

                                              

    @skipIfRocm

    def test_unsigned_integers(self):

        @triton.jit

        def unsigned_integers(

            arg0, arg1: tl.uint8, arg2: tl.uint16, arg3: tl.uint32, arg4: tl.uint64

        ):

            x = tl.load(arg0)

            y = arg1 + arg2 + arg3 + arg4

            tl.store(arg0, x + y)



        arg0 = torch.zeros(1, dtype=torch.uint64, device="cuda")

                                                                                      

        args = (arg0, 50, 50, 50, 50)



        compiled_kernel = unsigned_integers[1,](*args)

        launcher = self._make_launcher(compiled_kernel)

        self.assertEqual(arg0, torch.tensor([200], dtype=torch.uint64, device="cuda"))

        self.assertEqual(launcher.arg_tys, "OBHIK")

        new_arg0 = torch.zeros(1, dtype=torch.uint64, device="cuda")

        device_interface = get_interface_for_device("cuda")

        stream = device_interface.get_raw_stream(device_interface.current_device())

        launcher.run(1, 1, 1, stream, new_arg0, 50, 50, 50, 50)

        self.assertEqual(new_arg0, arg0)



    @skipIfRocm

    def test_signed_integers(self):

        @triton.jit

        def signed_integers(

            arg0, arg1: tl.int8, arg2: tl.int16, arg3: tl.int32, arg4: tl.int64

        ):

            x = tl.load(arg0)

            y = arg1 + arg2 + arg3 + arg4

            tl.store(arg0, x + y)



        arg0 = torch.zeros(1, dtype=torch.int64, device="cuda")

                                                                                      

        args = (arg0, 50, 50, 50, 50)



        compiled_kernel = signed_integers[1,](*args)

        launcher = self._make_launcher(compiled_kernel)

        self.assertEqual(arg0, torch.tensor([200], dtype=torch.int64, device="cuda"))

        self.assertEqual(launcher.arg_tys, "Obhil")

        new_arg0 = torch.zeros(1, dtype=torch.int64, device="cuda")

        device_interface = get_interface_for_device("cuda")

        stream = device_interface.get_raw_stream(device_interface.current_device())

        launcher.run(1, 1, 1, stream, new_arg0, 50, 50, 50, 50)

        self.assertEqual(new_arg0, arg0)



    @skipIfRocm

    def test_basic_1arg(self):

        @triton.jit

        def simple_kernel_1_arg(arg0):

            x = tl.load(arg0)

            tl.store(arg0, x + 1)



        arg0 = torch.zeros(1, dtype=torch.int32, device="cuda")

        compiled_kernel = simple_kernel_1_arg[1,](arg0)

        launcher = self._make_launcher(compiled_kernel)

        self.assertEqual(arg0, torch.tensor([1], dtype=torch.int32, device="cuda"))

        self.assertEqual(launcher.arg_tys, "O")

        new_arg0 = torch.zeros(1, dtype=torch.int32, device="cuda")

        device_interface = get_interface_for_device("cuda")

        stream = device_interface.get_raw_stream(device_interface.current_device())



        launcher.run(

            1,

            1,

            1,

            stream,

            new_arg0,

        )

        self.assertEqual(new_arg0, arg0)



    @skipIfRocm

    def test_constexpr(self):

                                                               

                                                            



        @triton.jit

        def kernel_constexpr(arg0, CONSTANT: tl.constexpr):

            x = tl.load(arg0)

            tl.store(arg0, x + CONSTANT)



                                                                        

        arg0 = torch.zeros(1, dtype=torch.int32, device="cuda")

        compiled_kernel = kernel_constexpr[(1,)](arg0, CONSTANT=5)

        launcher = self._make_launcher(compiled_kernel)



        self.assertEqual(arg0, torch.tensor([5], dtype=torch.int32, device="cuda"))

        self.assertEqual(launcher.arg_tys, "O")

        new_arg0 = torch.zeros(1, dtype=torch.int32, device="cuda")

        device_interface = get_interface_for_device("cuda")

        stream = device_interface.get_raw_stream(device_interface.current_device())

        launcher.run(

            1,

            1,

            1,

            stream,

            new_arg0,

        )

        self.assertEqual(new_arg0, arg0)



    @skipIfRocm

    def test_implied_constant(self):

        



                                                                                                         

        @triton.jit

        def triton_red_fused_any_isinf_0(

            in_ptr0,

            out_ptr0,

            xnumel,              

            r0_numel,

            XBLOCK: tl.constexpr,

            R0_BLOCK: tl.constexpr,

        ):

            xnumel = 1              

            rnumel = r0_numel              

            RBLOCK: tl.constexpr = R0_BLOCK              

            xoffset = tl.program_id(0) * XBLOCK

            xindex = xoffset + tl.arange(0, XBLOCK)[:, None]              

            xmask = tl.full([XBLOCK, R0_BLOCK], True, tl.int1)              

            r0_base = tl.arange(0, R0_BLOCK)[None, :]

            rbase = r0_base              

            _tmp3 = tl.full([XBLOCK, R0_BLOCK], False, tl.int1)

            for r0_offset in range(0, r0_numel, R0_BLOCK):

                r0_index = r0_offset + r0_base

                r0_mask = r0_index < r0_numel

                roffset = r0_offset              

                rindex = r0_index              

                r0_0 = r0_index

                tmp0 = tl.load(

                    in_ptr0 + (r0_0), r0_mask, eviction_policy="evict_first", other=0.0

                )

                tmp1 = libdevice.isinf(tmp0).to(tl.int1)

                tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])

                tmp4 = _tmp3 | tmp2

                _tmp3 = tl.where(r0_mask, tmp4, _tmp3)

            tmp3 = triton_helpers.any(_tmp3.to(tl.int8), 1)[:, None].to(tl.int1)

            tl.store(out_ptr0 + (tl.full([XBLOCK, 1], 0, tl.int32)), tmp3, None)



        arg0 = torch.tensor([0.0, 0.5, float("inf"), 5], device="cuda")

        arg1 = torch.tensor([False], device="cuda")

        arg2 = torch.tensor([False], device="cuda")

        compiled_kernel = triton_red_fused_any_isinf_0[1,](

            arg0, arg1, 1, 128, XBLOCK=1, R0_BLOCK=1

        )

        launcher = self._make_launcher(compiled_kernel)



        device_interface = get_interface_for_device("cuda")

        stream = device_interface.get_raw_stream(device_interface.current_device())

                                                   

        launcher.run(1, 1, 1, stream, arg0, arg2, 128)

        self.assertEqual(arg1, arg2)



    @skipIfRocm

    def test_kernel_no_args(self):

                                                                   

        @triton.jit

        def kernel_no_op():

            pass



        compiled_kernel = kernel_no_op[(1,)]()

        launcher = self._make_launcher(compiled_kernel)

        device_interface = get_interface_for_device("cuda")

        stream = device_interface.get_raw_stream(device_interface.current_device())

        launcher.run(1, 1, 1, stream)



    @skipIfRocm

    def test_high_shared_mem(self):

        @triton.jit

        def simple_kernel(arg0, arg1):

            x = tl.load(arg0)

            y = arg1

            tl.store(arg0, x + y)



        arg0 = torch.zeros(1, dtype=torch.int32, device="cuda")

        arg1 = 5

        args = (arg0, arg1)

        compiled_kernel = simple_kernel[(1,)](*args)

                                  

        compiled_kernel.shared = 50000

        launcher = self._make_launcher(compiled_kernel)

        self.assertEqual(arg0, torch.tensor([5], dtype=torch.int32, device="cuda"))

        self.assertEqual(launcher.arg_tys, "Oi")

        new_arg0 = torch.zeros(1, dtype=torch.int32, device="cuda")

        device_interface = get_interface_for_device("cuda")

        stream = device_interface.get_raw_stream(device_interface.current_device())

        launcher.slow_launch_kernel = True

        launcher.run(1, 1, 1, stream, new_arg0, arg1)

        self.assertEqual(new_arg0, arg0)



    @skipIfRocm

    def test_too_high_shared_mem(self):

        @triton.jit

        def simple_kernel(arg0, arg1):

            x = tl.load(arg0)

            y = arg1

            tl.store(arg0, x + y)



        arg0 = torch.zeros(1, dtype=torch.int32, device="cuda")

        arg1 = 5

        args = (arg0, arg1)

        compiled_kernel = simple_kernel[(1,)](*args)

                                         

        compiled_kernel.shared = 99999999

        self.assertRaisesRegex(

            RuntimeError,

            "out of resource: simple_kernel",

            lambda: self._make_launcher(compiled_kernel),

        )



    @skipIfRocm

    def test_kernel_empty_tensor(self):

                                                                    

                          

                        

                                               



                                     

                                                      

                                          

                                           



        @triton.jit

        def triton_poi_fused_cat_0(

            in_ptr0, in_ptr1, out_ptr0, ks0, xnumel, XBLOCK: tl.constexpr

        ):

            xoffset = tl.program_id(0).to(tl.int64) * XBLOCK

            xindex = xoffset + tl.arange(0, XBLOCK)[:].to(tl.int64)

            xmask = xindex < xnumel

            x0 = xindex

            tmp0 = x0

            tmp3 = ks0

            tmp4 = tmp0 < tmp3

            tmp5 = tl.load(

                in_ptr0 + (x0), xmask & tmp4, eviction_policy="evict_last", other=0.0

            )

            tmp6 = 4.0

            tmp7 = tmp5 * tmp6

            tmp8 = tl.full(tmp7.shape, 0.0, tmp7.dtype)

            tmp9 = tl.where(tmp4, tmp7, tmp8)

            tmp10 = tmp0 >= tmp3

            tmp13 = tl.load(

                in_ptr1 + (x0 + ((-1) * ks0)),

                xmask & tmp10,

                eviction_policy="evict_last",

                other=0.0,

            )

            tmp14 = 10.0

            tmp15 = tmp13 + tmp14

            tmp16 = tl.full(tmp15.shape, 0.0, tmp15.dtype)

            tmp17 = tl.where(tmp10, tmp15, tmp16)

            tmp18 = tl.where(tmp4, tmp9, tmp17)

            tl.store(out_ptr0 + (x0), tmp18, xmask)



        arg0 = 0

        arg1 = torch.randn(0, device="cuda")

        arg2 = torch.randn(20, device="cuda")

        buf0 = torch.empty(20, device="cuda")

        buf1 = torch.empty(20, device="cuda")

        xnumel = 20 + arg0

        compiled_kernel = triton_poi_fused_cat_0[(1,)](

            arg1, arg2, buf0, arg0, xnumel, XBLOCK=32

        )

        launcher = self._make_launcher(compiled_kernel)



        device_interface = get_interface_for_device("cuda")

        stream = device_interface.get_raw_stream(device_interface.current_device())



        launcher.run(1, 1, 1, stream, arg1, arg2, buf1, arg0, xnumel)

        self.assertEqual(buf0, buf1)



    @skipIfRocm

    def test_kernel_many_args(self):

        N = 200

                            

        args = [f"arg_{i}" for i in range(N)]

        decl = ", ".join(args)

        sums = [f"    total += arg_{i}" for i in range(N)]

        sums_str = "\n".join(sums)



        template = f"""
from torch._inductor.runtime.triton_compat import tl, triton
@triton.jit
def kernel_many_args(out_tensor, {decl}):
    out = tl.load(out_tensor)
    total = out
{sums_str}
    tl.store(out_tensor, total)
        """



        result = PyCodeCache.load(template.lstrip())



        kernel_args = tuple(random.random() for _ in range(N))

        buf0 = torch.zeros(1, device="cuda")

        compiled_kernel = result.kernel_many_args[1,](buf0, *kernel_args)

        launcher = self._make_launcher(compiled_kernel)

        device_interface = get_interface_for_device("cuda")

        stream = device_interface.get_raw_stream(device_interface.current_device())

        buf1 = torch.zeros(1, device="cuda")

        launcher.run(1, 1, 1, stream, buf1, *kernel_args)

        self.assertEqual(buf0, buf1)





@requires_cuda_and_triton

@torch._inductor.config.patch(

    {"use_static_cuda_launcher": True, "strict_static_cuda_launcher": True}

)

class TestStaticTritonCompileResult(TestCase):

    



    @skipIfRocm

    def test_basic_compile(self):

        @torch.compile

        def foo(x, y):

            return x + y



        x = torch.randn(10, device="cuda")

        y = torch.randn(10, device="cuda")

        self.assertEqual(foo(x, y), x + y)



    @skipIfRocm

                                                                                 

    @torch._inductor.config.patch("compile_threads", 1)

    def test_incompatible_code(self):

                                    

        @triton.jit

        def custom_kernel(arg_0, arg_1):

            x = tl.load(arg_0)

            y = arg_1

            tl.store(arg_0, x + y)



        @torch.compile

        def foo(x):

            custom_kernel[1,](x, 5)

            return x



        x = torch.randn(1, device="cuda")

        self.assertRaisesRegex(

            torch._inductor.exc.InductorError,

            "CannotStaticallyLaunchKernel: User defined triton kernel",

            lambda: foo(x),

        )



    @skipIfRocm

                                                                                 

    @torch._inductor.config.patch(

        {"compile_threads": 1, "static_launch_user_defined_triton_kernels": True}

    )

    def test_static_launch_user_defined_triton_kernels(self):

                                    

        @triton.jit

        def custom_kernel(arg_0, arg_1):

            x = tl.load(arg_0)

            y = arg_1

            tl.store(arg_0, x + y)



        @torch.compile

        def foo(x):

            custom_kernel[1,](x, 5)

            return x



        x = torch.randn(1, device="cuda")

        x2 = x.clone().detach_()

        self.assertEqual(foo(x), x2 + 5)



    @skipIfRocm

    def test_empty_tensor(self):

        @torch.compile()

        def foo(x, y):

            return torch.cat(((x * 4), y + 10))



        x = torch.rand(0, device="cuda")

        torch._dynamo.decorators.mark_unbacked(x, 0)

        y = torch.rand(20, device="cuda")

        result = foo(x, y)

        self.assertEqual(result, torch.cat(((x * 4), y + 10)))



    @skipIfRocm

    def test_any(self):

        def fn(x):

            return (

                x.any(-1),

                x.isinf().any(),

                torch.all(x.isinf(), dim=0),

                torch.all(torch.logical_not(x.isinf())),

            )



        compiled_fn = torch.compile(fn)

        arg = -torch.rand(64, device="cuda", dtype=torch.float64)

        eager_result = fn(arg)

        compiled_result = compiled_fn(arg)

        self.assertEqual(eager_result, compiled_result)

        arg[1] = float("inf")

        eager_result = fn(arg)

        compiled_result = compiled_fn(arg)

        self.assertEqual(eager_result, compiled_result)



    @skipIfRocm

    def test_disable_static_cuda_launcher(self):

        @torch.compile

        def fn(x, y):

            return torch.cat(((x * 4), y + 10))



                                                            

        with torch._inductor.config.patch("use_static_cuda_launcher", False):

            x = torch.rand(20, device="cuda")

            y = torch.rand(20, device="cuda")

            with mock.patch(

                "torch._inductor.runtime.triton_heuristics.StaticTritonCompileResult.make_launcher"

            ) as mocked:

                result = fn(x, y)

                mocked.assert_not_called()



            self.assertEqual(result, torch.cat(((x * 4), y + 10)))





if __name__ == "__main__":

    from torch._inductor.test_case import run_tests



    run_tests()

