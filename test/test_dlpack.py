                             



import torch

from torch.testing import make_tensor

from torch.testing._internal.common_device_type import (

    deviceCountAtLeast,

    dtypes,

    dtypesIfMPS,

    instantiate_device_type_tests,

    onlyCPU,

    onlyCUDA,

    onlyNativeDeviceTypes,

    skipCUDAIfNotRocm,

    skipCUDAIfRocm,

    skipMeta,

)

from torch.testing._internal.common_dtype import (

    all_mps_types_and,

    all_types_and_complex_and,

)

from torch.testing._internal.common_utils import (

    IS_JETSON,

    run_tests,

    skipIfMPS,

    skipIfTorchDynamo,

    TestCase,

)

from torch.utils.dlpack import DLDeviceType, from_dlpack, to_dlpack





                                               

                 

                        

 

                                                                               

                                                                   

class TensorDLPackWrapper:

    def __init__(self, tensor):

        self.tensor = tensor



    def __dlpack__(self, *args, **kwargs):

        return self.tensor.__dlpack__(*args, **kwargs)



    def __dlpack_device__(self, *args, **kwargs):

        return self.tensor.__dlpack_device__(*args, **kwargs)





class TestTorchDlPack(TestCase):

    exact_dtype = True



    @skipMeta

    @onlyNativeDeviceTypes

    @dtypes(

        *all_types_and_complex_and(

            torch.half,

            torch.bfloat16,

            torch.bool,

            torch.uint16,

            torch.uint32,

            torch.uint64,

        )

    )

    @dtypesIfMPS(*all_mps_types_and(torch.bool, torch.cfloat, torch.chalf))

    def test_dlpack_capsule_conversion(self, device, dtype):

        x = make_tensor((5,), dtype=dtype, device=device)

        z = from_dlpack(to_dlpack(x))

        self.assertEqual(z, x)



    @skipMeta

    @onlyNativeDeviceTypes

    @dtypes(

        *all_types_and_complex_and(

            torch.half,

            torch.bfloat16,

            torch.bool,

            torch.uint16,

            torch.uint32,

            torch.uint64,

        )

    )

    @dtypesIfMPS(*all_mps_types_and(torch.bool, torch.cfloat, torch.chalf))

    def test_dlpack_protocol_conversion(self, device, dtype):

        x = make_tensor((5,), dtype=dtype, device=device)

        z = from_dlpack(x)

        self.assertEqual(z, x)



    @skipMeta

    @onlyNativeDeviceTypes

    def test_dlpack_shared_storage(self, device):

        dtype = torch.bfloat16 if device.startswith("mps") else torch.float64

        x = make_tensor((5,), dtype=dtype, device=device)

        z = from_dlpack(to_dlpack(x))

        z[0] = z[0] + 20.0

        self.assertEqual(z, x)



    @skipMeta

    @onlyCUDA

    @dtypes(*all_types_and_complex_and(torch.half, torch.bfloat16, torch.bool))

    def test_dlpack_conversion_with_streams(self, device, dtype):

                                                      

        stream = torch.cuda.Stream()

        with torch.cuda.stream(stream):

                                                  

            x = make_tensor((5,), dtype=dtype, device=device) + 1

                                                                

                                                           

                                                                         

                                              

        if IS_JETSON:

                                                                   

                                                   

            stream.synchronize()

        stream = torch.cuda.Stream()

        with torch.cuda.stream(stream):

            z = from_dlpack(x)

        stream.synchronize()

        self.assertEqual(z, x)



    @skipMeta

    @onlyNativeDeviceTypes

    @dtypes(

        *all_types_and_complex_and(

            torch.half,

            torch.bfloat16,

            torch.bool,

            torch.uint16,

            torch.uint32,

            torch.uint64,

        )

    )

    @dtypesIfMPS(*all_mps_types_and(torch.bool, torch.cfloat, torch.chalf))

    def test_from_dlpack(self, device, dtype):

        x = make_tensor((5,), dtype=dtype, device=device)

        y = torch.from_dlpack(x)

        self.assertEqual(x, y)



    @skipMeta

    @skipIfMPS                                      

    @onlyNativeDeviceTypes

    @dtypes(

        *all_types_and_complex_and(

            torch.half,

            torch.bfloat16,

            torch.bool,

            torch.uint16,

            torch.uint32,

            torch.uint64,

        )

    )

    def test_from_dlpack_noncontinguous(self, device, dtype):

        x = make_tensor((25,), dtype=dtype, device=device).reshape(5, 5)



        y1 = x[0]

        y1_dl = torch.from_dlpack(y1)

        self.assertEqual(y1, y1_dl)



        y2 = x[:, 0]

        y2_dl = torch.from_dlpack(y2)

        self.assertEqual(y2, y2_dl)



        y3 = x[1, :]

        y3_dl = torch.from_dlpack(y3)

        self.assertEqual(y3, y3_dl)



        y4 = x[1]

        y4_dl = torch.from_dlpack(y4)

        self.assertEqual(y4, y4_dl)



        y5 = x.t()

        y5_dl = torch.from_dlpack(y5)

        self.assertEqual(y5, y5_dl)



    @skipMeta

    @onlyCUDA

    @dtypes(*all_types_and_complex_and(torch.half, torch.bfloat16, torch.bool))

    def test_dlpack_conversion_with_diff_streams(self, device, dtype):

        stream_a = torch.cuda.Stream()

        stream_b = torch.cuda.Stream()

                                                                

                                                           

                                                                            

                                                                             

        with torch.cuda.stream(stream_a):

            x = make_tensor((5,), dtype=dtype, device=device) + 1

            z = torch.from_dlpack(x.__dlpack__(stream=stream_b.cuda_stream))

            stream_a.synchronize()

        stream_b.synchronize()

        self.assertEqual(z, x)



    @skipMeta

    @onlyNativeDeviceTypes

    @dtypes(

        *all_types_and_complex_and(

            torch.half,

            torch.bfloat16,

            torch.bool,

            torch.uint16,

            torch.uint32,

            torch.uint64,

        )

    )

    @dtypesIfMPS(*all_mps_types_and(torch.bool, torch.cfloat, torch.chalf))

    def test_from_dlpack_dtype(self, device, dtype):

        x = make_tensor((5,), dtype=dtype, device=device)

        y = torch.from_dlpack(x)

        assert x.dtype == y.dtype



    @skipMeta

    @onlyCUDA

    def test_dlpack_default_stream(self, device):

        class DLPackTensor:

            def __init__(self, tensor):

                self.tensor = tensor



            def __dlpack_device__(self):

                return self.tensor.__dlpack_device__()



            def __dlpack__(self, stream=None):

                if torch.version.hip is None:

                    assert stream == 1

                else:

                    assert stream == 0

                capsule = self.tensor.__dlpack__(stream=stream)

                return capsule



                                                      

        with torch.cuda.stream(torch.cuda.default_stream()):

            x = DLPackTensor(make_tensor((5,), dtype=torch.float32, device=device))

            from_dlpack(x)



    @skipMeta

    @onlyCUDA

    @skipCUDAIfRocm

    def test_dlpack_convert_default_stream(self, device):

                                                         

                                                         

                                                      

        torch.cuda.default_stream().synchronize()

                                                          

                                                      

        side_stream = torch.cuda.Stream()

        with torch.cuda.stream(side_stream):

            x = torch.zeros(1, device=device)

            torch.cuda._sleep(2**20)

            self.assertTrue(torch.cuda.default_stream().query())

            x.__dlpack__(stream=1)

                                                                                

        self.assertFalse(torch.cuda.default_stream().query())



    @skipMeta

    @onlyNativeDeviceTypes

    @dtypes(*all_types_and_complex_and(torch.half, torch.bfloat16))

    def test_dlpack_tensor_invalid_stream(self, device, dtype):

        with self.assertRaises(TypeError):

            x = make_tensor((5,), dtype=dtype, device=device)

            x.__dlpack__(stream=object())



    @skipMeta

    @onlyCUDA

    @skipCUDAIfRocm

    def test_dlpack_cuda_per_thread_stream(self, device):

                                                                                   

                                                              

        x = make_tensor((5,), dtype=torch.float32, device=device)

        with self.assertRaisesRegex(

            BufferError, "per-thread default stream is not supported"

        ):

            x.__dlpack__(stream=2)



    @skipMeta

    @onlyCUDA

    @skipCUDAIfNotRocm

    def test_dlpack_invalid_rocm_streams(self, device):

                                                                          

        def test(x, stream):

            with self.assertRaisesRegex(

                AssertionError, r"unsupported stream on ROCm: \d"

            ):

                x.__dlpack__(stream=stream)



        x = make_tensor((5,), dtype=torch.float32, device=device)

        test(x, stream=1)

        test(x, stream=2)



    @skipMeta

    @onlyCUDA

    @skipCUDAIfRocm

    def test_dlpack_invalid_cuda_streams(self, device):

        x = make_tensor((5,), dtype=torch.float32, device=device)

        with self.assertRaisesRegex(AssertionError, r"unsupported stream on CUDA: \d"):

            x.__dlpack__(stream=0)



    @skipMeta

    def test_dlpack_invalid_cpu_stream(self):

        x = make_tensor((5,), dtype=torch.float32, device="cpu")

        with self.assertRaisesRegex(AssertionError, r"stream should be None on cpu."):

            x.__dlpack__(stream=0)



    @skipMeta

    @onlyCUDA

    @deviceCountAtLeast(2)

    def test_dlpack_tensor_on_different_device(self, devices):

        dev0, dev1 = devices[:2]



        with torch.device(dev0):

            x = make_tensor((5,), dtype=torch.float32, device=dev0)



        with self.assertRaisesRegex(

            BufferError, r"Can't export tensors on a different CUDA device"

        ):

            with torch.device(dev1):

                x.__dlpack__()



                                                                              

    @skipMeta

    def test_dlpack_export_requires_grad(self):

        x = torch.zeros(10, dtype=torch.float32, requires_grad=True)

        with self.assertRaisesRegex(BufferError, r"require gradient"):

            x.__dlpack__()



    @skipMeta

    def test_dlpack_export_is_conj(self):

        x = torch.tensor([-1 + 1j, -2 + 2j, 3 - 3j])

        y = torch.conj(x)

        with self.assertRaisesRegex(BufferError, r"conjugate bit"):

            y.__dlpack__()



    @skipMeta

    def test_dlpack_export_non_strided(self):

        x = torch.sparse_coo_tensor([[0]], [1], size=(1,))

        y = torch.conj(x)

        with self.assertRaisesRegex(BufferError, r"strided"):

            y.__dlpack__()



    @skipMeta

    def test_dlpack_normalize_strides(self):

        x = torch.rand(16)

        y = x[::3][:1]

        self.assertEqual(y.shape, (1,))

        self.assertEqual(y.stride(), (3,))

        z = from_dlpack(y)

        self.assertEqual(z.shape, (1,))

                                                           

        self.assertEqual(z.stride(), (1,))



    @skipMeta

    @onlyNativeDeviceTypes

    def test_automatically_select_in_creation(self, device):

                                                                     

        tensor = torch.rand(10)

        wrap = TensorDLPackWrapper(tensor)

                                               

                                                                                 

                                                                                

                     

        new_tensor = torch.tensor(wrap)

        self.assertEqual(tensor, new_tensor)



    @skipMeta

    @skipIfTorchDynamo("__dlpack__ doesn't work with dynamo")

    @onlyNativeDeviceTypes

    def test_max_version(self, device):

        def capsule_name(kwargs):

            is_versioned = "max_version" in kwargs and kwargs["max_version"][0] >= 1

            return "dltensor_versioned" if is_versioned else "dltensor"



        def test(device, **kwargs):

            inp = make_tensor((5,), dtype=torch.float32, device=device)



                                                                                           

                                         

            capsule = inp.__dlpack__(**kwargs)

            self.assertRegex(

                str(capsule), f"""capsule object "{capsule_name(kwargs)}" at"""

            )



            out = torch.from_dlpack(capsule)

            self.assertEqual(inp, out)



                                                                            

        test(device)

                                                    

        test(device, max_version=(0, 8))

                                                     

        test(device, max_version=(1, 0))

                               

                                                                             

        test(device, max_version=(2, 0))



    @skipMeta

    @onlyCPU

    @dtypes(

                                                              

        *all_types_and_complex_and(

            torch.half,

            torch.uint16,

            torch.uint32,

            torch.uint64,

        )

    )

    def test_numpy_dlpack_protocol_conversion(self, device, dtype):

        import numpy as np



        t = make_tensor((5,), dtype=dtype, device=device)



        if hasattr(np, "from_dlpack"):

                                                                    

                                                                        

                                               

            arr = np.from_dlpack(t)

            self.assertEqual(t, arr)



                                                                       

                                                                    

                                                                           

        t_arr = t.numpy()



                                                      

        res = from_dlpack(t_arr)



        self.assertEqual(t, res)

        self.assertEqual(t.data_ptr(), res.data_ptr())



    def _test_from_dlpack(self, device, out_device=None, copy=None):

        if isinstance(device, str):

            device = torch.device(device)



        inp = make_tensor((5,), dtype=torch.float32, device=device)

        out = torch.from_dlpack(inp, device=out_device, copy=copy)



        if out_device is None:

            out_device = device

        if isinstance(out_device, str):

            out_device = torch.device(out_device)



        self.assertEqual(inp, out)

        self.assertEqual(out.device, out_device)



                                                         

                                                    

                                                                               

        if copy is False or (copy is None and device == out_device):

            self.assertEqual(inp.data_ptr(), out.data_ptr())

        else:

                                              

            self.assertNotEqual(inp.data_ptr(), out.data_ptr())



    @skipMeta

    @onlyCUDA

    def test_copy(self, device):

                                        

        self._test_from_dlpack(device, copy=True)

        self._test_from_dlpack(device, out_device=device, copy=True)

                                                                               

        self._test_from_dlpack(device, out_device="cpu")

        self._test_from_dlpack(device, out_device="cpu", copy=True)



    @skipMeta

    @onlyCUDA

    def test_no_copy(self, device):

                                                         

        self._test_from_dlpack(device)

        self._test_from_dlpack(device, copy=False)

        self._test_from_dlpack(device, out_device=device)

        self._test_from_dlpack(device, out_device=device, copy=False)



    @skipMeta

    @onlyCUDA

    def test_needs_copy_error(self, device):

        with self.assertRaisesRegex(ValueError, r"cannot move .* tensor from .*"):

            self._test_from_dlpack(device, out_device="cpu", copy=False)



    @skipMeta

    @onlyNativeDeviceTypes

    def test_unsupported_device_error(self, device):

        inp = make_tensor((5,), dtype=torch.float32, device=device)

        dl_device_type = DLDeviceType.kDLHexagon



        with self.assertRaisesRegex(

            BufferError, f"Unsupported device_type: {int(dl_device_type)}"

        ):

            inp.__dlpack__(max_version=(1, 0), dl_device=(dl_device_type, 0))



    @skipMeta

    @onlyCPU

    def test_dlpack_unsupported_dtype_error(self, device):

        inp = make_tensor((5,), dtype=torch.float32, device=device).to(

            torch.float8_e4m3fn

        )



        with self.assertRaisesRegex(

            BufferError, ".* types are not supported by dlpack"

        ):

            from_dlpack(inp)





instantiate_device_type_tests(TestTorchDlPack, globals(), allow_mps=True)



if __name__ == "__main__":

    run_tests()

