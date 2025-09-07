                     



r"""This file is allowed to initialize CUDA context when imported."""



import functools

import torch

import torch.cuda

from torch.testing._internal.common_utils import LazyVal, TEST_NUMBA, TEST_WITH_ROCM, TEST_CUDA, IS_WINDOWS, IS_MACOS

import inspect

import contextlib

import os

import unittest





CUDA_ALREADY_INITIALIZED_ON_IMPORT = torch.cuda.is_initialized()





TEST_MULTIGPU = TEST_CUDA and torch.cuda.device_count() >= 2

CUDA_DEVICE = torch.device("cuda:0") if TEST_CUDA else None

                                                               

if TEST_WITH_ROCM:

    TEST_CUDNN = LazyVal(lambda: TEST_CUDA)

else:

    TEST_CUDNN = LazyVal(lambda: TEST_CUDA and torch.backends.cudnn.is_acceptable(torch.tensor(1., device=CUDA_DEVICE)))



TEST_CUDNN_VERSION = LazyVal(lambda: torch.backends.cudnn.version() if TEST_CUDNN else 0)



SM53OrLater = LazyVal(lambda: torch.cuda.is_available() and torch.cuda.get_device_capability() >= (5, 3))

SM60OrLater = LazyVal(lambda: torch.cuda.is_available() and torch.cuda.get_device_capability() >= (6, 0))

SM70OrLater = LazyVal(lambda: torch.cuda.is_available() and torch.cuda.get_device_capability() >= (7, 0))

SM75OrLater = LazyVal(lambda: torch.cuda.is_available() and torch.cuda.get_device_capability() >= (7, 5))

SM80OrLater = LazyVal(lambda: torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0))

SM89OrLater = LazyVal(lambda: torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9))

SM90OrLater = LazyVal(lambda: torch.cuda.is_available() and torch.cuda.get_device_capability() >= (9, 0))

SM100OrLater = LazyVal(lambda: torch.cuda.is_available() and torch.cuda.get_device_capability() >= (10, 0))

SM120OrLater = LazyVal(lambda: torch.cuda.is_available() and torch.cuda.get_device_capability() >= (12, 0))



IS_THOR = LazyVal(lambda: torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10

                  and torch.cuda.get_device_capability()[1] > 0)

IS_JETSON = LazyVal(lambda: torch.cuda.is_available() and (torch.cuda.get_device_capability() in [(7, 2), (8, 7)] or IS_THOR))

IS_SM89 = LazyVal(lambda: torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 9))

IS_SM90 = LazyVal(lambda: torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0))



def evaluate_gfx_arch_within(arch_list):

    if not torch.cuda.is_available():

        return False

    gcn_arch_name = torch.cuda.get_device_properties('cuda').gcnArchName

    effective_arch = os.environ.get('PYTORCH_DEBUG_FLASH_ATTENTION_GCN_ARCH_OVERRIDE', gcn_arch_name)

                                                                        

                                                 

    return any(arch in effective_arch for arch in arch_list)



def CDNA3OrLater():

    return evaluate_gfx_arch_within(["gfx940", "gfx941", "gfx942", "gfx950"])



def CDNA2OrLater():

    return evaluate_gfx_arch_within(["gfx90a", "gfx942"])



def evaluate_platform_supports_flash_attention():

    if TEST_WITH_ROCM:

        arch_list = ["gfx90a", "gfx942", "gfx1100", "gfx1201", "gfx950"]

        if os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "0") != "0":

            arch_list += ["gfx1101", "gfx1150", "gfx1151", "gfx1200"]

        return evaluate_gfx_arch_within(arch_list)

    if TEST_CUDA:

        return not IS_WINDOWS and SM80OrLater

    return False



def evaluate_platform_supports_efficient_attention():

    if TEST_WITH_ROCM:

        arch_list = ["gfx90a", "gfx942", "gfx1100", "gfx1201", "gfx950"]

        if os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "0") != "0":

            arch_list += ["gfx1101", "gfx1150", "gfx1151", "gfx1200"]

        return evaluate_gfx_arch_within(arch_list)

    if TEST_CUDA:

        return True

    return False



def evaluate_platform_supports_cudnn_attention():

    return (not TEST_WITH_ROCM) and SM80OrLater and (TEST_CUDNN_VERSION >= 90000)



PLATFORM_SUPPORTS_FLASH_ATTENTION: bool = LazyVal(lambda: evaluate_platform_supports_flash_attention())

PLATFORM_SUPPORTS_MEM_EFF_ATTENTION: bool = LazyVal(lambda: evaluate_platform_supports_efficient_attention())

PLATFORM_SUPPORTS_CUDNN_ATTENTION: bool = LazyVal(lambda: evaluate_platform_supports_cudnn_attention())

                                                                                                                    

PLATFORM_SUPPORTS_FUSED_ATTENTION: bool = LazyVal(lambda: PLATFORM_SUPPORTS_FLASH_ATTENTION or

                                                  PLATFORM_SUPPORTS_CUDNN_ATTENTION or

                                                  PLATFORM_SUPPORTS_MEM_EFF_ATTENTION)



PLATFORM_SUPPORTS_FUSED_SDPA: bool = TEST_CUDA and not TEST_WITH_ROCM



PLATFORM_SUPPORTS_BF16: bool = LazyVal(lambda: TEST_CUDA and SM80OrLater)



def evaluate_platform_supports_fp8():

    if torch.cuda.is_available():

        if torch.version.hip:

            ROCM_VERSION = tuple(int(v) for v in torch.version.hip.split('.')[:2])

            archs = ['gfx94']

            if ROCM_VERSION >= (6, 3):

                archs.extend(['gfx120'])

            if ROCM_VERSION >= (6, 5):

                archs.append('gfx95')

            for arch in archs:

                if arch in torch.cuda.get_device_properties(0).gcnArchName:

                    return True

        else:

            return SM90OrLater or torch.cuda.get_device_capability() == (8, 9)

    return False



def evaluate_platform_supports_fp8_grouped_gemm():

    if torch.cuda.is_available():

        if torch.version.hip:

            if "USE_FBGEMM_GENAI" not in torch.__config__.show():

                return False

            archs = ['gfx942']

            for arch in archs:

                if arch in torch.cuda.get_device_properties(0).gcnArchName:

                    return True

        else:

            return SM90OrLater and not SM100OrLater

    return False



def evaluate_platform_supports_mx_gemm():

    if torch.cuda.is_available():

        if torch.version.hip:

            ROCM_VERSION = tuple(int(v) for v in torch.version.hip.split('.')[:2])

            if ROCM_VERSION >= (7, 0):

                return 'gfx950' in torch.cuda.get_device_properties(0).gcnArchName

        else:

            return SM100OrLater

    return False



PLATFORM_SUPPORTS_MX_GEMM: bool = LazyVal(lambda: evaluate_platform_supports_mx_gemm())

PLATFORM_SUPPORTS_FP8: bool = LazyVal(lambda: evaluate_platform_supports_fp8())

PLATFORM_SUPPORTS_FP8_GROUPED_GEMM: bool = LazyVal(lambda: evaluate_platform_supports_fp8_grouped_gemm())



if TEST_NUMBA:

    try:

        import numba.cuda

        TEST_NUMBA_CUDA = numba.cuda.is_available()

    except Exception:

        TEST_NUMBA_CUDA = False

        TEST_NUMBA = False

else:

    TEST_NUMBA_CUDA = False



                                                                             

                            

__cuda_ctx_rng_initialized = False





                                                                              

def initialize_cuda_context_rng():

    global __cuda_ctx_rng_initialized

    assert TEST_CUDA, 'CUDA must be available when calling initialize_cuda_context_rng'

    if not __cuda_ctx_rng_initialized:

                                                          

        for i in range(torch.cuda.device_count()):

            torch.randn(1, device=f"cuda:{i}")

        __cuda_ctx_rng_initialized = True





@contextlib.contextmanager

def tf32_off():

    old_allow_tf32_matmul = torch.backends.cuda.matmul.allow_tf32

    try:

        torch.backends.cuda.matmul.allow_tf32 = False

        with torch.backends.cudnn.flags(enabled=None, benchmark=None, deterministic=None, allow_tf32=False):

            yield

    finally:

        torch.backends.cuda.matmul.allow_tf32 = old_allow_tf32_matmul





@contextlib.contextmanager

def tf32_on(self, tf32_precision=1e-5):

    if torch.version.hip:

        hip_allow_tf32 = os.environ.get("HIPBLASLT_ALLOW_TF32", None)

        os.environ["HIPBLASLT_ALLOW_TF32"] = "1"

    old_allow_tf32_matmul = torch.backends.cuda.matmul.allow_tf32

    old_precision = self.precision

    try:

        torch.backends.cuda.matmul.allow_tf32 = True

        self.precision = tf32_precision

        with torch.backends.cudnn.flags(enabled=None, benchmark=None, deterministic=None, allow_tf32=True):

            yield

    finally:

        if torch.version.hip:

            if hip_allow_tf32 is not None:

                os.environ["HIPBLASLT_ALLOW_TF32"] = hip_allow_tf32

            else:

                del os.environ["HIPBLASLT_ALLOW_TF32"]

        torch.backends.cuda.matmul.allow_tf32 = old_allow_tf32_matmul

        self.precision = old_precision





@contextlib.contextmanager

def tf32_enabled():

    

    old_allow_tf32_matmul = torch.backends.cuda.matmul.allow_tf32

    try:

        torch.backends.cuda.matmul.allow_tf32 = True

        with torch.backends.cudnn.flags(

            enabled=None, benchmark=None, deterministic=None, allow_tf32=True

        ):

            yield

    finally:

        torch.backends.cuda.matmul.allow_tf32 = old_allow_tf32_matmul





                                                                      

                                                                   

                                                                    

                        

                                                                             

                            

                                          

                          

                               

                                      

                                                                              

                                                                                  

                                                                                 

                            

 

                                                                               

                         

                      

                         

                              

                         

                                     

                         

                             

                                                                                         

                                                         

                                                                       

                                                                 

def tf32_on_and_off(tf32_precision=1e-5):

    def with_tf32_disabled(self, function_call):

        with tf32_off():

            function_call()



    def with_tf32_enabled(self, function_call):

        with tf32_on(self, tf32_precision):

            function_call()



    def wrapper(f):

        params = inspect.signature(f).parameters

        arg_names = tuple(params.keys())



        @functools.wraps(f)

        def wrapped(*args, **kwargs):

            kwargs.update(zip(arg_names, args))

            cond = torch.cuda.is_tf32_supported()

            if 'device' in kwargs:

                cond = cond and (torch.device(kwargs['device']).type == 'cuda')

            if 'dtype' in kwargs:

                cond = cond and (kwargs['dtype'] in {torch.float32, torch.complex64})

            if cond:

                with_tf32_disabled(kwargs['self'], lambda: f(**kwargs))

                with_tf32_enabled(kwargs['self'], lambda: f(**kwargs))

            else:

                f(**kwargs)



        return wrapped

    return wrapper





                                                                     

                                                                             

                                                                     

                                                                       

                    

def with_tf32_off(f):

    @functools.wraps(f)

    def wrapped(*args, **kwargs):

        with tf32_off():

            return f(*args, **kwargs)



    return wrapped



def _get_magma_version():

    if 'Magma' not in torch.__config__.show():

        return (0, 0)

    position = torch.__config__.show().find('Magma ')

    version_str = torch.__config__.show()[position + len('Magma '):].split('\n')[0]

    return tuple(int(x) for x in version_str.split("."))



def _get_torch_cuda_version():

    if torch.version.cuda is None:

        return (0, 0)

    cuda_version = str(torch.version.cuda)

    return tuple(int(x) for x in cuda_version.split("."))



def _get_torch_rocm_version():

    if not TEST_WITH_ROCM or torch.version.hip is None:

        return (0, 0)

    rocm_version = str(torch.version.hip)

    rocm_version = rocm_version.split("-", maxsplit=1)[0]                    

    return tuple(int(x) for x in rocm_version.split("."))



def _check_cusparse_generic_available():

    return not TEST_WITH_ROCM



def _check_hipsparse_generic_available():

    if not TEST_WITH_ROCM:

        return False

    if not torch.version.hip:

        return False



    rocm_version = str(torch.version.hip)

    rocm_version = rocm_version.split("-", maxsplit=1)[0]                    

    rocm_version_tuple = tuple(int(x) for x in rocm_version.split("."))

    return not (rocm_version_tuple is None or rocm_version_tuple < (5, 1))





TEST_CUSPARSE_GENERIC = _check_cusparse_generic_available()

TEST_HIPSPARSE_GENERIC = _check_hipsparse_generic_available()



                                              

def _create_scaling_models_optimizers(device="cuda", optimizer_ctor=torch.optim.SGD, optimizer_kwargs=None):

                                                                                     

                                                                                                    

    mod_control = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 8)).to(device=device)

    mod_scaling = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 8)).to(device=device)

    with torch.no_grad():

        for c, s in zip(mod_control.parameters(), mod_scaling.parameters()):

            s.copy_(c)



    kwargs = {"lr": 1.0}

    if optimizer_kwargs is not None:

        kwargs.update(optimizer_kwargs)

    opt_control = optimizer_ctor(mod_control.parameters(), **kwargs)

    opt_scaling = optimizer_ctor(mod_scaling.parameters(), **kwargs)



    return mod_control, mod_scaling, opt_control, opt_scaling



                                                            

def _create_scaling_case(device="cuda", dtype=torch.float, optimizer_ctor=torch.optim.SGD, optimizer_kwargs=None):

    data = [(torch.randn((8, 8), dtype=dtype, device=device), torch.randn((8, 8), dtype=dtype, device=device)),

            (torch.randn((8, 8), dtype=dtype, device=device), torch.randn((8, 8), dtype=dtype, device=device)),

            (torch.randn((8, 8), dtype=dtype, device=device), torch.randn((8, 8), dtype=dtype, device=device)),

            (torch.randn((8, 8), dtype=dtype, device=device), torch.randn((8, 8), dtype=dtype, device=device))]



    loss_fn = torch.nn.MSELoss().to(device)



    skip_iter = 2



    return _create_scaling_models_optimizers(

        device=device, optimizer_ctor=optimizer_ctor, optimizer_kwargs=optimizer_kwargs,

    ) + (data, loss_fn, skip_iter)





def xfailIfSM89(func):

    return func if not IS_SM89 else unittest.expectedFailure(func)



def xfailIfSM100OrLater(func):

    return func if not SM100OrLater else unittest.expectedFailure(func)



def xfailIfSM120OrLater(func):

    return func if not SM120OrLater else unittest.expectedFailure(func)



def xfailIfDistributedNotSupported(func):

    return func if not (IS_MACOS or IS_JETSON) else unittest.expectedFailure(func)



                                                          

if not CUDA_ALREADY_INITIALIZED_ON_IMPORT:

    assert not torch.cuda.is_initialized()

