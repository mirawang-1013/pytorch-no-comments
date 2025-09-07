import os

import subprocess

import sysconfig

from typing import Any, Optional



from torch.utils._triton import has_triton





def _find_nvshmem_device_library() -> str:

    paths = [os.path.join(sysconfig.get_path("purelib"), "nvidia", "nvshmem", "lib")]



                                          

    common_paths = [

        "/usr/local/lib",

        "/usr/lib",

        "/opt/nvidia/nvshmem/lib",

    ]

    paths.extend(common_paths)



    try:

        import torch



        torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")

        so_path = os.path.join(torch_lib, "libtorch_nvshmem.so")



        if os.path.exists(so_path):

            try:

                result = subprocess.run(

                    ["readelf", "-d", so_path],

                    capture_output=True,

                    text=True,

                    check=True,

                )



                for line in result.stdout.splitlines():

                    if ("RPATH" in line or "RUNPATH" in line) and "[" in line:

                        rpath = line.split("[", 1)[1].split("]", 1)[0]

                        for p in rpath.split(":"):

                            p = p.strip().replace("$ORIGIN", torch_lib)

                            if p and p not in paths:

                                paths.append(p)

            except subprocess.CalledProcessError:

                pass



    except ImportError:

        pass



    for path in paths:

        device_lib = os.path.join(path, "libnvshmem_device.bc")

        if os.path.exists(device_lib):

            return device_lib



    raise RuntimeError(f"NVSHMEM device library not found. Searched: {paths}")





def enable_triton(lib_dir: Optional[str] = None) -> dict[str, str]:

    

    import triton



    from torch._C._distributed_c10d import _nvshmemx_cumodule_init



    if lib_dir is not None:

        lib_path = os.path.join(lib_dir, "libnvshmem_device.bc")

        if not os.path.exists(lib_path):

            raise RuntimeError(

                f"NVSHMEM device library not found at specified path: {lib_path}"

            )

    else:

                                                          

        lib_path = _find_nvshmem_device_library()



    extern_libs = {"libnvshmem_device": lib_path}



                                                     

    def nvshmem_init_hook(*args, **kwargs) -> None:                                

        jit_function = kwargs["fn"].jit_function

                                                                                       

        if "nvshmem" in jit_function.fn.__name__:

            key = kwargs["key"]

            device = kwargs["compile"]["device"]

            jit_function = kwargs["fn"].jit_function

            kernel_cache, _, _, _ = jit_function.device_caches[device]

            kernel = kernel_cache.get(key, None)

            if kernel is not None:

                kernel.run

                _nvshmemx_cumodule_init(kernel.module)



                                                  

    triton.knobs.runtime.jit_post_compile_hook = nvshmem_init_hook



                                                                        

    return extern_libs





if has_triton():

    import triton

    import triton.language as tl

    from triton.language import core



    @triton.jit                      

    def put(dest, source, nelems, pe):                                

        

        tl.static_assert(dest.type == source.type)

        nbytes = nelems * dest.type.element_ty.itemsize

        return putmem_block_extern_wrapper(

            dest.to(tl.int64), source.to(tl.int64), nbytes, pe

        )



    @core.extern

    def putmem_block_extern_wrapper(dest, source, size_bytes, pe, _semantic=None):                                

        

        return core.extern_elementwise(

            "",

            "",

            [dest, source, size_bytes, pe],

            {

                (

                    core.dtype("int64"),            

                    core.dtype("int64"),              

                    core.dtype("int64"),                 

                    core.dtype("int64"),             

                ): ("nvshmemx_putmem_block", core.dtype("int32"))

            },

            is_pure=False,

            _semantic=_semantic,

        )



    @triton.jit                      

    def get(dest, source, nelems, pe):                                

        

        tl.static_assert(dest.type == source.type)

        nbytes = nelems * dest.type.element_ty.itemsize

        return getmem_block_extern_wrapper(

            dest.to(tl.int64), source.to(tl.int64), nbytes, pe

        )



    @core.extern

    def getmem_block_extern_wrapper(dest, source, size_bytes, pe, _semantic=None):                                

        

        return core.extern_elementwise(

            "",

            "",

            [dest, source, size_bytes, pe],

            {

                (

                    core.dtype("int64"),            

                    core.dtype("int64"),              

                    core.dtype("int64"),                 

                    core.dtype("int64"),             

                ): ("nvshmemx_getmem_block", core.dtype("int32"))

            },

            is_pure=False,

            _semantic=_semantic,

        )



    @core.extern

    def putmem_signal_block(                                

        dst,

        src,

        size_bytes,

        sig_addr,

        signal,

        sig_op,

        pe,

        _semantic=None,

    ):                                

        

        return core.extern_elementwise(

            "",

            "",

            [dst, src, size_bytes, sig_addr, signal, sig_op, pe],

            {

                (

                    core.dtype("int64"),

                    core.dtype("int64"),

                    core.dtype("int64"),

                    core.dtype("int64"),

                    core.dtype("int64"),

                    core.dtype("int64"),

                    core.dtype("int64"),

                ): ("nvshmemx_putmem_signal_block", core.dtype("int32"))

            },

            is_pure=False,

            _semantic=_semantic,

        )



                                



    @triton.jit                      

    def wait_until(ivar, cmp_op, cmp_val):                                

        

        tl.static_assert(

            ivar.type.element_ty.itemsize == 8,

            "wait_until expects a 64-bit type for the synchronization variable",

        )

        return wait_until_extern_wrapper(ivar.to(tl.int64), cmp_op, cmp_val)



    @core.extern

    def wait_until_extern_wrapper(ivar, cmp, cmp_val, _semantic=None):                                

        return core.extern_elementwise(

            "",

            "",

            [ivar, cmp, cmp_val],

            {

                (

                    core.dtype("int64"),

                    core.dtype("int64"),

                    core.dtype("int64"),

                ): ("nvshmem_longlong_wait_until", core.dtype("int32"))

            },

            is_pure=False,

            _semantic=_semantic,

        )



    @core.extern

    def signal_wait_until(sig_addr, cmp, cmp_val, _semantic=None):                                

        

        return core.extern_elementwise(

            "",

            "",

            [sig_addr, cmp, cmp_val],

            {

                (

                    core.dtype("int64"),

                    core.dtype("int64"),

                    core.dtype("int64"),

                ): ("nvshmem_signal_wait_until", core.dtype("int32"))

            },

            is_pure=False,

            _semantic=_semantic,

        )



    @core.extern

    def signal_op(sig_addr, signal, sig_op, pe, _semantic=None):                                

        

        return core.extern_elementwise(

            "",

            "",

            [sig_addr, signal, sig_op, pe],

            {

                (

                    core.dtype("int64"),

                    core.dtype("int64"),

                    core.dtype("int64"),

                    core.dtype("int64"),

                ): ("nvshmemx_signal_op", core.dtype("int32"))

            },

            is_pure=False,

            _semantic=_semantic,

        )



                                

    @core.extern

    def fence(_semantic=None):                                

        

        return core.extern_elementwise(

            "",

            "",

            [],

            {

                (): ("nvshmem_fence", core.dtype("int32")),

            },

            is_pure=False,

            _semantic=_semantic,

        )



    @core.extern

    def quiet(_semantic=None):                                

        

        return core.extern_elementwise(

            "",

            "",

            [],

            {

                (): ("nvshmem_quiet", core.dtype("int32")),

            },

            is_pure=False,

            _semantic=_semantic,

        )



                               

    @core.extern

    def my_pe(_semantic=None):                                

        

        return core.extern_elementwise(

            "",

            "",

            [],

            {(): ("nvshmem_my_pe", core.dtype("int32"))},

            is_pure=True,

            _semantic=_semantic,

        )



    @core.extern

    def n_pes(_semantic=None):                                

        

        return core.extern_elementwise(

            "",

            "",

            [],

            {(): ("nvshmem_n_pes", core.dtype("int32"))},

            is_pure=True,

            _semantic=_semantic,

        )



                                

    @core.extern

    def barrier_all(_semantic=None):                                

        

        return core.extern_elementwise(

            "",

            "",

            [],

            {(): ("nvshmem_barrier_all", core.dtype("int32"))},

            is_pure=False,

            _semantic=_semantic,

        )



    @core.extern

    def sync_all(_semantic=None):                                

        

        return core.extern_elementwise(

            "",

            "",

            [],

            {(): ("nvshmem_sync_all", core.dtype("int32"))},

            is_pure=False,

            _semantic=_semantic,

        )



                                                             

    @triton.jit                      

    def alltoall(team, dest, source, nelems_per_pe):                                

        

        tl.static_assert(dest.type == source.type)

        size_bytes_per_pe = nelems_per_pe * dest.type.element_ty.itemsize

        return alltoallmem_block_extern_wrapper(

            team, dest.to(tl.int64), source.to(tl.int64), size_bytes_per_pe

        )



    @core.extern                      

    def alltoallmem_block_extern_wrapper(

        team: Any, dest: Any, source: Any, size_bytes: Any, _semantic: Any = None

    ) -> None:

        

        return core.extern_elementwise(

            "",

            "",

            [team, dest, source, size_bytes],

            {

                (

                    core.dtype("int64"),               

                    core.dtype("int64"),            

                    core.dtype("int64"),              

                    core.dtype("int64"),                 

                ): ("nvshmemx_alltoallmem_block", core.dtype("int32"))

            },

            is_pure=False,

            _semantic=_semantic,

        )



    @triton.jit                      

    def broadcast(team, dest, source, nelems, pe_root):                                

        

        tl.static_assert(dest.type == source.type)

        nbytes = nelems * dest.type.element_ty.itemsize

        return broadcastmem_block_extern_wrapper(

            team, dest.to(tl.int64), source.to(tl.int64), nbytes, pe_root

        )



    @core.extern                      

    def broadcastmem_block_extern_wrapper(

        team: Any,

        dest: Any,

        source: Any,

        size_bytes: Any,

        pe_root: Any,

        _semantic: Any = None,

    ) -> None:

        

        return core.extern_elementwise(

            "",

            "",

            [team, dest, source, size_bytes, pe_root],

            {

                (

                    core.dtype("int64"),               

                    core.dtype("int64"),            

                    core.dtype("int64"),              

                    core.dtype("int64"),                 

                    core.dtype("int64"),           

                ): ("nvshmemx_broadcastmem_block", core.dtype("int32"))

            },

            is_pure=False,

            _semantic=_semantic,

        )



                         

    @triton.jit                      

    def reduce(team, dest, source, nreduce, operation: tl.constexpr):                                

        

        tl.static_assert(dest.type == source.type)

        dtype = dest.type.element_ty

        return reduce_extern_wrapper(

            team,

            dest.to(tl.int64),

            source.to(tl.int64),

            nreduce,

            operation,

            dtype,

        )



    @core.extern                      

    def reduce_extern_wrapper(

        team: Any,

        dest: Any,

        source: Any,

        nreduce: Any,

        operation: str,

        dtype: Any,

        _semantic: Any = None,

    ) -> None:

        

                                                              

        DTYPE_TO_NVSHMEM_MAP = {

            "int8": "int8",

            "int16": "int16",

            "int32": "int32",

            "int64": "int64",

            "uint8": "uint8",

            "uint16": "uint16",

            "uint32": "uint32",

            "uint64": "uint64",

            "fp16": "half",

            "bf16": "bfloat16",

            "fp32": "float",

            "fp64": "double",

        }



                                                                       

        dtype_name = str(dtype).replace("tl.", "")



        if dtype_name not in DTYPE_TO_NVSHMEM_MAP:

            raise TypeError(

                f"Unsupported reduction dtype: {dtype_name}. Supported dtypes: {list(DTYPE_TO_NVSHMEM_MAP.keys())}"

            )



                                                         

        op_name = operation.value if hasattr(operation, "value") else operation



                                         

        supported_ops = {"sum", "max", "min", "prod"}

        if op_name not in supported_ops:

            raise ValueError(

                f"Unsupported reduction operation: '{op_name}'. Supported ops are {supported_ops}"

            )



                                                                 

        nvshmem_typename = DTYPE_TO_NVSHMEM_MAP.get(dtype_name)

        if nvshmem_typename is None:

            raise TypeError(

                f"Unsupported reduction dtype: {dtype_name}. Supported dtypes are {list(DTYPE_TO_NVSHMEM_MAP.keys())}"

            )



                                        

        nvshmem_func = f"nvshmem_{nvshmem_typename}_{op_name}_reduce"



                                                                                             

        signature = (

            core.dtype("int64"),               

            core.dtype("int64"),                       

            core.dtype("int64"),                  

            core.dtype("int64"),                      

        )



        return core.extern_elementwise(

            "",

            "",

            [team, dest, source, nreduce],

            {signature: (nvshmem_func, core.dtype("int32"))},

            is_pure=False,

            _semantic=_semantic,

        )

