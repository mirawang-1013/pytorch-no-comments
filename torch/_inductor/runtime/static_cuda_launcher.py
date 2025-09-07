import functools

import os

from typing import Any, Optional

from typing_extensions import Unpack



from .triton_compat import ASTSource, CompiledKernel, knobs as triton_knobs





class StaticallyLaunchedCudaKernel:

    



    def __init__(self, kernel: CompiledKernel) -> None:

        self.name = kernel.src.fn.__name__

        self.cubin_raw = kernel.asm.get("cubin", None)

        self.cubin_path = kernel._cubin_path



                                                                            

        self.arg_names = kernel.src.fn.arg_names



                                                                     

                                                         

        self.declared_constexprs = kernel.src.fn.constexprs



        self.hash = kernel.hash



        if triton_knobs is None:

            launch_enter = kernel.__class__.launch_enter_hook

            launch_exit = kernel.__class__.launch_exit_hook

        else:

            launch_enter = triton_knobs.runtime.launch_enter_hook

            launch_exit = triton_knobs.runtime.launch_exit_hook



        if launch_enter is not None or launch_exit is not None:

            raise NotImplementedError(

                "We don't support launch enter or launch exit hooks"

            )

        self.num_warps = kernel.metadata.num_warps

        self.shared = (

            kernel.shared if hasattr(kernel, "shared") else kernel.metadata.shared

        )



        def needs_scratch_arg(scratch_name: str, param_name: str) -> bool:

            if hasattr(kernel.metadata, param_name):

                if getattr(kernel.metadata, param_name) > 0:

                    raise NotImplementedError(

                        f"{scratch_name} scratch not yet supported"

                    )

                return True

            return False



                                                                                                   

                                                                                 

                                                             

        self.has_global_scratch = needs_scratch_arg("Global", "global_scratch_size")

                                                                      

        self.has_profile_scratch = needs_scratch_arg("Profile", "profile_scratch_size")



        self.arg_tys = self.arg_ty_from_signature(kernel.src)

        self.function: Optional[int] = (

            None                                                

        )

        num_ctas = 1

        if hasattr(kernel, "num_ctas"):

            num_ctas = kernel.num_ctas

        elif hasattr(kernel, "metadata"):

            num_ctas = kernel.metadata.num_ctas



        if num_ctas != 1:

            raise NotImplementedError(

                "Static cuda launcher only supports num_ctas == 1"

            )



    def reload_cubin_from_raw(self, filepath: str) -> str:

        

        if self.cubin_path is None:

            assert self.cubin_raw is not None

            os.makedirs(os.path.dirname(filepath), exist_ok=True)

            with open(filepath, "wb") as f:

                f.write(self.cubin_raw)

                self.cubin_path = filepath

        return self.cubin_path



    def load_kernel(self, device: int) -> None:

        from torch._C import _StaticCudaLauncher



        if self.function is not None:

            return



        assert hasattr(self, "cubin_path")

        assert self.cubin_path is not None

        (self.function, self.n_regs, self.n_spills) = _StaticCudaLauncher._load_kernel(

            self.cubin_path, self.name, self.shared, device

        )

                                                                 

        self.cubin_path = None

        self.cubin_raw = None



    @staticmethod

    @functools.lru_cache

    def type_mappings() -> dict[str, str]:

        return {

            "i1": "i",

            "i8": "b",

            "i16": "h",

            "i32": "i",

            "i64": "l",

            "u1": "I",

            "u8": "B",

            "u16": "H",

            "u32": "I",

            "u64": "K",

            "fp16": "f",

            "bf16": "f",

            "fp32": "f",

            "f32": "f",

            "fp64": "d",

                                               

        }



    def extract_type(self, ty: str) -> str:

        

        if ty[0] == "*":

            return "O"

        elif ty == "nvTmaDesc":

            raise NotImplementedError("nvTmaDesc kernels are not yet supported")

        return StaticallyLaunchedCudaKernel.type_mappings()[ty]



    def arg_ty_from_signature(self, src: ASTSource) -> str:

        def index_key(i: Any) -> int:

            if isinstance(i, str):

                return src.fn.arg_names.index(i)

            elif isinstance(i, tuple):

                                                                     

                return i[0]

            else:

                return i



        signature = {index_key(key): value for key, value in src.signature.items()}

                                                                                         

        constants = [index_key(key) for key in getattr(src, "constants", dict())]

                                                                                           

                                                                                      

                                                                                       

                      

        self.full_constexprs = constants

                                                                          

                                                                                

                                        

        params = []



        for i in sorted(signature.keys()):

            ty = signature[i]

                                                                                                  

                                                                                                                     

                                   

            if ty == "constexpr" or i in constants:

                pass

            else:

                params.append(self.extract_type(ty))

        return "".join(params)



    def __getstate__(self) -> dict[str, Any]:

                                                              

        state = self.__dict__.copy()

        state["function"] = None

                                                                     

                          

        state["cubin_path"] = None

        return state



    def run(

        self,

        grid_x: int,

        grid_y: int,

        grid_z: int,

        stream: int,

        *args: Unpack[tuple[object, ...]],

    ) -> None:

        

        from torch._C import _StaticCudaLauncher



                                                             

        assert self.function is not None



                                                                       

                                                                          

                                        

                                                               



                                                                        

        arg_tys = self.arg_tys

        for has_scratch in [self.has_global_scratch, self.has_profile_scratch]:

            if has_scratch:

                arg_tys = arg_tys + "O"

                args = (*args, None)

        assert len(args) == len(arg_tys)



                                                            

                                                    

        _StaticCudaLauncher._launch_kernel(

            self.function,

            grid_x,

            grid_y,

            grid_z,

            self.num_warps,

            self.shared,

            arg_tys,

            args,

            stream,

        )

