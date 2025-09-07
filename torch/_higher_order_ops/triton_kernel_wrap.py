import collections

import copy

import dataclasses

import functools

import inspect

import itertools

import logging

import operator

import threading

from collections import defaultdict

from collections.abc import Sequence

from typing import Any, Callable, Optional, TYPE_CHECKING, Union

from typing_extensions import Never



import sympy



import torch.fx as fx

import torch.utils._pytree as pytree

from torch import SymInt, Tensor

from torch._C import DispatchKey

from torch._higher_order_ops.utils import redirect_to_mode

from torch._ops import HigherOrderOperator

from torch._prims_common import clone_preserve_strides

from torch._subclasses.fake_tensor import FakeTensorMode

from torch.fx.experimental.proxy_tensor import (

    disable_proxy_modes_tracing,

    ProxyTorchDispatchMode,

    track_tensor_tree,

)

from torch.fx.experimental.symbolic_shapes import guard_scalar

from torch.types import IntLikeType

from torch.utils.checkpoint import _CachedTorchDispatchMode, _CachingTorchDispatchMode





if TYPE_CHECKING:

    from triton._C.libtriton.ir import (

        module as TritonIRModule,

        operation as TritonIROperation,

    )



    from torch._dynamo.symbolic_convert import InstructionTranslator

    from torch._dynamo.variables.constant import ConstantVariable

    from torch._dynamo.variables.functions import TritonKernelVariable

    from torch._subclasses.functional_tensor import BaseFunctionalizeAPI

    from torch.fx.proxy import Proxy

    from torch.utils._triton import has_triton



    TritonMetaParamsType = dict[str, int]

    TritonGridTupleType = tuple[Union[int, sympy.Expr, SymInt], ...]

    TritonGridCallableType = Callable[[TritonMetaParamsType], tuple[int, ...]]

    TritonGridType = Union[TritonGridTupleType, TritonGridCallableType]



    if has_triton():

        from triton.runtime.autotuner import Autotuner, Config as TritonConfig

        from triton.runtime.jit import JITFunction

    else:



        class Autotuner:                          

            pass



        class JITFunction:                          

            pass



    TritonKernelType = Union[Autotuner, JITFunction]

                                                                                                                     

    TritonAutotunerType = Union[Autotuner]



log = logging.getLogger("torch._dynamo")



                                                                                                

                                                                           

TMAExperimentalMetadata = tuple[

    str,                                          

    tuple[

        list[IntLikeType],        

        list[IntLikeType],              

        IntLikeType,                

    ],

]



                                                                                        

                                                         

TMAStableMetadata = tuple[

    str,                                            

    tuple[list[IntLikeType],],               

]





def create_tma_experimental_metadata(

    dims: list[IntLikeType],

    block_dims: list[IntLikeType],

    element_size: IntLikeType,

) -> TMAExperimentalMetadata:

    return ("experimental", (dims, block_dims, element_size))





def maybe_unpack_tma_experimental_metadata(

    tma_meta: Union[TMAExperimentalMetadata, TMAStableMetadata],

) -> Optional[tuple[list[IntLikeType], list[IntLikeType], IntLikeType]]:

    if not tma_meta or len(tma_meta) != 2:

        return None

    if tma_meta[0] == "experimental":

        return tma_meta[1]                              

    return None





def create_tma_stable_metadata(

    block_shape: list[IntLikeType],

) -> TMAStableMetadata:

    return ("stable", (block_shape,))





def maybe_unpack_tma_stable_metadata(

    tma_meta: Union[TMAExperimentalMetadata, TMAStableMetadata],

) -> Optional[tuple[list[IntLikeType]]]:

    if not tma_meta or len(tma_meta) != 2:

        return None

    if tma_meta[0] == "stable":

        return tma_meta[1]                              

    return None





                                                                               

                                                                              

                                                             

 

                                                                                     

                                                                                    

                                                                                     

                                                                            

 

                                                                                

TMADescriptorMetadata = dict[

    str,                         

    Union[TMAExperimentalMetadata, TMAStableMetadata],

]





                                                                               

                   





                                                                   

                                     

                   

                                                                   

class KernelSideTable:

    id_to_kernel: dict[int, "TritonKernelType"] = {}

    kernel_to_id: dict["TritonKernelType", int] = {}

    constant_args: dict[int, dict[str, Any]] = {}

    lock = threading.Lock()



                                

    def add_kernel(self, kernel: "TritonKernelType") -> int:

        with self.lock:

            if kernel in self.kernel_to_id:

                return self.kernel_to_id[kernel]



            idx = len(self.id_to_kernel)

            self.id_to_kernel[idx] = kernel

            self.kernel_to_id[kernel] = idx

            return idx



                                                  

    def get_kernel(self, idx: int) -> "TritonKernelType":

                                                              

        assert idx in self.id_to_kernel

        return self.id_to_kernel[idx]



                                                                           

                        

    def add_constant_args(self, args: dict[str, Any]) -> int:

        with self.lock:

            idx = len(self.constant_args)

            self.constant_args[idx] = args

            return idx



                               

    def get_constant_args(self, idx: int) -> dict[str, Any]:

                                                              

        assert idx in self.constant_args

        return self.constant_args[idx]



                                                            

                                                          

    def reset_table(self) -> None:

        self.id_to_kernel = {}

        self.kernel_to_id = {}

        self.constant_args = {}





kernel_side_table = KernelSideTable()





                                                                               

                  





@dataclasses.dataclass(frozen=True)

class Param:

    idx: int





@dataclasses.dataclass(frozen=True)

class Intermediate:

    idx: int



    def fake(self) -> bool:

        return self.idx < 0





@dataclasses.dataclass(frozen=True)

class Op:

    name: str

    fn_call_name: Optional[str]

    args: list[Union[Param, Intermediate]]

    ret: Intermediate = dataclasses.field(repr=False)

                                                      

    sub_idx: Optional[int] = None

                                        

                                                                

    is_pure: bool = False



    def __post_init__(self) -> None:

        if self.name == "tt.call":

            assert self.fn_call_name is not None

        else:

            assert self.fn_call_name is None





def generate_ttir(

    kernel: "TritonKernelType",

    kwargs: dict[str, Any],

    tma_descriptor_metadata: TMADescriptorMetadata,

) -> tuple["TritonIRModule", list[str]]:

    

    import sympy

    import triton

    import triton.runtime.jit

    from triton.compiler.compiler import ASTSource

    from triton.runtime.autotuner import Autotuner

    from triton.runtime.jit import JITFunction



    from torch._inductor.utils import (

        get_triton_attrs_descriptor_version,

        triton_version_uses_attrs_dict,

        TritonAttrsDescriptorVersion,

    )

    from torch.utils._triton import has_triton_tensor_descriptor_host_tma



    triton_version = get_triton_attrs_descriptor_version()



    import torch._inductor.ir

    from torch._subclasses.fake_tensor import FakeTensor



    if isinstance(kernel, Autotuner):

        if len(kernel.configs) > 0:

                                                                             

                                                                     

            kwargs = {**kwargs, **kernel.configs[0].kwargs}

        kernel = kernel.fn



    assert isinstance(kernel, JITFunction)



    context = triton._C.libtriton.ir.context()

    target = triton.runtime.driver.active.get_current_target()

    backend = triton.compiler.compiler.make_backend(target)

    options = backend.parse_options({})



                                                                          

                                                                                                                                

                                                                                                                    

    for name in list(kwargs):

        if name not in kernel.arg_names and name in options.__dict__:

            kwargs.pop(name)



    if len(kwargs) != len(kernel.arg_names):

        raise ValueError(

            "Incorrect number of arguments passed to kernel: "

            f"passed {list(kwargs.keys())}, expected {kernel.arg_names}."

        )



                                                                   

                                                        

                                                                               

    ordered_args: dict[str, Any] = {}

    for name in kernel.arg_names:

        a = kwargs[name]

        if isinstance(a, (torch.SymInt, torch.SymFloat, torch.SymBool, sympy.Expr)):

            ordered_args[name] = 2

        elif (

            stable_meta := maybe_unpack_tma_stable_metadata(

                tma_descriptor_metadata.get(name, None)

            )

        ) is not None:

            from triton.tools.tensor_descriptor import TensorDescriptor



            block_shape = stable_meta[0]

            with torch._C._DisableTorchDispatch():

                                              

                elements_per_dim = max(1, 16 // a.dtype.itemsize)

                base_tensor = torch.empty(

                    [elements_per_dim] * len(block_shape), dtype=a.dtype

                )

            ordered_args[name] = TensorDescriptor.from_tensor(base_tensor, block_shape)

        elif isinstance(a, (FakeTensor, torch._inductor.ir.TensorBox)):

            with torch._C._DisableTorchDispatch():

                ordered_args[name] = torch.empty(2, dtype=a.dtype)

        else:

            ordered_args[name] = a



    def is_stable_tensor_descriptor_arg(arg: Any) -> bool:

        if has_triton_tensor_descriptor_host_tma():

            from triton.tools.tensor_descriptor import TensorDescriptor



            if isinstance(arg, TensorDescriptor):

                return True

        return False



    def is_tensor_like_arg(arg: Any) -> bool:

        if isinstance(arg, Tensor) or is_stable_tensor_descriptor_arg(arg):

            return True

        return False



                                                                         

                                                                              

                                             

                                  

                                        

                                      

                                                                            

                                     

    def get_tensor_names(name: str, arg: Any) -> list[str]:

        if isinstance(arg, Tensor):

            return [name]

        if is_stable_tensor_descriptor_arg(arg):

            stable_meta = maybe_unpack_tma_stable_metadata(

                tma_descriptor_metadata[name]

            )

            assert stable_meta is not None

            block_shape = stable_meta[0]

            tensor_rank = len(block_shape)

            names = [name]

            names.extend(name + f" STRIDE PLACEHOLDER {i}" for i in range(tensor_rank))

            names.extend(name + f" SIZE PLACEHOLDER {i}" for i in range(tensor_rank))

            return names

        return []



    ordered_tensor_names = list(

        itertools.chain.from_iterable(

            get_tensor_names(name, arg) for name, arg in ordered_args.items()

        )

    )



    def _get_specialization(args):                                

                                           

                                                                                                        

        if triton_version == TritonAttrsDescriptorVersion.V1_COMPILER:

            return kernel._get_config(*args)

        elif triton_version in {

            TritonAttrsDescriptorVersion.V2_BACKENDS,

            TritonAttrsDescriptorVersion.V3_BACKENDS_TUPLE,

        }:

            from triton.backends.compiler import AttrsDescriptor              



            target = triton.runtime.driver.active.get_current_target()

            backend_ = triton.compiler.compiler.make_backend(target)

            return backend_.get_attrs_descriptor(args, kernel.params)

        else:

            assert (

                get_triton_attrs_descriptor_version()

                == TritonAttrsDescriptorVersion.V4_DICT

            )

                                                                                                                   

            if hasattr(triton.runtime.jit, "create_specialize_impl"):

                try:

                                                                                                         

                    specialize_impl = triton.runtime.jit.create_specialize_impl(

                        specialize_extra=backend.get_arg_specialization

                    )

                except TypeError:                                  

                                                                                                 

                    specialize_impl = functools.partial(

                        triton.runtime.jit.create_specialize_impl(),

                        specialize_extra=backend.get_arg_specialization,

                    )

            else:

                from triton.runtime.jit import specialize_impl as specialize_impl_orig



                specialize_impl = functools.partial(

                    specialize_impl_orig,

                    specialize_extra=backend.get_arg_specialization,

                )



            from triton._utils import find_paths_if, get_iterable_path



                                                                                                                 

            attrvals = []

            for arg, kp in zip(args, kernel.params):

                if kp.is_constexpr:

                    attrvals.append(arg)

                else:

                    spec = specialize_impl(

                        arg,

                        is_const=kp.is_const,

                        specialize_value=not kp.do_not_specialize,

                        align=not kp.do_not_specialize_on_alignment,

                    )

                    attrvals.append(spec[1])



            attrs = find_paths_if(attrvals, lambda _, x: isinstance(x, str))

            attrs = {

                k: backend.parse_attr(get_iterable_path(attrvals, k)) for k in attrs

            }

            return attrs



    specialization = _get_specialization(ordered_args.values())

    constants = {

        name: arg for name, arg in ordered_args.items() if not is_tensor_like_arg(arg)

    }



    if (mangle_type := getattr(triton.runtime.jit, "mangle_type", None)) is not None:



        def get_signature_value(idx: int, arg: Any) -> str:

            if kernel.params[idx].is_constexpr:

                return "constexpr"

            return mangle_type(arg)



    else:



        def get_signature_value(idx: int, arg: Any) -> str:

            return kernel._type_of(kernel.key_of(arg))



    if triton_version_uses_attrs_dict():

                                                                            

        signature = {

            name: get_signature_value(i, arg)

            for i, (name, arg) in enumerate(ordered_args.items())

        }

    else:

                                                                                    

        signature = {

            name: get_signature_value(i, arg)

            for i, (name, arg) in enumerate(ordered_args.items())

            if i not in kernel.constexprs

        }



    triton._C.libtriton.ir.load_dialects(context)

    backend.load_dialects(context)



    src = ASTSource(kernel, signature, constants, specialization)



                                                                    

                                  

    make_ir_sig_params = len(inspect.signature(src.make_ir).parameters)

    get_codegen_implementation_sig_params = len(

        inspect.signature(backend.get_codegen_implementation).parameters

    )

    if make_ir_sig_params == 2:

        ttir_module = src.make_ir(options, context)

    elif make_ir_sig_params == 3:

        codegen_fns = backend.get_codegen_implementation()

        ttir_module = src.make_ir(options, codegen_fns, context)

    elif make_ir_sig_params == 4:

        codegen_args = [options] if get_codegen_implementation_sig_params == 1 else []

        codegen_fns = backend.get_codegen_implementation(*codegen_args)

        module_map = backend.get_module_map()

        ttir_module = src.make_ir(options, codegen_fns, module_map, context)

    else:

        codegen_args = [options] if get_codegen_implementation_sig_params == 1 else []

        codegen_fns = backend.get_codegen_implementation(*codegen_args)

        module_map = backend.get_module_map()

        ttir_module = src.make_ir(target, options, codegen_fns, module_map, context)

    if not ttir_module.verify():

        raise RuntimeError("Verification for TTIR module has failed")



    return ttir_module, ordered_tensor_names





def ttir_to_functions(

    ttir_module: "TritonIRModule",

) -> dict[str, dict[Intermediate, list[Op]]]:

    

    functions: dict[str, dict[Intermediate, list[Op]]] = {}



                                                               

    op_stack: dict[int, dict[Intermediate, list[Op]]] = defaultdict(

        lambda: defaultdict(list)

    )

    region_id_to_block_ids: dict[int, list[int]] = defaultdict(list)

    block_id_to_block_arg_ids: dict[int, list[int]] = {}

    replacements: dict[int, Union[Intermediate, Param]] = {}

    reindex_map: dict[int, int] = {}

    next_fake_intermediate = 0



    def reindex(idx: int) -> int:

        if idx not in reindex_map:

            reindex_map[idx] = len(reindex_map)

        return reindex_map[idx]



    def mlir_to_functions(op: "TritonIROperation") -> None:

        name: str = op.get_name()

        if name == "builtin.module":

                                        

            return



        operand_ids: list[int] = [

            reindex(op.get_operand(i).id()) for i in range(op.get_num_operands())

        ]

        result_ids: list[int] = [

            reindex(op.get_result(i).id()) for i in range(op.get_num_results())

        ]



        child_block_ids: list[int] = []

        for i in [op.get_region(i).id() for i in range(op.get_num_regions())]:

                                                                     

                                                                       

            child_block_ids.extend(region_id_to_block_ids[i])



        parent_block_id = -1

        parent_block = op.get_block()

        if parent_block is not None:

            parent_block_id = parent_block.id()

            if parent_block_id not in block_id_to_block_arg_ids:

                block_id_to_block_arg_ids[parent_block_id] = []

                for i in range(parent_block.get_num_arguments()):

                    block_id_to_block_arg_ids[parent_block_id].append(

                        reindex(parent_block.get_argument(i).id()),

                    )

                                                                           

                                                                        

                parent_region = parent_block.get_parent()

                if parent_region is not None:

                    region_id_to_block_ids[parent_region.id()].append(parent_block_id)



        nonlocal next_fake_intermediate



        if name == "tt.func":

                                                 

                                           

            fn_ops = defaultdict(list)

            for child_block_id in child_block_ids:

                for result, block_fn_ops in op_stack.pop(child_block_id).items():

                    for block_fn_op in block_fn_ops:

                        fn_ops[result].append(block_fn_op)



                                                            

                                                           

            for i, idx in enumerate(block_id_to_block_arg_ids[child_block_ids[0]]):

                replacements[idx] = Param(i)



            for fn_op_list in fn_ops.values():

                for fn_op in fn_op_list:

                    for i in range(len(fn_op.args)):

                        arg = fn_op.args[i]

                        seen = set()                   

                                                                          

                                                                         

                        while (

                            isinstance(arg, Intermediate)

                            and arg.idx in replacements

                            and arg.idx not in seen

                        ):

                            seen.add(arg.idx)

                            arg = fn_op.args[i] = replacements[arg.idx]



                                          

                                     

            replacements.clear()



            fn_name = op.get_str_attr("sym_name")

            functions[fn_name] = fn_ops

        elif child_block_ids:

            if name in {"scf.if", "scf.for", "scf.while", "tt.reduce", "tt.scan"}:

                                                               

                                                               

                                                        

                return_ops = []

                for block_id in child_block_ids:

                    if name == "scf.for":

                                  

                                                                                                            

                                                   

                                                                 

                                                      

                        for i, idx in enumerate(block_id_to_block_arg_ids[block_id]):

                            if i == 0:

                                next_fake_intermediate -= 1

                                replacements[idx] = Intermediate(next_fake_intermediate)

                            else:

                                replacements[idx] = Intermediate(operand_ids[i + 2])

                    elif name == "scf.while":

                                  

                                                                                          

                                                             

                                                            

                                                                                     

                        for i, idx in enumerate(block_id_to_block_arg_ids[block_id]):

                            replacements[idx] = Intermediate(operand_ids[i])

                    elif name == "scf.if":

                                                                                  

                                                                             

                                                                                  

                                                                                    

                                                                                  

                                                    

                        for idx in block_id_to_block_arg_ids[block_id]:

                            next_fake_intermediate -= 1

                            replacements[idx] = Intermediate(next_fake_intermediate)

                    else:

                        assert name in ("tt.reduce", "tt.scan")

                                                                      

                        num_operands = len(operand_ids)

                        block_arg_ids = block_id_to_block_arg_ids[block_id]

                        assert len(block_arg_ids) == 2 * num_operands, (

                            f"{name} is expected to have twice as "

                            "many block arguments as op arguments: "

                            f"{operand_ids=}, {block_arg_ids=}."

                        )

                        for i, idx in enumerate(block_arg_ids):

                                                                                    

                                                                             

                                                                             

                            replacements[idx] = Intermediate(

                                operand_ids[i % num_operands]

                            )



                    if block_id in op_stack:

                        block_ops = op_stack.pop(block_id)

                        if not block_ops:

                            continue

                        last_ret, last_ops = block_ops.popitem()

                        if all(

                            op.name

                            in ("scf.yield", "tt.reduce.return", "tt.scan.return")

                            for op in last_ops

                        ):

                                                                                   

                            return_ops.extend(last_ops)

                        else:

                                                                     

                            block_ops[last_ret] = last_ops

                        for op_result, child_ops in block_ops.items():

                            op_stack[parent_block_id][op_result].extend(child_ops)



                scf_results = [Intermediate(idx) for idx in result_ids]



                if return_ops and all(

                    (op.name == "scf.yield" and len(result_ids) == len(op.args))

                    for op in return_ops

                ):

                                              

                     

                                                                                                                   

                           

                     

                                       

                                                                                                            

                                                                                                                  

                                                                                                                   

                                                          

                     

                                                                                                           

                                   

                     

                                                                           

                           

                                        

                              

                                        

                       

                     

                                                                                                                 

                                                                                                                 

                                                                                                                

                                                                    

                     

                                        

                                                                                                  

                                                                                                                   

                             



                    for return_op in return_ops:

                        for i, (scf_result, yield_arg) in enumerate(

                            zip(scf_results, return_op.args)

                        ):

                            sub_yield_op = Op(

                                return_op.name,

                                return_op.fn_call_name,

                                [yield_arg],

                                return_op.ret,

                                sub_idx=i,

                            )

                            op_stack[parent_block_id][scf_result].append(sub_yield_op)



                else:

                    for scf_result in scf_results:

                        for return_op in return_ops:

                            op_stack[parent_block_id][scf_result].append(return_op)

            else:

                raise RuntimeError(

                    f"Unknown blocked function: {name}. Can't capture the TTIR."

                )

        else:

            callee = None

            if name == "tt.call":

                callee = op.get_flat_symbol_ref_attr("callee")

            args: list[Union[Param, Intermediate]] = [

                Intermediate(operand) for operand in operand_ids

            ]

            block_ops = op_stack[parent_block_id]



            is_pure = False

                                                                                                  

            if name == "tt.elementwise_inline_asm":

                is_pure = op.get_bool_attr("pure")



            if result_ids:

                for result_id in result_ids:

                    res = Intermediate(result_id)

                    block_ops[res].append(Op(name, callee, args, res, is_pure=is_pure))

            else:

                next_fake_intermediate -= 1

                fake_res = Intermediate(next_fake_intermediate)

                block_ops[fake_res].append(

                    Op(name, callee, args, fake_res, is_pure=is_pure)

                )



    ttir_module.walk(mlir_to_functions)



    return functions





class MemoizeWithCycleCheck:

    fn: Callable[..., Any]

    cache: dict[tuple[Any], Any]



    def __init__(self, fn: Callable[..., Any]) -> None:

        self.fn = fn

        self.reset()



    def __call__(

        self,

        functions: dict[str, dict[Intermediate, list[Op]]],

        fn_name: str,

        *args: Any,

    ) -> list[bool]:

        key: tuple[Any, ...] = (fn_name, *args)

        if key not in self.cache:

            self.cache[key] = None

            self.cache[key] = self.fn(functions, fn_name, *args)

        if self.cache[key] is None:

            raise RuntimeError("Recursion is not supported")

        return self.cache[key]



    def reset(self) -> None:

        self.cache = {}





@MemoizeWithCycleCheck

def get_tma_stores(

    functions: dict[str, dict[Intermediate, list[Op]]], fn_name: str

) -> set[Union[Intermediate, Param]]:

    



    result: set[Union[Intermediate, Param]] = set()



    ops = functions[fn_name]

    for op_list in ops.values():

        for op in op_list:

            if op.name == "tt.call":

                assert op.fn_call_name in functions

                tma_stores = get_tma_stores(functions, op.fn_call_name)

                for i, inp in enumerate(op.args):

                    if Param(idx=i) in tma_stores:

                        result.add(inp)

            elif op.name == "tt.experimental_descriptor_store":

                assert len(op.args) >= 1

                result.add(op.args[0])

            elif op.name == "tt.descriptor_store":

                assert len(op.args) >= 1

                result.add(op.args[0])



    for val in list(result):

        if val in ops:

            if not isinstance(val, Intermediate):

                continue

            for op in ops[val]:

                if op.name == "tt.reinterpret_tensor_descriptor":

                    assert len(op.args) >= 1

                    result.add(op.args[0])



    return result





@MemoizeWithCycleCheck

def analyze_kernel_mutations(

    functions: dict[str, dict[Intermediate, list[Op]]], fn_name: str, num_args: int

) -> list[bool]:

    

                                                      

                                                                           

                                           

                                  

    MUTATION_OPS = {

        "tt.store": [0],

        "tt.atomic_cas": [0],

        "tt.atomic_rmw": [0],

        "tt.experimental_descriptor_store": [0],

        "tt.experimental_tensormap_create": [0],

        "tt.descriptor_store": [0],

    }

                                     

    UNKNOWN_OPS = {"tt.elementwise_inline_asm"}



    stack: list[Union[Param, Intermediate]] = []

    visited = set()

    ops = functions[fn_name]

    tma_stores = get_tma_stores(functions, fn_name)



    for op_list in ops.values():

        for op in op_list:

                                                                                        

                                                                                                    

            if op.name in UNKNOWN_OPS:

                if op.name == "tt.elementwise_inline_asm" and op.is_pure:

                    continue

                raise RuntimeError(

                    f"ttir analysis hit an op we do not know how to analyze: {op.name}"

                )



            if op.name == "tt.experimental_tensormap_create":

                                                                                                 

                                    

                                                                                            

                                                   

                                                                                                 

                                                                                                

                                                                                                 

                                                                                                 

                assert len(op.args) >= 2

                if op.args[0] in tma_stores:

                    stack.append(op.args[1])



            if op.name == "tt.call":

                assert op.fn_call_name in functions

                mutations = analyze_kernel_mutations(

                    functions, op.fn_call_name, len(op.args)

                )

                stack.extend(arg for arg, mutated in zip(op.args, mutations) if mutated)

            else:

                stack.extend(op.args[idx] for idx in MUTATION_OPS.get(op.name, []))



                                                 

    mutated = [False] * num_args

    while stack:

        arg = stack.pop()

        if arg in visited:

            continue



        visited.add(arg)



        if isinstance(arg, Param):

            if arg.idx >= num_args:

                                                                          

                continue

            mutated[arg.idx] = True

        elif isinstance(arg, Intermediate) and not arg.fake():

            for op in ops[arg]:

                                        

                if op.name != "tt.load":

                    stack.extend(op.args)

    return mutated





def identify_mutated_tensors(

    kernel: "TritonKernelType",

    kwargs: dict[str, Any],

    tma_descriptor_metadata: TMADescriptorMetadata,

) -> list[str]:

    



    ttir_module = None

    functions = None

    try:

        ttir_module, ordered_tensor_names = generate_ttir(

            kernel, kwargs, tma_descriptor_metadata

        )



                                                                                

        functions = ttir_to_functions(ttir_module)



        assert functions is not None

        kernel_name = next(iter(functions.keys()))

                                          

        assert kernel.fn.__name__ in kernel_name

                                                       

                                                                         

                                                                     

        analyze_kernel_mutations.reset()

        get_tma_stores.reset()

        mutations = analyze_kernel_mutations(

            functions, kernel_name, len(ordered_tensor_names)

        )



        return [

            ordered_tensor_names[i] for i, mutated in enumerate(mutations) if mutated

        ]

    except Exception:

        log.warning(

            "Encountered an exception in identify_mutated_tensors, assuming every input is mutated",

            exc_info=True,

        )

        if ttir_module is not None:

            log.debug("TTIR:\n%s", str(ttir_module))

        if functions is not None:

            log.debug("functions:")

            for name, fn in functions.items():

                log.debug("===\t%s\t===", name)

                for ret, ops in fn.items():

                    log.debug("%s\t=>\t%s", ret, ops)

        return [key for key, value in kwargs.items() if isinstance(value, Tensor)]





                                                                               

                        





                                   

class TritonKernelWrapperMutation(HigherOrderOperator):

    def __init__(self) -> None:

        super().__init__("triton_kernel_wrapper_mutation", cacheable=True)



    def __call__(

        self,

        kernel_idx: int,

        constant_args_idx: int,

        grid: list["TritonGridType"],

        tma_descriptor_metadata: TMADescriptorMetadata,

        kwargs: dict[str, Any],

    ) -> Any:

        return super().__call__(

            kernel_idx=kernel_idx,

            constant_args_idx=constant_args_idx,

            grid=grid,

            tma_descriptor_metadata=tma_descriptor_metadata,

            kwargs=kwargs,

        )





triton_kernel_wrapper_mutation = TritonKernelWrapperMutation()





                                                          

class TritonKernelWrapperFunctional(HigherOrderOperator):

    def __init__(self) -> None:

        super().__init__("triton_kernel_wrapper_functional", cacheable=True)



    def __call__(

        self,

        kernel_idx: int,

        constant_args_idx: int,

        grid: list["TritonGridType"],

        tma_descriptor_metadata: TMADescriptorMetadata,

        kwargs: dict[str, Any],

        tensors_to_clone: list[str],

    ) -> dict[str, Any]:

        return super().__call__(

            kernel_idx=kernel_idx,

            constant_args_idx=constant_args_idx,

            grid=grid,

            tma_descriptor_metadata=tma_descriptor_metadata,

            kwargs=kwargs,

            tensors_to_clone=tensors_to_clone,

        )





triton_kernel_wrapper_functional = TritonKernelWrapperFunctional()





@triton_kernel_wrapper_mutation.py_impl(DispatchKey.CompositeExplicitAutograd)

def triton_kernel_wrapper_mutation_dense(

    *,

    kernel_idx: int,

    constant_args_idx: int,

    grid: list["TritonGridType"],

    tma_descriptor_metadata: TMADescriptorMetadata,

    kwargs: dict[str, Any],

) -> None:

    from torch._inductor.codegen.wrapper import user_defined_kernel_grid_fn_code



    kernel = kernel_side_table.get_kernel(kernel_idx)

    constant_args = kernel_side_table.get_constant_args(constant_args_idx)



    if len(grid) == 1:

        grid_fn = grid[0]

    else:

        fn_name, code = user_defined_kernel_grid_fn_code(

            kernel.fn.__name__, kernel.configs, grid

        )

        namespace: dict[str, Any] = {}

        exec(code, namespace)

        grid_fn = namespace[fn_name]



    if tma_descriptor_metadata:

                                                               

                                                             

                                                               

                                                        

        kwargs = kwargs.copy()

        for k, v in tma_descriptor_metadata.items():

            tensor = kwargs[k]

            if (exp_meta := maybe_unpack_tma_experimental_metadata(v)) is not None:

                from triton.tools.experimental_descriptor import (              

                    create_1d_tma_descriptor,

                    create_2d_tma_descriptor,

                )



                dims, block_dims, element_size = exp_meta

                create_tma_descriptor = (

                    create_1d_tma_descriptor

                    if len(dims) == 1

                    else create_2d_tma_descriptor

                )

                kwargs[k] = create_tma_descriptor(

                    tensor.data_ptr(),

                    *dims,

                    *block_dims,

                    element_size,

                )

            else:

                stable_meta = maybe_unpack_tma_stable_metadata(v)

                assert stable_meta is not None

                from triton.tools.tensor_descriptor import TensorDescriptor



                block_shape = stable_meta[0]

                kwargs[k] = TensorDescriptor.from_tensor(tensor, block_shape)



                                                                

                                                                   

                                                       

                                                            

    args = []

                                           

                                        

    kwargs = kwargs.copy()

    constant_args = constant_args.copy()

    for name in kernel.arg_names:

        if name in kwargs:

            args.append(kwargs.pop(name))

        elif name in constant_args:

            args.append(constant_args.pop(name))

        else:

            break



    kernel[grid_fn](*args, **kwargs, **constant_args)





@triton_kernel_wrapper_mutation.py_impl(FakeTensorMode)

def triton_kernel_wrapper_mutation_fake_tensor_mode(

    mode: FakeTensorMode,

    *,

    kernel_idx: int,

    constant_args_idx: int,

    grid: list["TritonGridType"],

    tma_descriptor_metadata: TMADescriptorMetadata,

    kwargs: dict[str, Any],

) -> None:

    with mode:

        return None





@triton_kernel_wrapper_mutation.py_impl(DispatchKey.Meta)

def _(

    *,

    kernel_idx: int,

    constant_args_idx: int,

    grid: list["TritonGridType"],

    tma_descriptor_metadata: TMADescriptorMetadata,

    kwargs: dict[str, Any],

) -> None:

    return None





def trace_triton_kernel_wrapper(

    proxy_mode: ProxyTorchDispatchMode,

    func_overload: Callable[..., Any],

    node_args: dict[str, Any],

) -> Optional[dict[str, Any]]:

    with disable_proxy_modes_tracing():

        out = func_overload(**node_args)



    proxy_args = pytree.tree_map(

        proxy_mode.tracer.unwrap_proxy,                            

        node_args,

    )

    out_proxy = proxy_mode.tracer.create_proxy(

        "call_function",

        func_overload,

        (),

        proxy_args,

        name=func_overload.__name__ + "_proxy",

    )



    ret = track_tensor_tree(out, out_proxy, constant=None, tracer=proxy_mode.tracer)

    return ret





@triton_kernel_wrapper_mutation.py_impl(ProxyTorchDispatchMode)

def triton_kernel_wrapper_mutation_proxy_torch_dispatch_mode(

    mode: ProxyTorchDispatchMode,

    *,

    kernel_idx: int,

    constant_args_idx: int,

    grid: list["TritonGridType"],

    tma_descriptor_metadata: TMADescriptorMetadata,

    kwargs: dict[str, Any],

) -> None:

    trace_triton_kernel_wrapper(

        mode,

        triton_kernel_wrapper_mutation,

        {

            "kernel_idx": kernel_idx,

            "constant_args_idx": constant_args_idx,

            "grid": grid,

            "tma_descriptor_metadata": tma_descriptor_metadata,

            "kwargs": kwargs,

        },

    )



    return None





def get_mutated_tensors(

    kernel_idx: int,

    constant_args_idx: int,

    kwargs: dict[str, Any],

    tma_descriptor_metadata: TMADescriptorMetadata,

) -> list[str]:

    kernel = kernel_side_table.get_kernel(kernel_idx)

    constant_args = kernel_side_table.get_constant_args(constant_args_idx)

    return identify_mutated_tensors(

        kernel, {**kwargs, **constant_args}, tma_descriptor_metadata

    )





@triton_kernel_wrapper_mutation.py_functionalize_impl

def triton_kernel_wrapper_mutation_functionalize(

    ctx: "BaseFunctionalizeAPI",

    kernel_idx: int,

    constant_args_idx: int,

    grid: list["TritonGridType"],

    tma_descriptor_metadata: TMADescriptorMetadata,

    kwargs: dict[str, Any],

) -> None:

    unwrapped_kwargs = ctx.unwrap_tensors(kwargs)                          

                                                                           

                                                                            

                                                                            

                        

    tensors_to_clone = get_mutated_tensors(

        kernel_idx, constant_args_idx, unwrapped_kwargs, tma_descriptor_metadata

    )

    with ctx.redispatch_to_next():

        unwrapped_outputs = triton_kernel_wrapper_functional(

            kernel_idx=kernel_idx,

            constant_args_idx=constant_args_idx,

            grid=grid,

            tma_descriptor_metadata=tma_descriptor_metadata,

            kwargs=unwrapped_kwargs,

            tensors_to_clone=tensors_to_clone,

        )



    assert set(unwrapped_outputs.keys()).issubset(set(kwargs.keys()))

    for key, output_arg in unwrapped_outputs.items():

        if not isinstance(output_arg, Tensor):

            continue

        input_arg = kwargs[key]

        assert isinstance(input_arg, Tensor)



        ctx.replace(input_arg, output_arg)

                                                             

        ctx.mark_mutation_hidden_from_autograd(input_arg)

        ctx.commit_update(input_arg)

        ctx.sync(input_arg)

    return None





@triton_kernel_wrapper_functional.py_impl(DispatchKey.CompositeExplicitAutograd)

def triton_kernel_wrapper_functional_dense(

    *,

    kernel_idx: int,

    constant_args_idx: int,

    grid: list["TritonGridType"],

    tma_descriptor_metadata: TMADescriptorMetadata,

    kwargs: dict[str, Any],

    tensors_to_clone: list[str],

) -> dict[str, Any]:

                                                                         

                                                                  

                                                  

                                                               

    kwargs = {

        key: (clone_preserve_strides(val) if key in tensors_to_clone else val)

        for key, val in kwargs.items()

    }

    triton_kernel_wrapper_mutation(

        kernel_idx=kernel_idx,

        constant_args_idx=constant_args_idx,

        grid=grid,

        tma_descriptor_metadata=tma_descriptor_metadata,

        kwargs=kwargs,

    )

    return {key: val for key, val in kwargs.items() if key in tensors_to_clone}





@triton_kernel_wrapper_functional.py_impl(FakeTensorMode)

def triton_kernel_wrapper_functional_fake_tensor_mode(

    mode: FakeTensorMode,

    *,

    kernel_idx: int,

    constant_args_idx: int,

    grid: list["TritonGridType"],

    tma_descriptor_metadata: TMADescriptorMetadata,

    kwargs: dict[str, Any],

    tensors_to_clone: list[str],

) -> dict[str, Any]:

                                                                         

                                                                  

                                                  

                                                               

    with mode:

        return {

            key: clone_preserve_strides(val)

            for key, val in kwargs.items()

            if key in tensors_to_clone

        }





@triton_kernel_wrapper_functional.py_impl(ProxyTorchDispatchMode)

def triton_kernel_wrapper_functional_proxy_torch_dispatch_mode(

    mode: ProxyTorchDispatchMode,

    *,

    kernel_idx: int,

    constant_args_idx: int,

    grid: list["TritonGridType"],

    tma_descriptor_metadata: TMADescriptorMetadata,

    kwargs: dict[str, Any],

    tensors_to_clone: list[str],

) -> dict[str, Any]:

    ret = trace_triton_kernel_wrapper(

        mode,

        triton_kernel_wrapper_functional,

        {

            "kernel_idx": kernel_idx,

            "constant_args_idx": constant_args_idx,

            "grid": grid,

            "tma_descriptor_metadata": tma_descriptor_metadata,

            "kwargs": kwargs,

            "tensors_to_clone": tensors_to_clone,

        },

    )

    assert ret is not None

    return ret





@triton_kernel_wrapper_functional.py_functionalize_impl

def triton_kernel_wrapper_functional_functionalize(

    ctx: "BaseFunctionalizeAPI",

    kernel_idx: int,

    constant_args_idx: int,

    grid: list["TritonGridType"],

    tma_descriptor_metadata: TMADescriptorMetadata,

    kwargs: dict[str, Any],

    tensors_to_clone: list[str],

) -> dict[str, Any]:

    unwrapped_kwargs = ctx.unwrap_tensors(kwargs)                          

    with ctx.redispatch_to_next():

        outputs = triton_kernel_wrapper_functional(

            kernel_idx=kernel_idx,

            constant_args_idx=constant_args_idx,

            grid=grid,

            tma_descriptor_metadata=tma_descriptor_metadata,

            kwargs=unwrapped_kwargs,

            tensors_to_clone=tensors_to_clone,

        )

        return ctx.wrap_tensors(outputs)                                       





triton_kernel_wrapper_mutation.fallthrough(DispatchKey.PythonDispatcher)                              

triton_kernel_wrapper_mutation.fallthrough(DispatchKey.PythonTLSSnapshot)                              

triton_kernel_wrapper_mutation.fallthrough(DispatchKey.ADInplaceOrView)

triton_kernel_wrapper_mutation.fallthrough(DispatchKey.BackendSelect)

triton_kernel_wrapper_mutation.fallthrough(DispatchKey.AutocastCPU)                              

triton_kernel_wrapper_mutation.fallthrough(DispatchKey.AutocastCUDA)                              

triton_kernel_wrapper_mutation.fallthrough(DispatchKey.AutogradCUDA)

triton_kernel_wrapper_mutation.fallthrough(DispatchKey.AutogradCPU)



triton_kernel_wrapper_functional.fallthrough(DispatchKey.PythonDispatcher)                              

triton_kernel_wrapper_functional.fallthrough(DispatchKey.PythonTLSSnapshot)                              

triton_kernel_wrapper_functional.fallthrough(DispatchKey.ADInplaceOrView)

triton_kernel_wrapper_functional.fallthrough(DispatchKey.BackendSelect)

triton_kernel_wrapper_functional.fallthrough(DispatchKey.AutocastCPU)                              

triton_kernel_wrapper_functional.fallthrough(DispatchKey.AutocastCUDA)                              

triton_kernel_wrapper_functional.fallthrough(DispatchKey.AutogradCUDA)

triton_kernel_wrapper_functional.fallthrough(DispatchKey.AutogradCUDA)

triton_kernel_wrapper_functional.fallthrough(DispatchKey.AutogradCPU)



                                 

redirect_to_mode(triton_kernel_wrapper_mutation, _CachingTorchDispatchMode)

redirect_to_mode(triton_kernel_wrapper_mutation, _CachedTorchDispatchMode)



                                                                               

                                                                              

                                                   





class TritonHOPifier:

    



    def raise_unsupported(self, msg: str) -> Never:

        raise NotImplementedError("abstract method")



    def is_callable(self, maybe_callable: Any) -> bool:

        raise NotImplementedError("abstract method")



    def get_value(self, val: Any) -> Any:

        raise NotImplementedError("abstract method")



    def call_grid(                                

        self,

        grid,

        meta,

        tx,

    ) -> Union[tuple[Union[int, sympy.Expr, SymInt], ...], tuple["Proxy", ...]]:

        raise NotImplementedError("abstract method")



    def wrap_user_defined_obj(

        self,

        user_obj: Any,

        tx: Optional["InstructionTranslator"],

        variable: Optional[

            Union["TritonKernelVariable", "TraceableTritonKernelWrapper"]

        ],

        name: str,

    ) -> Any:

        raise NotImplementedError("abstract method")



    def call_user_defined_fn(

        self,

        user_fn: Callable[..., Any],

        args: list,

        kwargs: dict,

        tx: Optional["InstructionTranslator"],

        variable: Optional[

            Union["TritonKernelVariable", "TraceableTritonKernelWrapper"]

        ],

    ) -> Any:

        raise NotImplementedError("abstract method")



    def maybe_unpack_configs(

        self, configs: list["TritonConfig"], tx: Optional["InstructionTranslator"]

    ) -> list["TritonConfig"]:

        raise NotImplementedError("abstract method")



    def maybe_unpack_heuristic_result(self, result: Any) -> Any:

        raise NotImplementedError("abstract method")



    @staticmethod

    def do_prune_configs(                                

        autotuner: "TritonAutotunerType",

        early_config_prune: Optional[Callable],

        perf_model: Optional[Callable],

        top_k: float,

        configs: list,

        named_args: dict,

        kwargs: dict,

    ) -> list["TritonConfig"]:

                                                       

                                                                                                                                                         

                                                                                                          

                                                                                                                    



        if early_config_prune:

            configs = early_config_prune(configs, named_args, **kwargs)



        if perf_model:

                                                            

            if isinstance(top_k, float) and top_k <= 1.0:

                top_k = int(len(configs) * top_k)

            elif not isinstance(top_k, int):

                """
                Slice index must be an integer, SupportsIndex or None
                """

                raise TypeError(

                    "Error while pruning configs, top_k must be either 1) a float <= 1.0 or 2) an int"

                )

            if len(configs) > top_k:

                est_timing = [

                    (

                        config,

                        float(

                            perf_model(**named_args, **kwargs, **config.all_kwargs())

                        ),

                    )

                    for config in configs

                ]

                configs = [

                    config[0]

                    for config in sorted(est_timing, key=operator.itemgetter(1))[:top_k]

                ]

        return configs



    def call_HOP(                                

        self,

        variable,

        grids,

        combined_args: dict[str, Any],

        tx,

    ) -> Optional["ConstantVariable"]:

        raise NotImplementedError("abstract method")



    def check_grid(                                

        self, grid

    ) -> Union[tuple[Union[int, sympy.Expr, SymInt], ...], tuple["Proxy", ...]]:

        raise NotImplementedError("abstract method")



    def init_variable(

        self,

        variable: Union["TraceableTritonKernelWrapper", "TritonKernelVariable"],

        kernel: "TritonKernelType",

        kernel_idx: Optional[int],

        grid: Optional["TritonGridType"],

    ) -> None:

        from triton.runtime.autotuner import Autotuner



        assert kernel is not None



        variable.kernel = kernel

        variable.kernel_idx = kernel_side_table.add_kernel(kernel)



        assert kernel_idx is None or variable.kernel_idx == kernel_idx



        variable.grid = grid



        if isinstance(kernel, Autotuner):

            import torch

            import torch._dynamo



                                                                        

                                                                          

            defaults = inspect.signature(Autotuner.__init__).parameters

                                                                                                         

                                                                               



            def defaults_ok(

                attr: str, alternates: tuple[str, ...], values: tuple[Any, ...]

            ) -> bool:

                if attr not in defaults:

                    return True

                value = torch._dynamo.utils.get_first_attr(kernel, attr, *alternates)

                if value == defaults[attr].default:

                    return True

                return value in values



            if (

                not torch._inductor.config.unsafe_ignore_unsupported_triton_autotune_args

                and (

                    not defaults_ok("num_warmups", ("warmup",), (25, None))

                    or not defaults_ok("num_reps", ("rep",), (100, None))

                    or not defaults_ok("use_cuda_graph", (), (False,))

                )

            ):

                self.raise_unsupported(

                    "Only configs, keys, restore_value, and reset_to_zero are supported for triton.autotune"

                )

            if (

                not torch._inductor.config.unsafe_ignore_unsupported_triton_autotune_args

                and (

                                                                                                              

                                                                      

                                                                                                          

                                                                                                      

                    (

                        hasattr(kernel, "user_defined_pre_hook")

                        and kernel.user_defined_pre_hook is not False

                    )

                    or (

                        hasattr(kernel, "user_defined_post_hook")

                        and kernel.user_defined_post_hook is not False

                    )

                    or (

                                                                     

                        any(cfg.pre_hook is not None for cfg in kernel.configs)

                    )

                )

            ):

                self.raise_unsupported(

                    "pre_hook and post_hook are not supported in triton.Autotune or triton.Config"

                )



    def call_getitem(

        self,

        variable: Union["TritonKernelVariable", "TraceableTritonKernelWrapper"],

        args: Sequence[Any],

    ) -> Union["TritonKernelVariable", "TraceableTritonKernelWrapper"]:

                                                                           

                                      

        if variable.grid is not None or len(args) != 1:

            self.raise_unsupported(

                "Triton kernels should be called with only a single grid"

            )



        return type(variable)(

            kernel=variable.kernel,

            kernel_idx=variable.kernel_idx,

            grid=args[0],

        )



    def call_run(

        self,

        variable: Union["TritonKernelVariable", "TraceableTritonKernelWrapper"],

        args: Sequence[Any],

        kwargs: dict[str, Any],

        tx: Optional["InstructionTranslator"],

    ) -> Optional["ConstantVariable"]:

        if "grid" not in kwargs:

            self.raise_unsupported("Triton kernel requires to be called with a grid")

        grid = kwargs.pop("grid")

        kwargs.pop("warmup", None)

                                                                     

        return self.call_triton_kernel(

            type(variable)(

                kernel=variable.kernel, kernel_idx=variable.kernel_idx, grid=grid

            ),

            args,

            kwargs,

            tx,

        )



    def call_triton_kernel(

        self,

        variable: Union["TritonKernelVariable", "TraceableTritonKernelWrapper"],

        args: Sequence[Any],

        kwargs: dict[str, Any],

        tx: Optional["InstructionTranslator"],

    ) -> Optional["ConstantVariable"]:

        from triton import JITFunction

        from triton.runtime.autotuner import autotune, Autotuner, Config, Heuristics



                                        

        if "num_ctas" in kwargs:

            self.raise_unsupported(

                "Passing num_ctas directly to the Triton kernel is not supported. "

                "Please use a Config in @triton.autotune instead."

            )



                                         

        if variable.grid is None:

            self.raise_unsupported("Triton kernels should always be called with a grid")



                                                                              

        iter_kernel = variable.kernel

        autotuner_count = 0

        while not isinstance(iter_kernel, JITFunction):

            if isinstance(iter_kernel, Autotuner):

                autotuner_count += 1

            if autotuner_count > 1:

                self.raise_unsupported(

                    "Passing multiple @triton.autotune decorators is not supported. "

                    "Please use a single @triton.autotune decorator instead."

                )

            iter_kernel = iter_kernel.fn



                                                   

                                                            

                                                                                                    

                                                                                            

                                                                                         

        if isinstance(variable.kernel, Autotuner) and isinstance(

            variable.kernel.fn, Heuristics

        ):

                                                                       

                                           

                                               

                 

                                                                     

                 

                                                



                                                                 

            new_configs = copy.deepcopy(variable.kernel.configs)



            named_args = dict(zip(variable.kernel.arg_names, args))



                                                                                                 

            iter_kernel = variable.kernel.fn

            while isinstance(iter_kernel, Heuristics):

                                                            

                for config_idx in range(len(new_configs)):

                    for kwarg_key, heuristic_fn in iter_kernel.values.items():

                                                                         

                        heuristic_result = self.call_user_defined_fn(

                            heuristic_fn,

                            [

                                {

                                    **named_args,

                                    **kwargs,

                                    **new_configs[config_idx].__dict__["kwargs"],

                                },

                            ],

                            {},

                            tx,

                            variable,

                        )



                                                          

                                                                                                       

                        new_configs[config_idx].__dict__["kwargs"][kwarg_key] = (

                            self.maybe_unpack_heuristic_result(heuristic_result)

                        )



                iter_kernel = iter_kernel.fn

            assert isinstance(iter_kernel, JITFunction)

            prune_configs_by = {

                "perf_model": variable.kernel.perf_model,

                "early_config_prune": variable.kernel.early_config_prune,

                "configs_top_k": variable.kernel.configs_top_k,

            }

            new_kernel = autotune(

                configs=new_configs, key=[], prune_configs_by=prune_configs_by

            )(iter_kernel)

                                                                        

                                                                          

            new_var = type(variable)(new_kernel, None, variable.grid)

            return self.call_triton_kernel(new_var, args, kwargs, tx)



        SPECIAL_CONFIG_NAMES = {

            "num_warps",

            "num_stages",

            "num_ctas",

            "num_consumer_groups",

            "num_buffers_warp_spec",

        }



                                                            

        special_kwargs = {}

        for name in SPECIAL_CONFIG_NAMES:

            if name in kwargs:

                                                     

                val = kwargs.pop(name)

                special_kwargs[name] = self.get_value(val)



        if special_kwargs:

            if isinstance(variable.kernel, Autotuner):

                                                    

                                                       

                new_configs = copy.deepcopy(variable.kernel.configs)

                for config in new_configs:

                    config.__dict__.update(special_kwargs)

                prune_configs_by = {

                    "perf_model": variable.kernel.perf_model,

                    "early_config_prune": variable.kernel.early_config_prune,

                    "configs_top_k": variable.kernel.configs_top_k,

                }



                new_kernel = autotune(

                    configs=new_configs, key=[], prune_configs_by=prune_configs_by

                )(variable.kernel.fn)

            else:

                                                                  

                                                                  

                new_config = Config(kwargs={}, **special_kwargs)



                new_kernel = autotune(configs=[new_config], key=[])(variable.kernel)



                                                                        

                                                                          

            new_var = type(variable)(new_kernel, None, variable.grid)

            return self.call_triton_kernel(new_var, args, kwargs, tx)



        if isinstance(variable.kernel, Autotuner):

            special_param_names = []

            for name in SPECIAL_CONFIG_NAMES:

                if name in variable.kernel.fn.arg_names:

                    special_param_names.append(name)



            if special_param_names:

                                                                                           

                                                                                           

                                                                                            

                                                                                         

                                                                                           

                                                                                           

                                                     

                updated = False

                new_configs = copy.deepcopy(variable.kernel.configs)

                for config in new_configs:

                    for name in special_param_names:

                        if name not in config.__dict__["kwargs"]:

                            assert name in config.__dict__, (

                                f"{name} must be in autotuning configs to be used as a kernel parameter"

                            )

                            config.__dict__["kwargs"][name] = config.__dict__[name]

                            updated = True



                if updated:

                    prune_configs_by = {

                        "perf_model": variable.kernel.perf_model,

                        "early_config_prune": variable.kernel.early_config_prune,

                        "configs_top_k": variable.kernel.configs_top_k,

                    }



                    new_kernel = autotune(

                        configs=new_configs, prune_configs_by=prune_configs_by, key=[]

                    )(variable.kernel.fn)

                    new_var = type(variable)(new_kernel, None, variable.grid)

                    return self.call_triton_kernel(new_var, args, kwargs, tx)



                                                         

                                                                                                                                                       

        default_perf_model = None

        default_early_config_prune = None



                              

        if isinstance(variable.kernel, Autotuner) and (

            variable.kernel.perf_model != default_perf_model

            or variable.kernel.early_config_prune != default_early_config_prune

        ):

                               

            named_args = dict(zip(variable.kernel.arg_names, args))



                                                                                            



            wrapped_early_configs_prune = self.wrap_user_defined_obj(

                variable.kernel.early_config_prune,

                tx,

                variable,

                "early_config_prune",

            )



            wrapped_perf_model = self.wrap_user_defined_obj(

                variable.kernel.perf_model, tx, variable, "perf_model"

            )



            wrapped_configs_top_k = self.wrap_user_defined_obj(

                variable.kernel.configs_top_k, tx, variable, "configs_top_k"

            )



            wrapped_configs = self.wrap_user_defined_obj(

                variable.kernel.configs, tx, variable, "configs"

            )



            pruned_configs = self.call_user_defined_fn(

                self.do_prune_configs,

                [

                    variable,

                    wrapped_early_configs_prune,

                    wrapped_perf_model,

                    wrapped_configs_top_k,

                    wrapped_configs,

                    named_args,

                    kwargs,

                ],

                {},

                tx,

                variable,

            )



            pruned_configs = self.maybe_unpack_configs(pruned_configs, tx)



                                                                           

                                        

            new_kernel = autotune(configs=pruned_configs, key=[])(variable.kernel.fn)

                                                                        

                                                                          

            new_var = type(variable)(new_kernel, None, variable.grid)

            return self.call_triton_kernel(new_var, args, kwargs, tx)



                                                                          

                                                 

        combined_args_raw = {**dict(zip(variable.kernel.arg_names, args)), **kwargs}



                                            

        configs = (

            [config.kwargs for config in variable.kernel.configs]

            if isinstance(variable.kernel, Autotuner)

            else [{}]

        )

        grids = []

        for config_args in configs:

                                                                               

                    

            grid = variable.grid

            assert grid is not None

            if self.is_callable(grid):

                                                                                

                meta = {**combined_args_raw, **config_args}

                grid = self.call_grid(grid, meta, tx)                          

            grids.append(self.check_grid(grid))



        for i in range(len(grids)):

            if not isinstance(grids[i], tuple):

                self.raise_unsupported("Only tuple grids are supported")

                                                                      

            if len(grids[i]) == 1:

                grids[i] = (grids[i][0], 1, 1)

            elif len(grids[i]) == 2:

                grids[i] = (grids[i][0], grids[i][1], 1)

            elif len(grids[i]) > 3:

                self.raise_unsupported("Grid can have at most rank 3")



        assert len(grids) != 0

        if isinstance(variable.kernel, JITFunction):

            constexprs = variable.kernel.constexprs

        else:

                                                                                                             

                                                                                                           

            assert isinstance(variable.kernel, Autotuner)

            constexprs = variable.kernel.fn.constexprs



        for idx, arg_name in enumerate(variable.kernel.arg_names):

            if idx in constexprs:

                if arg_name in combined_args_raw:

                                                                                         

                                                                                                          

                                         

                                                                      

                                                                                                                 

                                                             

                                                                                                                  

                     

                                                                                                                

                                                                                                                 

                    combined_args_raw[arg_name] = variable.specialize_symbolic(

                        combined_args_raw[arg_name]

                    )

        return self.call_HOP(variable, grids, combined_args_raw, tx)





                                                                               

                                                                                    

                                                        





class TracingTritonHOPifier(TritonHOPifier):

    def raise_unsupported(self, msg: str) -> Never:

        raise RuntimeError(msg)



    def is_callable(self, maybe_callable: Any) -> bool:

        return callable(maybe_callable)



    def get_value(self, val: Any) -> Any:

        return val



    def call_grid(

        self,

        grid: "TritonGridCallableType",

        meta: "TritonMetaParamsType",

        tx: None,

    ) -> tuple[Union[int, sympy.Expr, SymInt], ...]:

        assert tx is None

        assert isinstance(meta, dict)

        assert callable(grid)

        return grid(meta)



    def wrap_user_defined_obj(

        self,

        user_obj: Any,

        tx: Optional["InstructionTranslator"],

        variable: Optional[

            Union["TritonKernelVariable", "TraceableTritonKernelWrapper"]

        ],

        name: str,

    ) -> Any:

        assert tx is None

        return user_obj



    def call_user_defined_fn(

        self,

        user_fn: Callable[..., Any],

        args: list,

        kwargs: dict,

        tx: Optional["InstructionTranslator"],

        variable: Optional[

            Union["TritonKernelVariable", "TraceableTritonKernelWrapper"]

        ],

    ) -> Any:

        assert isinstance(args, list)

        assert isinstance(kwargs, dict)

        assert callable(user_fn)

        return user_fn(*args, **kwargs)



    def maybe_unpack_configs(

        self, configs: list["TritonConfig"], tx: Optional["InstructionTranslator"]

    ) -> list["TritonConfig"]:

        assert isinstance(configs, list)

        return configs



    def maybe_unpack_heuristic_result(self, result: Any) -> Any:

        return result



    def check_grid(

        self,

        grid: "TritonGridType",

    ) -> tuple[Union[int, sympy.Expr, SymInt], ...]:

        if not isinstance(grid, collections.abc.Sequence):

            raise RuntimeError(

                "wrap_triton can only handle grids that resolve to Sequence[int]."

            )

                            

        return tuple(grid)



    def store_non_graphable_args(

        self,

        combined_args: dict[str, Any],

    ) -> tuple[dict, int]:

        



        def is_graphable(val: Any) -> bool:

            return isinstance(val, (fx.node.base_types, fx.Node))



        non_graphable_args = {

            k: v for k, v in combined_args.items() if not is_graphable(v)

        }

        graphable_args = {k: v for k, v in combined_args.items() if is_graphable(v)}



        constant_args_idx = kernel_side_table.add_constant_args(non_graphable_args)



        return graphable_args, constant_args_idx



    def call_HOP(

        self,

        variable: "TraceableTritonKernelWrapper",

        grids: list["TritonGridTupleType"],

        combined_args: dict[str, Any],

        tx: None,

    ) -> None:

        assert tx is None

        assert isinstance(variable, TraceableTritonKernelWrapper)



        graphable_args, constant_args_idx = self.store_non_graphable_args(combined_args)



        assert isinstance(variable.kernel_idx, int)

        return triton_kernel_wrapper_mutation(

            kernel_idx=variable.kernel_idx,

            constant_args_idx=constant_args_idx,

            grid=grids,                          

                                              

                                             

            tma_descriptor_metadata={},

            kwargs=graphable_args,

        )





tracing_triton_hopifier_singleton = TracingTritonHOPifier()





class TraceableTritonKernelWrapper:

    kernel: "TritonKernelType"

    kernel_idx: Optional[int]

    grid: Optional["TritonGridType"]



    def __init__(

        self,

        kernel: "TritonKernelType",

        kernel_idx: Optional[int],

        grid: Optional["TritonGridType"],

    ) -> None:

        self.kernel = None

        self.grid = None

        tracing_triton_hopifier_singleton.init_variable(self, kernel, kernel_idx, grid)

        assert self.kernel is not None



    def __getitem__(self, *args: Sequence[Any]) -> "TraceableTritonKernelWrapper":

        return tracing_triton_hopifier_singleton.call_getitem(self, args)                              



    def run(self, *args: Sequence[Any], **kwargs: dict[str, Any]) -> Any:

        from torch._library.triton import is_wrap_triton_enabled



        if is_wrap_triton_enabled():

            return tracing_triton_hopifier_singleton.call_run(self, args, kwargs, None)

        else:

            assert self.kernel is not None

            return self.kernel.run(*args, **kwargs)



    def __call__(self, *args: Sequence[Any], **kwargs: dict[str, Any]) -> Any:

        from torch._library.triton import is_wrap_triton_enabled



        if is_wrap_triton_enabled():

            return tracing_triton_hopifier_singleton.call_triton_kernel(

                self, args, kwargs, None

            )

        else:

            assert self.kernel is not None

            return self.kernel[self.grid](*args, **kwargs)



    def specialize_symbolic(self, arg: Sequence[Any]) -> Any:

        import torch



                                                                                 

        if isinstance(arg, (torch.SymInt, torch.SymBool, torch.SymFloat)):

            return guard_scalar(arg)

        return arg

