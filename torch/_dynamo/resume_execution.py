



import copy

import dataclasses

import sys

import types

from collections.abc import Iterable

from contextlib import AbstractContextManager

from typing import Any, Callable, cast, Optional



from .bytecode_transformation import (

    add_push_null,

    bytecode_from_template,

    create_call_function,

    create_instruction,

    create_jump_absolute,

    create_load_const,

    Instruction,

    overwrite_instruction,

    transform_code_object,

    unique_id,

)

from .utils import ExactWeakKeyDictionary





                              

CO_OPTIMIZED = 0x0001

CO_NEWLOCALS = 0x0002

CO_VARARGS = 0x0004

CO_VARKEYWORDS = 0x0008

CO_NESTED = 0x0010

CO_GENERATOR = 0x0020

CO_NOFREE = 0x0040

CO_COROUTINE = 0x0080

CO_ITERABLE_COROUTINE = 0x0100

CO_ASYNC_GENERATOR = 0x0200



                                                     

TORCH_DYNAMO_RESUME_IN_PREFIX = "torch_dynamo_resume_in"

IS_TRACING_RESUME_PROLOGUE_VARNAME = "__is_tracing_resume_prologue"





def _initial_push_null(insts: list[Instruction]) -> None:

    if sys.version_info >= (3, 11):

        insts.append(create_instruction("PUSH_NULL"))

        if sys.version_info < (3, 13):

            insts.append(create_instruction("SWAP", arg=2))





                                                                                        

def _bytecode_from_template_with_split(

    template: Callable[..., Any],

    stack_index: int,

    varname_map: Optional[dict[str, Any]] = None,

) -> tuple[list[Instruction], list[Instruction]]:

    template_code = bytecode_from_template(template, varname_map=varname_map)

    template_code.append(create_instruction("POP_TOP"))



                                        

    for inst in template_code:

        if inst.exn_tab_entry:

            inst.exn_tab_entry.depth += stack_index



                                                                                                       

    dummy_idx, dummy_inst = next(

        (

            (i, inst)

            for i, inst in enumerate(template_code)

            if inst.opname == "LOAD_FAST" and inst.argval == "dummy"

        ),

        (None, None),

    )

    assert dummy_idx is not None and dummy_inst is not None



                                                                   

    overwrite_instruction(dummy_inst, [create_instruction("NOP")])



                                                                                      

    assert template_code[dummy_idx + 1].opname == "POP_TOP"

    overwrite_instruction(template_code[dummy_idx + 1], [create_instruction("NOP")])



    return template_code[: dummy_idx + 1], template_code[dummy_idx + 1 :]





def _try_except_tf_mode_template(dummy: Any, stack_var_name: Any) -> None:

                                                                                           

                             

    global __import_torch_dot__dynamo_dot_utils

    try:

        dummy

    except:                    

        __import_torch_dot__dynamo_dot_utils.set_torch_function_mode_stack(                              

            stack_var_name

        )

        raise





@dataclasses.dataclass(frozen=True)

class ReenterWith:

    stack_index: int

    target_values: Optional[tuple[Any, ...]] = None



    def try_except_torch_function_mode(

        self, code_options: dict[str, Any], cleanup: list[Instruction]

    ) -> list[Instruction]:

        

        from .variables.torch_function import get_prev_stack_var_name



        setup_try_except, epilogue = _bytecode_from_template_with_split(

            _try_except_tf_mode_template,

            self.stack_index,

            varname_map={"stack_var_name": get_prev_stack_var_name()},

        )

        cleanup[:] = epilogue + cleanup



        return setup_try_except



                                                                           

                                                                                  

    def try_finally(

        self, code_options: dict[str, Any], cleanup: list[Instruction]

    ) -> list[Instruction]:

        

                                                              

        load_args = []

        if self.target_values:

            load_args = [create_load_const(val) for val in self.target_values]

        ctx_name = unique_id(f"___context_manager_{self.stack_index}")

        if ctx_name not in code_options["co_varnames"]:

            code_options["co_varnames"] += (ctx_name,)

        for name in ["__enter__", "__exit__"]:

            if name not in code_options["co_names"]:

                code_options["co_names"] += (name,)



        create_ctx: list[Instruction] = []

        _initial_push_null(create_ctx)

        create_ctx.extend(

            [

                *load_args,

                *create_call_function(len(load_args), False),

                create_instruction("STORE_FAST", argval=ctx_name),

            ]

        )



        def _template(ctx: AbstractContextManager[Any], dummy: Any) -> None:

            ctx.__enter__()

            try:

                dummy

            finally:

                ctx.__exit__(None, None, None)



        setup_try_finally, epilogue = _bytecode_from_template_with_split(

            _template, self.stack_index, varname_map={"ctx": ctx_name}

        )

        cleanup[:] = epilogue + cleanup

        return create_ctx + setup_try_finally



    def __call__(

        self, code_options: dict[str, Any], cleanup: list[Instruction]

    ) -> tuple[list[Instruction], Optional[Instruction]]:

        

                                                              

        load_args = []

        if self.target_values:

            load_args = [create_load_const(val) for val in self.target_values]



        create_ctx: list[Instruction] = []

        _initial_push_null(create_ctx)

        create_ctx.extend(

            [

                *load_args,

                *create_call_function(len(load_args), False),

            ]

        )



        def _template(ctx: AbstractContextManager[Any], dummy: Any) -> None:

            with ctx:

                dummy



        setup_with, epilogue = _bytecode_from_template_with_split(

            _template, self.stack_index

        )

        cleanup[:] = epilogue + cleanup



        load_fast_ctx_inst = next(

            (

                inst

                for inst in setup_with

                if inst.opname == "LOAD_FAST" and inst.argval == "ctx"

            ),

            None,

        )

        assert load_fast_ctx_inst is not None

                                                                                

        overwrite_instruction(load_fast_ctx_inst, [create_instruction("NOP")])



                    

        push_exc_info_gen = (

            inst for inst in epilogue if inst.opname == "PUSH_EXC_INFO"

        )

        push_exc_info_inst = next(push_exc_info_gen, None)

                                                 

        assert next(push_exc_info_gen, None) is None



        return create_ctx + setup_with, push_exc_info_inst





@dataclasses.dataclass

class ResumeFunctionMetadata:

    code: types.CodeType

    instructions: list[Instruction] = dataclasses.field(default_factory=list)

                         

                                                                                

                                                                               



                                                                            

    prefix_block_target_offset_remap: list[int] = dataclasses.field(

        default_factory=list

    )

                                                                        

    block_target_offset_remap: Optional[dict[int, int]] = None





def _filter_iter(

    l1: Iterable[Any],

    l2: Iterable[Any],

    cond: Callable[[Any, Any], bool],

) -> list[Any]:

    

    it = iter(l2)

    res: list[Instruction] = []

    try:

        cur = next(it)

        for val in l1:

            if cond(val, cur):

                res.append(val)

                cur = next(it)

    except StopIteration:

        pass

    return res





def _load_tuple_and_call(tup: tuple[Any, ...]) -> list[Instruction]:

    insts: list[Instruction] = []

    _initial_push_null(insts)

    insts.extend(create_load_const(val) for val in tup)

    insts.extend(create_call_function(len(tup), False))

    return insts





class ContinueExecutionCache:

    cache = ExactWeakKeyDictionary()

    generated_code_metadata = ExactWeakKeyDictionary()



    @classmethod

    def lookup(cls, code: types.CodeType, lineno: int, *key: Any) -> types.CodeType:

        if code not in cls.cache:

            cls.cache[code] = {}

        key = tuple(key)

        if key not in cls.cache[code]:

            cls.cache[code][key] = cls.generate(code, lineno, *key)

        return cls.cache[code][key]



    @classmethod

    def generate(

        cls,

        code: types.CodeType,

        lineno: int,

        offset: int,

        setup_fn_target_offsets: tuple[int, ...],                             

        nstack: int,

        argnames: tuple[str, ...],

        argnames_null: tuple[str, ...],

        setup_fns: tuple[ReenterWith, ...],

        stack_ctx_vars: tuple[tuple[int, tuple[Any, ...]], ...],

        argnames_ctx_vars: tuple[tuple[str, tuple[Any, ...]], ...],

        null_idxes: tuple[int, ...],

                                                                      

                                                                

        nested_code_objs: tuple[types.CodeType],

    ) -> types.CodeType:

        assert offset is not None

        assert not (

            code.co_flags

            & (CO_GENERATOR | CO_COROUTINE | CO_ITERABLE_COROUTINE | CO_ASYNC_GENERATOR)

        )

        assert code.co_flags & CO_OPTIMIZED

        if code in ContinueExecutionCache.generated_code_metadata:

            return cls.generate_based_on_original_code_object(

                code,

                lineno,

                offset,

                setup_fn_target_offsets,

                nstack,

                argnames,

                argnames_null,

                setup_fns,

                stack_ctx_vars,

                argnames_ctx_vars,

                null_idxes,

                nested_code_objs,

            )



        is_py311_plus = sys.version_info >= (3, 11)

        meta = ResumeFunctionMetadata(code)



        def update(

            instructions: list[Instruction], code_options: dict[str, Any]

        ) -> None:

            meta.instructions = copy.deepcopy(instructions)



            args = ["__nested_resume_fns", "__nested_frame_values"]

            args += [f"___stack{i}" for i in range(nstack)]

            args.extend(v for v in argnames if v not in args)

            freevars = tuple(code_options["co_cellvars"] or []) + tuple(

                code_options["co_freevars"] or []

            )

            freevars = tuple(sorted(freevars))

            code_options["co_name"] = (

                f"{TORCH_DYNAMO_RESUME_IN_PREFIX}_{code_options['co_name']}_at_{lineno}"

            )

            if is_py311_plus:

                qualified_path = code_options["co_qualname"].rsplit(".", maxsplit=1)

                if len(qualified_path) == 1:

                    code_options["co_qualname"] = code_options["co_name"]

                else:

                    assert len(qualified_path) == 2

                    module_name, co_name = qualified_path

                    code_options["co_qualname"] = (

                        f"{module_name}.{TORCH_DYNAMO_RESUME_IN_PREFIX}_{co_name}_at_{lineno}"

                    )

            code_options["co_firstlineno"] = lineno

            code_options["co_cellvars"] = ()

            code_options["co_freevars"] = freevars

            code_options["co_argcount"] = len(args)

            code_options["co_posonlyargcount"] = 0

            code_options["co_kwonlyargcount"] = 0

            code_options["co_varnames"] = tuple(

                args

                + [v for v in argnames_null if v not in args]

                + [v for v in code_options["co_varnames"] if v not in args]

                + [IS_TRACING_RESUME_PROLOGUE_VARNAME]

            )

            code_options["co_flags"] = code_options["co_flags"] & ~(

                CO_VARARGS | CO_VARKEYWORDS

            )

            target = next(i for i in instructions if i.offset == offset)



            prefix = []

            if is_py311_plus:

                if freevars:

                    prefix.append(

                        create_instruction("COPY_FREE_VARS", arg=len(freevars))

                    )

                prefix.append(create_instruction("RESUME", arg=0))



                                                                     

                                                                                    

                                                                     

            prefix.extend(

                [

                    create_instruction("LOAD_CONST", argval=True),

                    create_instruction(

                        "STORE_FAST", argval=IS_TRACING_RESUME_PROLOGUE_VARNAME

                    ),

                ]

            )



            cleanup: list[Instruction] = []

            hooks = {fn.stack_index: fn for fn in setup_fns}

            hook_target_offsets = {

                fn.stack_index: setup_fn_target_offsets[i]

                for i, fn in enumerate(setup_fns)

            }

            offset_to_inst = {inst.offset: inst for inst in instructions}

                                                                       

            old_hook_target_remap = {}

            null_idxes_i = 0

            stack_ctx_vars_d = dict(stack_ctx_vars)                                        

            for i in range(nstack):

                while (

                    null_idxes_i < len(null_idxes)

                    and null_idxes[null_idxes_i] == i + null_idxes_i

                ):

                    prefix.append(create_instruction("PUSH_NULL"))

                    null_idxes_i += 1

                prefix.append(create_instruction("LOAD_FAST", argval=f"___stack{i}"))

                if i in hooks:

                    hook = hooks.pop(i)

                    hook_insts, exn_target = hook(code_options, cleanup)

                    prefix.extend(hook_insts)

                    if is_py311_plus:

                        hook_target_offset = hook_target_offsets.pop(i)

                        old_hook_target = offset_to_inst[hook_target_offset]

                        meta.prefix_block_target_offset_remap.append(hook_target_offset)

                        old_hook_target_remap[old_hook_target] = exn_target

                if i in stack_ctx_vars_d:

                                                                                        

                                                                     

                    prefix.extend(_load_tuple_and_call(stack_ctx_vars_d[i]))



            if is_py311_plus:

                                                                                         

                                                                            

                meta.prefix_block_target_offset_remap = list(

                    reversed(meta.prefix_block_target_offset_remap)

                )



            assert not hooks



                                                                        

                                                          

            for name, vals in argnames_ctx_vars:

                prefix.append(create_instruction("LOAD_FAST", argval=name))

                prefix.extend(_load_tuple_and_call(vals))

                prefix.append(create_instruction("STORE_FAST", argval=name))



                                                             

            if argnames_null:

                assert sys.version_info >= (3, 12)

                for v in argnames_null:

                    assert v not in args

                    prefix.extend(

                        [

                            create_instruction("PUSH_NULL"),

                            create_instruction("STORE_FAST", argval=v),

                        ]

                    )



                                         

            if nested_code_objs:

                prefix.extend(

                    [

                                                             

                        *add_push_null(

                            [

                                create_instruction(

                                    "LOAD_FAST", argval="__nested_resume_fns"

                                ),

                                create_instruction("LOAD_CONST", argval=-1),

                                create_instruction("BINARY_SUBSCR"),

                            ]

                        ),

                                                     

                        create_instruction("LOAD_FAST", argval="__nested_resume_fns"),

                        create_instruction("LOAD_CONST", argval=-1),

                        create_instruction("DELETE_SUBSCR"),

                                                                           

                        create_instruction("LOAD_FAST", argval="__nested_resume_fns"),

                        create_instruction("LOAD_FAST", argval="__nested_frame_values"),

                        create_instruction("BUILD_LIST", arg=2),

                                                        

                        create_instruction("LOAD_FAST", argval="__nested_frame_values"),

                        create_instruction("LOAD_CONST", argval=-1),

                        create_instruction("BINARY_SUBSCR"),

                                  

                                                  

                                                    

                                                         

                           

                        create_instruction("LIST_EXTEND", arg=1),

                                                       

                        create_instruction("LOAD_FAST", argval="__nested_frame_values"),

                        create_instruction("LOAD_CONST", argval=-1),

                        create_instruction("DELETE_SUBSCR"),

                                                

                        create_instruction("DELETE_FAST", argval="__nested_resume_fns"),

                        create_instruction(

                            "DELETE_FAST", argval="__nested_frame_values"

                        ),

                                                                                   

                                              

                        create_instruction("LOAD_CONST", argval=False),

                        create_instruction(

                            "STORE_FAST", argval=IS_TRACING_RESUME_PROLOGUE_VARNAME

                        ),

                                         

                        create_instruction("CALL_FUNCTION_EX", arg=0),

                    ]

                )

            else:

                                                                                          

                prefix.extend(

                    [

                        create_instruction("LOAD_CONST", argval=False),

                        create_instruction(

                            "STORE_FAST", argval=IS_TRACING_RESUME_PROLOGUE_VARNAME

                        ),

                    ]

                )



            prefix.append(create_jump_absolute(target))



                                                                                       

                                                                                        

                                                                                             

            for inst in instructions:

                if inst.offset == target.offset:

                    break

                inst.starts_line = None

                if sys.version_info >= (3, 11):

                    inst.positions = None



            if cleanup:

                prefix.extend(cleanup)

                prefix.extend(cls.unreachable_codes(code_options))



                                                                  

            if old_hook_target_remap:

                assert is_py311_plus

                for inst in instructions:

                    if (

                        inst.exn_tab_entry

                        and inst.exn_tab_entry.target in old_hook_target_remap

                    ):

                        inst.exn_tab_entry.target = old_hook_target_remap[                            

                            inst.exn_tab_entry.target

                        ]



                                                          

            instructions[:] = prefix + instructions



        new_code, _ = transform_code_object(code, update)

        ContinueExecutionCache.generated_code_metadata[new_code] = meta

        return new_code



    @staticmethod

    def unreachable_codes(code_options: dict[str, Any]) -> list[Instruction]:

        

        return [

            create_load_const(None),

            create_instruction("RAISE_VARARGS", arg=1),

        ]



    @classmethod

    def generate_based_on_original_code_object(

        cls,

        code: types.CodeType,

        lineno: int,

        offset: int,

        setup_fn_target_offsets: tuple[int, ...],

        *args: Any,

    ) -> types.CodeType:

        



        meta: ResumeFunctionMetadata = ContinueExecutionCache.generated_code_metadata[

            code

        ]

        new_offset = None



        def find_new_offset(

            instructions: list[Instruction], code_options: dict[str, Any]

        ) -> None:

            nonlocal new_offset

            (target,) = (i for i in instructions if i.offset == offset)

                                                                                            

            (new_target,) = (

                i2

                for i1, i2 in zip(reversed(instructions), reversed(meta.instructions))

                if i1 is target

            )

            assert target.opcode == new_target.opcode

            new_offset = new_target.offset



        transform_code_object(code, find_new_offset)



        if sys.version_info >= (3, 11):

                                                                             

                                                                                 

                                                                            

                                                                           

            if not meta.block_target_offset_remap:

                block_target_offset_remap = meta.block_target_offset_remap = {}



                def remap_block_offsets(

                    instructions: list[Instruction], code_options: dict[str, Any]

                ) -> None:

                                                                                  

                                                                                   

                                                                                        

                                                                                      

                               

                    prefix_blocks: list[Instruction] = []

                    for inst in instructions:

                        if len(prefix_blocks) == len(

                            meta.prefix_block_target_offset_remap

                        ):

                            break

                        if inst.opname == "PUSH_EXC_INFO":

                            prefix_blocks.append(inst)



                                         

                    for inst, o in zip(

                        prefix_blocks, meta.prefix_block_target_offset_remap

                    ):

                        block_target_offset_remap[cast(int, inst.offset)] = o



                                                                               

                    old_start_offset = (

                        cast(int, prefix_blocks[-1].offset) if prefix_blocks else -1

                    )

                                               

                    old_inst_offsets = sorted(

                        n for n in setup_fn_target_offsets if n > old_start_offset

                    )

                    targets = _filter_iter(

                        instructions, old_inst_offsets, lambda inst, o: inst.offset == o

                    )

                    new_targets = _filter_iter(

                        zip(reversed(instructions), reversed(meta.instructions)),

                        targets,

                        lambda v1, v2: v1[0] is v2,

                    )

                    for new, old in zip(new_targets, targets):

                        block_target_offset_remap[old.offset] = new[1].offset



                transform_code_object(code, remap_block_offsets)



                                                                         

            setup_fn_target_offsets = tuple(

                meta.block_target_offset_remap[n] for n in setup_fn_target_offsets

            )

        return ContinueExecutionCache.lookup(

            meta.code, lineno, new_offset, setup_fn_target_offsets, *args

        )

