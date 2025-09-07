



import collections

import contextlib

import inspect

import warnings

import weakref

from collections.abc import Generator, MutableMapping

from types import CellType

from typing import Any, Optional, TYPE_CHECKING



import torch.nn

from torch._dynamo.variables.misc import AutogradFunctionContextVariable



from . import graph_break_hints, utils, variables

from .bytecode_transformation import (

    bytecode_from_template,

    create_call_function,

    create_call_method,

    create_instruction,

)

from .codegen import PyCodegen

from .exc import SideEffectsError, unimplemented_v2

from .source import GlobalSource, LocalCellSource, LocalSource, Source

from .utils import is_frozen_dataclass, nn_module_new, object_new

from .variables.base import (

    AttributeMutation,

    AttributeMutationExisting,

    AttributeMutationNew,

    is_side_effect_safe,

    ValueMutationExisting,

    ValueMutationNew,

    VariableTracker,

)

from .variables.user_defined import FrozenDataClassVariable





if TYPE_CHECKING:

    from torch._dynamo.output_graph import OutputGraph

    from torch._dynamo.symbolic_convert import InstructionTranslatorBase

    from torch._dynamo.variables.lists import ListVariable





def _manual_dict_setitem(

    dict_from: dict[Any, Any], dict_to: dict[Any, Any], mro_index: int

) -> None:

                                                                               

                                                                            

                                                                               

                    

    dict_class = type(dict_to).__mro__[mro_index]

    dict_class.clear(dict_to)                              

    for k, v in dict_from.items():

        dict_class.__setitem__(dict_to, k, v)                       





def _manual_list_update(list_from: list[Any], list_to: list[Any]) -> None:

    list.clear(list_to)

    list.extend(list_to, list_from)





class SideEffects:

    



    id_to_variable: dict[int, VariableTracker]

    store_attr_mutations: dict[VariableTracker, dict[str, VariableTracker]]

    keepalive: list[Any]



    def __init__(

        self,

        output_graph: "OutputGraph",

        id_to_variable: Optional[dict[int, VariableTracker]] = None,

        store_attr_mutations: Optional[

            dict[VariableTracker, dict[str, VariableTracker]]

        ] = None,

        keepalive: Optional[list[Any]] = None,

        save_for_backward: Optional[

            list[tuple[AutogradFunctionContextVariable, list[VariableTracker]]]

        ] = None,

        tensor_hooks: Optional[

            dict[

                int,

                tuple[

                    "variables.TensorVariable",

                    VariableTracker,

                    "variables.RemovableHandleVariable",

                    str,

                ],

            ]

        ] = None,

    ) -> None:

        super().__init__()

        self.output_graph_weakref = weakref.ref(output_graph)

        self.id_to_variable = id_to_variable or {}

        self.store_attr_mutations = store_attr_mutations or {}

        self.keepalive = keepalive or []

        self.save_for_backward = save_for_backward or []

        self.tensor_hooks = tensor_hooks or {}

                                                                            

              

        self._has_existing_dict_mutation = False

                                                                                                                     

                                                                                            

        self.ca_final_callbacks_var: Optional[ListVariable] = None



                                                                        

                                                                                   

                                                                                  

                                                               

                                                                        

                                                                                   

                                                                          

        self.ignore_mutation_on_these_variables: set[VariableTracker] = set()



    def ignore_mutations_on(self, var: VariableTracker) -> None:

        

        self.ignore_mutation_on_these_variables.add(var)



    def stop_ignoring_mutations_on(self, var: VariableTracker) -> None:

        

        if var in self.ignore_mutation_on_these_variables:

            self.ignore_mutation_on_these_variables.remove(var)



    def __eq__(self, other: object) -> bool:

        assert isinstance(other, SideEffects)

                                   

        return (

            self.id_to_variable == other.id_to_variable

            and self.store_attr_mutations == other.store_attr_mutations

            and self.save_for_backward == other.save_for_backward

            and self.tensor_hooks == other.tensor_hooks

        )



    def diff(self, other: "SideEffects") -> Optional[str]:

        if self.id_to_variable != other.id_to_variable:

            sk_itv = self.id_to_variable.keys()

            ok_itv = other.id_to_variable.keys()

            if sk_itv != ok_itv:

                return f"id_to_variable keys: {sk_itv} != {ok_itv}"

                                                                     

                                     

            return "id_to_variable: unknown diff"

        elif self.store_attr_mutations != other.store_attr_mutations:

            sk_sam = self.store_attr_mutations.keys()

            ok_sam = other.store_attr_mutations.keys()

            if sk_sam != ok_sam:

                return f"store_attr_mutations keys: {sk_sam} != {ok_sam}"

            return "store_attr_mutations: unknown diff"

        elif self.save_for_backward != other.save_for_backward:

            return "save_for_backward"

        elif self.tensor_hooks != other.tensor_hooks:

            return "tensor_hooks"

        else:

            return None



    def clone(self) -> "SideEffects":

        

        ref = self.output_graph_weakref()

        assert ref is not None

        return self.__class__(

            output_graph=ref,

            id_to_variable=dict(self.id_to_variable),

            store_attr_mutations={

                k: dict(v) for k, v in self.store_attr_mutations.items()

            },

            keepalive=list(self.keepalive),

            save_for_backward=self.save_for_backward,

            tensor_hooks=self.tensor_hooks,

        )



    def __contains__(self, item: Any) -> bool:

        return id(item) in self.id_to_variable



    def __getitem__(self, item: Any) -> VariableTracker:

        return self.id_to_variable[id(item)]



    def should_allow_side_effects_under_checkpoint(self) -> bool:

        output_graph = self.output_graph_weakref()

        return bool(

            output_graph

            and output_graph.current_tx.output.current_tracer.under_activation_checkpoint

            and output_graph.current_tx.output.current_tracer.allow_side_effects_under_checkpoint

        )



    def should_allow_externally_visible_side_effects_in_subtracer(self) -> bool:

        output_graph = self.output_graph_weakref()

        return bool(

            output_graph

            and output_graph.current_tx.output.current_tracer.unsafe_allow_externally_visible_side_effects

        )



    def is_reconstructing_generator(self) -> bool:

        output_graph = self.output_graph_weakref()



        return bool(

            output_graph

            and output_graph.current_tx.output.current_tracer.is_reconstructing_generator

        )



    def check_allowed_side_effect(self, item: VariableTracker) -> bool:

        from torch._dynamo.variables.misc import AutogradFunctionContextVariable



                                                                        

                           

        if isinstance(item, AutogradFunctionContextVariable):

            return True

        if self.should_allow_externally_visible_side_effects_in_subtracer():

            return True

        if self.should_allow_side_effects_under_checkpoint():

            return True

        if self.is_reconstructing_generator():

                                                                      

                                                                           

            raise SideEffectsError(

                "Cannot reconstruct a generator with variable mutations. "

                "Dynamo needs to fully exhaust the generator, which may cause "

                "unintended variable modifications."

            )

        if not is_side_effect_safe(item.mutation_type):

                                             

            unimplemented_v2(

                gb_type="HigherOrderOperator: Mutating a variable not in the current scope (SideEffects)",

                context="",

                explanation="This is not supported.",

                hints=[],

            )

        return False



    def store_attr(

        self, item: VariableTracker, name: str, value: VariableTracker

    ) -> None:

        assert self.is_attribute_mutation(item)

        self.check_allowed_side_effect(item)

        if item not in self.store_attr_mutations:

            self.store_attr_mutations[item] = {}

        self.store_attr_mutations[item][name] = value



    def load_attr(

        self,

        item: VariableTracker,

        name: str,

        deleted_ok: bool = False,

        check: bool = False,

    ) -> VariableTracker:

        if check:

            assert self.is_attribute_mutation(item)

        result = self.store_attr_mutations[item][name]

        if not deleted_ok and isinstance(result, variables.DeletedVariable):

            unimplemented_v2(

                gb_type="Attempted to read a deleted variable",

                context=f"item: {item}, name: {name}",

                explanation="",

                hints=[*graph_break_hints.USER_ERROR],

            )

        return result



    def store_cell(self, cellvar: VariableTracker, value: VariableTracker) -> None:

        if cellvar.is_immutable():

            unimplemented_v2(

                gb_type="Write to immutable cell",

                context=f"cellvar: {cellvar}, value: {value}",

                explanation="Dynamo doesn't support writing to immutable/sourceless cell variables.",

                hints=[*graph_break_hints.DIFFICULT],

            )

        assert isinstance(cellvar, variables.CellVariable)

        assert isinstance(value, variables.VariableTracker)

        self.store_attr(cellvar, "cell_contents", value)



    def load_cell(self, cellvar: VariableTracker) -> VariableTracker:

        assert isinstance(cellvar, variables.CellVariable)

        if self.has_pending_mutation_of_attr(cellvar, "cell_contents"):

            return self.load_attr(cellvar, "cell_contents", check=False)

        if cellvar.pre_existing_contents:

            return cellvar.pre_existing_contents

        unimplemented_v2(

            gb_type="Read uninitialized cell",

            context=str(cellvar),

            explanation="Attempted to read a cell variable that has not been populated yet.",

            hints=[*graph_break_hints.USER_ERROR],

        )



    def load_global(self, gvar: VariableTracker, name: str) -> VariableTracker:

        assert isinstance(gvar, variables.VariableTracker)

        return self.load_attr(gvar, name)



    def store_global(

        self, gvar: VariableTracker, name: str, value: VariableTracker

    ) -> None:

        assert isinstance(gvar, variables.VariableTracker)

        assert isinstance(value, variables.VariableTracker)

        self.store_attr(gvar, name, value)



    @staticmethod

    def cls_supports_mutation_side_effects(cls: type) -> bool:

        return inspect.getattr_static(cls, "__getattribute__", None) in (

            object.__getattribute__,

            dict.__getattribute__,

            set.__getattribute__,

            frozenset.__getattribute__,

            int.__getattribute__,

            str.__getattribute__,

            list.__getattribute__,

            tuple.__getattribute__,

            BaseException.__getattribute__,

        )



    def is_attribute_mutation(self, item: VariableTracker) -> bool:

        return isinstance(item.mutation_type, AttributeMutation)



    def has_pending_mutation(self, item: VariableTracker) -> bool:

        return self.is_attribute_mutation(item) and bool(

            self.store_attr_mutations.get(item)

        )



    def has_pending_mutation_of_attr(self, item: VariableTracker, name: str) -> bool:

        return self.is_attribute_mutation(

            item

        ) and name in self.store_attr_mutations.get(item, ())



    def is_modified(self, item: VariableTracker) -> bool:

        if item.is_immutable():

            return False

        if isinstance(item.mutation_type, (AttributeMutationNew, ValueMutationNew)):

            return True



        if isinstance(item, variables.UserDefinedObjectVariable):

                                                                         

            return item in self.store_attr_mutations or item.is_underlying_vt_modified(

                self

            )



        if self.is_attribute_mutation(item):

            return item in self.store_attr_mutations



        return item.mutation_type.is_modified                              



    def _track_obj(

        self,

        item: Any,

        variable: VariableTracker,

        mutation_type_cls: type = ValueMutationExisting,

    ) -> VariableTracker:

        

        if id(item) in self.id_to_variable:

            raise AssertionError(

                f"{variable} is already tracked for mutation. This could be "

                "because you are not using VariableBuilder to construct "

                "the variable tracker. "

                f"Source of new object: {variable.source}. "

                f"Source of previously tracked object: {self.id_to_variable[id(item)].source}."

            )



        variable.mutation_type = mutation_type_cls()

        self.id_to_variable[id(item)] = variable

        self.keepalive.append(item)

        return variable



    track_mutable = _track_obj



    def track_object_existing(

        self,

        item: Any,

        variable: VariableTracker,

    ) -> VariableTracker:

        return self._track_obj(

            item,

            variable,

            mutation_type_cls=AttributeMutationExisting,

        )



    def track_object_new(

        self,

        cls_source: Source,

        user_cls: Any,

        variable_cls: Any,

        options: dict[str, Any],

    ) -> VariableTracker:

        if user_cls is torch.autograd.function.FunctionCtx:

            with warnings.catch_warnings(record=True):

                obj = torch.autograd.Function()

        else:

            obj = object_new(user_cls)

        variable = variable_cls(

            obj,

            mutation_type=AttributeMutationNew(cls_source),

            **options,

        )

        self.id_to_variable[id(obj)] = variable

        self.keepalive.append(obj)

        return variable



    def get_variable_cls(self, user_cls: type) -> type:

        from torch.overrides import TorchFunctionMode



        from .variables.ctx_manager import GenericContextWrappingVariable

        from .variables.torch_function import TorchFunctionModeVariable

        from .variables.user_defined import is_forbidden_context_manager



        variable_cls: type[variables.UserDefinedObjectVariable] = (

            variables.UserDefinedObjectVariable

        )

        if issubclass(

            user_cls, TorchFunctionMode

        ) and TorchFunctionModeVariable.is_supported_torch_function_mode(user_cls):

            variable_cls = TorchFunctionModeVariable

        elif (

            hasattr(user_cls, "__enter__")

            and hasattr(user_cls, "__exit__")

            and not is_forbidden_context_manager(user_cls)

        ):

            variable_cls = GenericContextWrappingVariable

        elif issubclass(user_cls, torch.nn.Module):

            variable_cls = variables.UnspecializedNNModuleVariable

        elif issubclass(user_cls, (dict, collections.OrderedDict)):

            variable_cls = variables.UserDefinedDictVariable

        elif issubclass(user_cls, (set, frozenset)):

            variable_cls = variables.UserDefinedSetVariable

        elif issubclass(user_cls, tuple):

            variable_cls = variables.UserDefinedTupleVariable

        elif issubclass(user_cls, list):

            variable_cls = variables.UserDefinedListVariable

        elif issubclass(user_cls, MutableMapping):

            variable_cls = variables.MutableMappingVariable

        elif is_frozen_dataclass(user_cls):

            variable_cls = FrozenDataClassVariable

        elif issubclass(user_cls, BaseException):

            variable_cls = variables.UserDefinedExceptionObjectVariable

        assert issubclass(variable_cls, variables.UserDefinedObjectVariable)

        return variable_cls



    def get_example_value(

        self,

        base_cls_vt: VariableTracker,

        cls_vt: VariableTracker,

        init_args: list[VariableTracker],

    ) -> Any:

        user_cls = cls_vt.value                              

        if issubclass(user_cls, torch.nn.Module):

                                                                               

            obj = nn_module_new(user_cls)

        else:

            if isinstance(base_cls_vt, variables.BuiltinVariable):

                base_cls = base_cls_vt.fn

            elif isinstance(base_cls_vt, variables.UserDefinedClassVariable):

                base_cls = base_cls_vt.value

            else:

                raise RuntimeError(f"Unexpected base_cls_vt {base_cls_vt}")



            assert variables.UserDefinedClassVariable.is_supported_new_method(

                base_cls.__new__

            )

                                                                             

                                                                            

                                                                                

                                                

                                                                        

                                                          



            obj = base_cls.__new__(user_cls)

        return obj



    def track_new_user_defined_object(

        self,

        base_cls_vt: VariableTracker,

        cls_vt: VariableTracker,

        init_args: list[VariableTracker],

    ) -> VariableTracker:

        

        cls_source = cls_vt.source

        user_cls = cls_vt.value                              

        variable_cls = self.get_variable_cls(user_cls)

        obj = self.get_example_value(base_cls_vt, cls_vt, init_args)



        variable = variable_cls(

            obj,

            cls_source=cls_vt.source,

            base_cls_vt=base_cls_vt,

            init_args=init_args,

            mutation_type=AttributeMutationNew(cls_source),

        )

        self.id_to_variable[id(obj)] = variable

        self.keepalive.append(obj)

        return variable



    def track_cell_new(

        self,

    ) -> VariableTracker:

        obj = object()

        variable = variables.CellVariable(

            mutation_type=AttributeMutationNew(),

        )

        self.id_to_variable[id(obj)] = variable

        self.keepalive.append(obj)

        return variable



    def track_cell_existing(

        self, source: Optional[Source], cell: CellType, contents: VariableTracker

    ) -> VariableTracker:

        variable = variables.CellVariable(

                                                                              

                                                       

            mutation_type=None if source is None else AttributeMutationExisting(),

            pre_existing_contents=contents,

            source=source,

        )

        self.id_to_variable[id(cell)] = variable

        self.keepalive.append(cell)

        return variable



    def track_global_existing(self, source: Source, item: Any) -> VariableTracker:

        variable = variables.NewGlobalVariable(

            mutation_type=AttributeMutationExisting(),

            source=source,

        )

        self.id_to_variable[id(item)] = variable

        self.keepalive.append(item)

        return variable



    def track_save_for_backward(

        self, ctx: VariableTracker, args: list[VariableTracker]

    ) -> None:

        assert isinstance(ctx, variables.AutogradFunctionContextVariable)

        self.save_for_backward.append((ctx, args))



    def track_runahead_tensor_and_symvar_side_effects(

        self, other: "SideEffects"

    ) -> None:

                                                                          

                                                                               

                                                         

        for other_item in other.keepalive:

            other_id = id(other_item)

            other_variable = other.id_to_variable[other_id]

            if other_id not in self.id_to_variable and isinstance(

                other_variable, (variables.TensorVariable, variables.SymNodeVariable)

            ):

                self.track_object_existing(other_item, other_variable)



    def prune_dead_object_new(self, tx: "InstructionTranslatorBase") -> None:

                                                        

        visited: set[VariableTracker] = set()

        live_new_objects: set[VariableTracker] = set()



        def visit(var: VariableTracker) -> None:

            if var in visited:

                return

            visited.add(var)

                                                                

            if isinstance(var.mutation_type, AttributeMutationNew):

                live_new_objects.add(var)

                                                                           

                                                                          

                                                                                      

            if var in self.store_attr_mutations:

                VariableTracker.visit(

                    visit,              

                    self.store_attr_mutations[var],

                )



        def is_live(var: VariableTracker) -> bool:

            if isinstance(var.mutation_type, AttributeMutationNew):

                return var in live_new_objects

            return True



        pre_existing_vars = [

            var

            for var in self.id_to_variable.values()

            if not isinstance(var.mutation_type, AttributeMutationNew)

        ]



                                                                                    

                                                                                            

                                                                               

        init_live_vars = []

                                                                

        cur_tx: Optional[InstructionTranslatorBase] = tx

        while cur_tx is not None:

            init_live_vars.extend([cur_tx.stack, cur_tx.symbolic_locals])

            cur_tx = cur_tx.parent

        VariableTracker.visit(

            visit,

                                                   

            init_live_vars

            + [

                pre_existing_vars,

                tx.output.backward_state,

                self.tensor_hooks,

            ],

        )

                                                                          

                                                                               

                                                                  

        del visit



                                               

                                                                          

                                                                     

                                                                        

                                                



        self.id_to_variable = {

            k: v for k, v in self.id_to_variable.items() if is_live(v)

        }

        self.store_attr_mutations = {

            k: v for k, v in self.store_attr_mutations.items() if is_live(k)

        }



    def mutation(self, var: VariableTracker) -> None:

        if var in self.ignore_mutation_on_these_variables:

            return



        self.check_allowed_side_effect(var)

        if isinstance(var.mutation_type, ValueMutationExisting):

            var.mutation_type.is_modified = True

        if (

            var.source

            and isinstance(var, variables.ConstDictVariable)

            and not isinstance(var, variables.SetVariable)

        ):

            self._has_existing_dict_mutation = True



    def has_existing_dict_mutation(self) -> bool:

        return self._has_existing_dict_mutation



    def _get_modified_vars(self) -> list[VariableTracker]:

        return [var for var in self.id_to_variable.values() if self.is_modified(var)]



    def codegen_save_tempvars(self, cg: PyCodegen) -> None:

                                                                         

                                                           

         

                                                                          

                                                                             

                                                                            

        for var in self._get_modified_vars():

            if not isinstance(var.mutation_type, AttributeMutationNew):

                assert var.source is not None

                continue



            if isinstance(var, variables.CellVariable):

                                                                       

                                                                                

                                                                

                                                                            

                if var.local_name is None:

                    cg.add_push_null(

                        lambda: cg.load_import_from(utils.__name__, "make_cell")

                    )

                    cg.extend_output(create_call_function(0, False))

                    cg.add_cache(var)

                    var.source = LocalSource(cg.tempvars[var])                              

                elif var.source is None:

                    var.source = LocalCellSource(var.local_name)

            elif isinstance(var, variables.TensorVariable):

                                                                              

                                                                             

                                                                                

                                                                         

                           

                 

                                                                             

                                                                                

                                                                            

                                                                         

                                    

                if isinstance(

                    var, variables.torch_function.TensorWithTFOverrideVariable

                ):

                                                                                

                    cg(var, allow_cache=False)

                    cg.add_cache(var)

                                                                                

                                                                      

                    cg.clear_tos()

                    var.source = LocalSource(cg.tempvars[var])

            elif isinstance(var, variables.AutogradFunctionContextVariable):

                unimplemented_v2(

                    gb_type="AutogradFunctionContextVariable escaped Dynamo-traced region",

                    context="",

                    explanation="We cannot reconstruct a torch.autograd.Function's context object.",

                    hints=[],

                )

            else:

                                              

                                                   

                if isinstance(var, variables.UserDefinedObjectVariable):



                    def load_new_method() -> None:

                        assert var.base_cls_vt is not None

                        cg(var.base_cls_vt)                              

                        cg.extend_output([cg.create_load_attr("__new__")])



                    cg.add_push_null(load_new_method)

                else:

                    cg.add_push_null(

                        lambda: cg.load_import_from(utils.__name__, "object_new")

                    )

                assert var.mutation_type.cls_source is not None

                cg(var.mutation_type.cls_source)



                                                         

                for arg in var.init_args:                              

                    cg(arg)



                                         

                cg.extend_output(create_call_function(1 + len(var.init_args), False))                              



                cg.add_cache(var)

                var.source = LocalSource(cg.tempvars[var])



        for ctx, args in self.save_for_backward:

            cg(ctx.source)

            cg.load_method("save_for_backward")

            for arg in args:

                cg(arg)

            cg.extend_output(

                [

                    *create_call_method(len(args)),

                    create_instruction("POP_TOP"),

                ]

            )



    def register_hook(

        self,

        tensor: "variables.TensorVariable",

        hook: VariableTracker,

        handle: "variables.RemovableHandleVariable",

        name: str,

    ) -> None:

        assert isinstance(tensor, variables.TensorVariable)

        assert isinstance(hook, variables.VariableTracker)

        assert (

            isinstance(handle, variables.RemovableHandleVariable)

            and handle.is_mutable()

        )

        assert hasattr(torch.Tensor, name)

        idx = len(self.tensor_hooks.keys())

                                                                

        while idx in self.tensor_hooks:

            idx += 1

        self.tensor_hooks[idx] = (tensor, hook, handle, name)

        assert not handle.idx

        handle.idx = idx



    def remove_hook(self, idx: int) -> None:

        del self.tensor_hooks[idx]



    def codegen_hooks(self, cg: PyCodegen) -> None:

        for (

            tensor,

            hook,

            handle,

            name,

        ) in self.tensor_hooks.values():

                                             

             

                                                                                                                          

                                                                                                                          

             

                                                                                                        

                                                                                                                     

                                                                                                                                   

                                                                                                                

                                                                                                          

                                                

             

                                                                                                            

                                                                       

             

                                                                                                             

                                                                                                                    

                                                                                                                

                           

             

                                           

                                                                      

                                         

                                                                                                

                                        

                                                                                                      

                                                                                   

                                             

                                                                             

                                                           

                                                                                                               

                                                                                  

                                                                                                                                 

            assert tensor.source, "Hooks on non input tensors NYI - should not get here"



            def gen_fn() -> None:

                cg(tensor)

                cg.extend_output([cg.create_load_attr(name)])



            cg.add_push_null(gen_fn)

            cg(hook)

            cg.extend_output(create_call_function(1, False))



                                                                                               

                                                                                                      

            cg.add_cache(handle)



    def get_ca_final_callbacks_var(self) -> "variables.ListVariable":

        from .variables.base import ValueMutationNew



        if self.ca_final_callbacks_var is None:

            self.ca_final_callbacks_var = variables.ListVariable(

                [], mutation_type=ValueMutationNew()

            )



        return self.ca_final_callbacks_var



    def codegen_update_mutated(self, cg: PyCodegen) -> None:

        suffixes = []

        for var in self._get_modified_vars():

            if isinstance(var, variables.ListVariable):

                              

                cg(var, allow_cache=False)                            

                cg(var.source)                              

                cg.extend_output(

                    [

                        cg.create_load_const(None),

                        cg.create_load_const(None),

                        create_instruction("BUILD_SLICE", arg=2),

                    ]

                )

                suffixes.append([create_instruction("STORE_SUBSCR")])

            elif isinstance(var, variables.lists.DequeVariable):

                                                                             

                                                                                

                if not (

                    isinstance(var.maxlen, variables.ConstantVariable)

                    and var.maxlen.value is None

                ):

                    unimplemented_v2(

                        gb_type="Side effect on existing deque with limited maxlen",

                        context="",

                        explanation="This is not supported.",

                        hints=[

                            "Don't use a deque with `maxlen` specified.",

                        ],

                    )



                                                 

                cg(var.source)

                cg.load_method("extend")

                cg(var, allow_cache=False)                            

                suffixes.append(

                    [

                        *create_call_method(1),

                        create_instruction("POP_TOP"),

                    ]

                )



                                              

                cg(var.source)

                cg.load_method("clear")

                suffixes.append(

                    [

                        *create_call_method(0),

                        create_instruction("POP_TOP"),

                    ]

                )



            elif isinstance(var, variables.ConstDictVariable):

                                              

                                                            

                                                         

                                                                                

                                                   

                                                                   

                                                                                 



                if var.has_new_items():

                    cg(var.source)                              

                    cg.load_method("update")

                    cg(var, allow_cache=False)                            



                    if var.should_reconstruct_all:

                        cg(var.source)                              

                        cg.load_method("clear")



                    suffixes.append(

                        [

                            *create_call_method(1),          

                            create_instruction("POP_TOP"),

                        ]

                    )



                    if var.should_reconstruct_all:

                                                                               

                                                   

                        suffixes.append(

                            [

                                *create_call_method(0),         

                                create_instruction("POP_TOP"),

                            ]

                        )



            elif isinstance(

                var, variables.torch_function.TorchFunctionModeStackVariable

            ):

                                                                   

                cg.add_push_null(

                    lambda: cg.load_import_from(

                        utils.__name__, "get_torch_function_mode_stack"

                    )

                )

                cg.call_function(0, False)

                name = variables.torch_function.get_prev_stack_var_name()

                cg.code_options["co_varnames"] += (name,)

                cg.append_output(create_instruction("STORE_FAST", argval=name))

                cg.add_push_null(

                    lambda: cg.load_import_from(

                        utils.__name__, "set_torch_function_mode_stack"

                    )

                )



                cg.foreach(var.symbolic_stack)

                cg.append_output(

                    create_instruction("BUILD_LIST", arg=len(var.symbolic_stack))

                )

                cg.call_function(1, False)

                cg.append_output(create_instruction("POP_TOP"))



            elif isinstance(var, variables.CellVariable) and var.local_name is not None:

                                                             

                                                                         

                if var in self.store_attr_mutations:

                    contents_var = self.load_cell(var)

                    cg(contents_var)

                    suffixes.append([cg.create_store_deref(var.local_name)])



            elif self.is_attribute_mutation(var):

                if isinstance(

                    var, variables.UserDefinedDictVariable

                ) and self.is_modified(var._dict_vt):

                                                                          

                                                      

                    varname_map = {}

                    for name in _manual_dict_setitem.__code__.co_varnames:

                        varname_map[name] = cg.tx.output.new_var()



                    try:

                        mro_index = type(var.value).__mro__.index(

                            collections.OrderedDict

                        )

                    except ValueError:

                        mro_index = type(var.value).__mro__.index(dict)



                    cg.extend_output(

                        [

                            create_instruction("LOAD_CONST", argval=mro_index),

                            create_instruction(

                                "STORE_FAST", argval=varname_map["mro_index"]

                            ),

                        ]

                    )



                    cg(var.source)                              

                    cg.extend_output(

                        [

                            create_instruction(

                                "STORE_FAST", argval=varname_map["dict_to"]

                            )

                        ]

                    )



                    cg(var._dict_vt, allow_cache=False)                            

                    cg.extend_output(

                        [

                            create_instruction(

                                "STORE_FAST", argval=varname_map["dict_from"]

                            )

                        ]

                    )



                    dict_update_insts = bytecode_from_template(

                        _manual_dict_setitem, varname_map=varname_map

                    )



                    suffixes.append(

                        [

                            *dict_update_insts,

                            create_instruction("POP_TOP"),

                        ]

                    )

                elif isinstance(

                    var, variables.UserDefinedListVariable

                ) and self.is_modified(var._list_vt):

                                                                         

                                                                              

                    varname_map = {}

                    for name in _manual_list_update.__code__.co_varnames:

                        varname_map[name] = cg.tx.output.new_var()



                    cg(var.source)                              

                    cg.extend_output(

                        [

                            create_instruction(

                                "STORE_FAST", argval=varname_map["list_to"]

                            )

                        ]

                    )



                    cg(var._list_vt, allow_cache=False)                            

                    cg.extend_output(

                        [

                            create_instruction(

                                "STORE_FAST", argval=varname_map["list_from"]

                            )

                        ]

                    )



                    list_update_insts = bytecode_from_template(

                        _manual_list_update, varname_map=varname_map

                    )



                    suffixes.append(

                        [

                            *list_update_insts,

                            create_instruction("POP_TOP"),

                        ]

                    )



                                                                    

                                                                              

                                      

                 

                                                                           

                                                                          

                                         

                 

                                                                           

                                                                             

                                                                              

                                                                                

                                                                                

                                                                               

                                                                              

                                   

                for name, value in reversed(

                    self.store_attr_mutations.get(var, {}).items()

                ):

                    if isinstance(var, variables.NewGlobalVariable):

                        cg.tx.output.update_co_names(name)

                        cg(value)

                        assert isinstance(var.source, GlobalSource)                              

                        suffixes.append(

                            [create_instruction("STORE_GLOBAL", argval=name)]

                        )

                    elif isinstance(value, variables.DeletedVariable):

                        if isinstance(

                            var.mutation_type, AttributeMutationExisting

                        ) and hasattr(getattr(var, "value", None), name):

                            cg.tx.output.update_co_names(name)

                            cg(var.source)

                            suffixes.append(

                                [create_instruction("DELETE_ATTR", argval=name)]

                            )

                    elif isinstance(

                        var, variables.UserDefinedObjectVariable

                    ) and var.should_skip_descriptor_setter(name):

                        cg.add_push_null(

                            lambda: cg.load_import_from(

                                utils.__name__, "object_setattr_ignore_descriptor"

                            )

                        )

                        cg(var.source)                              

                        cg(variables.ConstantVariable(name))

                        cg(value)

                        suffixes.append(

                            [

                                *create_call_function(3, False),

                                create_instruction("POP_TOP"),

                            ]

                        )

                    elif (

                        isinstance(var, variables.UserDefinedObjectVariable)

                        and var.needs_slow_setattr()

                    ):

                                                                                                    

                        cg.load_import_from("builtins", "object")

                        cg.load_method("__setattr__")

                        cg(var.source)                              

                        cg(variables.ConstantVariable(name))

                        cg(value)

                        suffixes.append(

                            [*create_call_method(3), create_instruction("POP_TOP")]

                        )

                    else:

                        cg.tx.output.update_co_names(name)

                        cg(value)

                        cg(var)

                        suffixes.append([create_instruction("STORE_ATTR", argval=name)])

            elif isinstance(var, variables.ListIteratorVariable):

                for _ in range(var.index):

                    cg.add_push_null(

                        lambda: cg.load_import_from(utils.__name__, "iter_next")

                    )

                    cg(var.source)                              

                    cg.call_function(1, False)

                    cg.pop_top()

            elif isinstance(var, variables.RandomVariable):

                                               

                def gen_fn() -> None:

                    cg(var.source)                              

                    cg.load_attr("setstate")



                cg.add_push_null(gen_fn)

                cg(var.wrap_state(var.random.getstate()))



                suffixes.append(

                    [

                        *create_call_function(1, False),            

                        create_instruction("POP_TOP"),

                    ]

                )

            else:

                raise AssertionError(type(var))



                                                                            

        for suffix in reversed(suffixes):

            cg.extend_output(suffix)



    def is_empty(self) -> bool:

        return not (

            any(map(self.is_modified, self.id_to_variable.values()))

            or self.tensor_hooks

            or self.save_for_backward

            or self.tensor_hooks

        )



    def clear(self) -> None:

        self.keepalive.clear()

        self.id_to_variable.clear()





@contextlib.contextmanager

def allow_side_effects_under_checkpoint(

    tx: "InstructionTranslatorBase",

) -> Generator[None, None, None]:

    assert tx.output.current_tracer.under_activation_checkpoint

    orig_val = tx.output.current_tracer.allow_side_effects_under_checkpoint

    try:

        tx.output.current_tracer.allow_side_effects_under_checkpoint = True

        yield

    finally:

        tx.output.current_tracer.allow_side_effects_under_checkpoint = orig_val





@contextlib.contextmanager

def allow_externally_visible_side_effects_in_subtracer(

    tx: "InstructionTranslatorBase",

) -> Generator[None, None, None]:

    orig_val = tx.output.current_tracer.unsafe_allow_externally_visible_side_effects

    try:

        tx.output.current_tracer.unsafe_allow_externally_visible_side_effects = True

        yield

    finally:

        tx.output.current_tracer.unsafe_allow_externally_visible_side_effects = orig_val





@contextlib.contextmanager

def disallow_side_effects_in_generator(

    tx: "InstructionTranslatorBase",

) -> Generator[None, None, None]:

    orig_val = tx.output.current_tracer.is_reconstructing_generator

    try:

        tx.output.current_tracer.is_reconstructing_generator = True

        yield

    finally:

        tx.output.current_tracer.is_reconstructing_generator = orig_val

