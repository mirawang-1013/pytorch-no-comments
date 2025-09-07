                          

import itertools

import logging

import operator

import os

from collections import defaultdict

from collections.abc import Sequence

from typing import Any, Callable, Optional, Union

from typing_extensions import TypeAlias



import torch

from torch._dynamo.utils import counters

from torch.fx.experimental.symbolic_shapes import free_symbols, guard_or_false

from torch.utils._ordered_set import OrderedSet



from ..pattern_matcher import (

    Arg,

    CallFunction,

    CallFunctionVarArgs,

    CallMethodVarArgs,

    FailedMatch,

    get_arg_value,

    Ignored,

    KeywordArg,

    ListOf,

    Match,

    MatchContext,

    MULTIPLE,

    PatternExpr,

    PatternMatcherPass,

    register_graph_pattern,

    RepeatedExpr,

)

from .group_batch_fusion import is_node_meta_valid, POST_GRAD_FUSIONS, PRE_GRAD_FUSIONS





log = logging.getLogger(__name__)



_Arguments: TypeAlias = tuple[torch.fx.node.Argument, ...]

_TransformParam: TypeAlias = tuple[

    Optional[_Arguments],

    Optional[_Arguments],

    Optional[_Arguments],

    Optional[_Arguments],

]

_Range: TypeAlias = tuple[int, int]





PRE_GRAD_PATTERNS: dict[str, PatternMatcherPass] = {}

POST_GRAD_PATTERNS: dict[str, PatternMatcherPass] = {}



pre_grad_pass_names = [

    "normalization_pass",

    "remove_split_with_size_one_pass",

    "merge_getitem_cat_pass",

    "merge_stack_tahn_unbind_pass",

    "merge_splits_pass",

    "mutate_cat_pass",

    "split_cat_pass",

    "unbind_stack_pass",

    "split_cat_to_slices_pass",

    "unbind_cat_to_view_pass",

    "split_stack_to_cats_pass",

    "unbind_stack_to_slices_pass",

    "move_reshape_out_of_split_stack_pass",

    "einsum_to_pointwise_pass",

]



post_grad_pass_names = [

    "normalization_aten_pass",

    "decompose_mm_pass",

    "unbind_stack_aten_pass",

    "shape_padding_multiplier",

    "pad_aten_mm_pass",

    "split_cat_aten_pass",

    "select_cat_aten_pass",

    "move_view_after_cat_aten_pass",

]



backend = os.environ.get("TORCHINDUCTOR_PATTERN_MATCH_BACKEND", "inductor")



for pass_name in pre_grad_pass_names:

                                                    

                                     

    if pass_name in PRE_GRAD_FUSIONS:

        continue

    PRE_GRAD_PATTERNS[pass_name] = PatternMatcherPass(

        pass_name=pass_name,

    )



for pass_name in post_grad_pass_names:

                                                    

                                     

    if pass_name in POST_GRAD_FUSIONS:

        continue

    POST_GRAD_PATTERNS[pass_name] = PatternMatcherPass(

        pass_name=pass_name,

    )





def construct_pattern_matcher_pass(pass_name: str):

    

    if pass_name in PRE_GRAD_PATTERNS:

        return PRE_GRAD_PATTERNS[pass_name]

    else:

        return POST_GRAD_PATTERNS[pass_name]





def _get_split_args_default(split_node):

    input_kwarg = "tensor"

    split_size_kwarg = "split_size_or_sections"

    dim_kwarg = "dim"

    default_dim_value = 0

    if split_node.op == "call_method":

        split_size_kwarg = "split_size"

    return (

        get_arg_value(split_node, 0, input_kwarg),

        get_arg_value(split_node, 1, split_size_kwarg),

        get_arg_value(split_node, 2, dim_kwarg) or default_dim_value,

    )





def _get_dim(node: Any):

    assert isinstance(node, torch.fx.Node)

    if "dim" in node.kwargs:

        assert isinstance(node.kwargs["dim"], int)

        return node.kwargs["dim"]

    if node.target == torch.unbind:

        if len(node.args) == 2:

            assert isinstance(node.args[-1], int)

            return node.args[-1]

        return 0                     

    if node.target == torch.split:

        if len(node.args) == 3:

            assert isinstance(node.args[-1], int)

            return node.args[-1]

        return 0                     

    raise AssertionError(

        f"Can't extract `dim` from {node.target} {node.args} {node.kwargs}"

    )





            

                                                     

                        

                    

                                  

                   

                                                              

                   

                                   

                  

                               

            



                                                   

                         

                     

                                     

                    

                               

           





def normalize_split_base(

    match: Match,

    _get_split_args: Callable[

        [torch.fx.Node], tuple[Optional[torch.fx.Node], Optional[Any], Optional[int]]

    ],

):

    

    split_node = match.nodes[0]

    graph = match.graph

    split_input, split_size, split_dim = _get_split_args(split_node)

    if split_input is None or split_dim is None or split_size is None:

        log.debug("couldn't find split args")

        return

    if not is_node_meta_valid(split_node):

        log.debug("example value absent for node: %s", split_node)

        return

    assert isinstance(split_node.meta["example_value"], (list, tuple))

    split_sections = [t.size()[split_dim] for t in split_node.meta["example_value"]]



    if any(isinstance(section, torch.SymInt) for section in split_sections):

                                                                                                   

        return

    if split_dim < 0:                       

        split_dim += split_input.meta["example_value"].dim()



    new_args = (split_input, split_sections)

    new_kwargs = {"dim": split_dim}

    if (

        split_node.args == new_args

        and split_node.kwargs == new_kwargs

        and split_node.op == "call_function"

    ):

        return



    with graph.inserting_after(split_node):

        new_split_node = graph.call_function(

            torch.split,

            args=new_args,

            kwargs=new_kwargs,                          

        )

    split_node.replace_all_uses_with(new_split_node)

    new_split_node.meta.update(split_node.meta)

    graph.erase_node(split_node)

    counters[backend]["normalization_pass"] += 1





@register_graph_pattern(

    CallFunctionVarArgs(torch.split, users=MULTIPLE),

    pass_dict=construct_pattern_matcher_pass("normalization_pass"),

)

@register_graph_pattern(

    CallMethodVarArgs("split", users=MULTIPLE),

    pass_dict=construct_pattern_matcher_pass("normalization_pass"),

)

def normalize_split_default(match: Match, *args, **kwargs):

    return normalize_split_base(match, _get_split_args_default)





@register_graph_pattern(

    CallFunctionVarArgs(torch.split, users=MULTIPLE),

    pass_dict=construct_pattern_matcher_pass("remove_split_with_size_one_pass"),

)

@register_graph_pattern(

    CallMethodVarArgs("split", users=MULTIPLE),

    pass_dict=construct_pattern_matcher_pass("remove_split_with_size_one_pass"),

)

def remove_split_with_size_one(match: Match, *args, **kwargs):

    graph = match.graph

    split_node = match.nodes[0]

    split_input, split_size, split_dim = _get_split_args_default(split_node)

    if split_input is None or split_dim is None or split_size is None:

        log.debug("couldn't find split args")

        return

    if not is_node_meta_valid(split_node):

        log.debug("example value absent for node: %s", split_node)

        return

    assert isinstance(split_node.meta["example_value"], (list, tuple))

    split_sections = [t.size()[split_dim] for t in split_node.meta["example_value"]]



    if any(isinstance(section, torch.SymInt) for section in split_sections):

                                                                                                   

        return

                                                             

                                                                                           

                                                                         

    if len(split_sections) == 1 and len(split_node.users.keys()) > 0:

                                                   

        next_users = find_next_users(split_node)

        user = next(iter(split_node.users.keys()))

                                                                   

        for next_user in next_users:

            next_user.replace_input_with(user, split_input)

                                            

        graph.erase_node(user)

        graph.erase_node(split_node)

        counters[backend]["remove_split_with_size_one_pass"] += 1





@register_graph_pattern(

    CallFunctionVarArgs(torch.unbind, users=MULTIPLE),

    pass_dict=construct_pattern_matcher_pass("normalization_pass"),

)

@register_graph_pattern(

    CallMethodVarArgs("unbind", users=MULTIPLE),

    pass_dict=construct_pattern_matcher_pass("normalization_pass"),

)

def normalize_unbind_default(match: Match, *args, **kwargs):

    node = match.nodes[0]

    graph = match.graph

    input = get_arg_value(node, 0, "input")

    dim = get_arg_value(node, 1, "dim")

    if dim is None:

        axis = node.kwargs.get("axis")

        if axis is not None:

            dim = axis

        else:

            dim = 0

    if input is None:

        log.debug("couldn't find unbind args")

        return

    if not is_node_meta_valid(input):

        log.debug("example value absent for node: %s", input)

        return

    ndim = input.meta["example_value"].ndim

    if dim < 0:                        

        dim += ndim

    with graph.inserting_after(node):

        new_node = graph.call_function(

            torch.unbind,

            args=(input,),

            kwargs={"dim": dim},

        )

    node.replace_all_uses_with(new_node)

    new_node.meta.update(node.meta)

    graph.erase_node(node)

    counters[backend]["normalization_pass"] += 1





@register_graph_pattern(

    CallFunctionVarArgs([torch.cat, torch.concat], users=MULTIPLE),

    pass_dict=construct_pattern_matcher_pass("normalization_pass"),

)

def normalize_cat_default(match: Match, *args, **kwargs):

    cat_node = match.nodes[0]

    graph = match.graph

    tensors = get_arg_value(cat_node, 0, "tensors")

    cat_dim = get_arg_value(cat_node, 1, "dim")

    if cat_dim is None:

        cat_axis = cat_node.kwargs.get("axis")

        if cat_axis is not None:

            cat_dim = cat_axis

        else:

            cat_dim = 0

    if tensors is None or cat_dim is None:

        log.debug("couldn't find cat args")

        return

    assert isinstance(tensors, (list, tuple))

    for tensor in itertools.chain([cat_node], tensors):

        if not is_node_meta_valid(tensor):

            log.debug("example value absent for node: %s", tensor)

            return



    ndim = cat_node.meta["example_value"].dim()



    def is_empty_tensor(x):

                                                                            

        x_shape = x.meta["example_value"].shape

        return len(x_shape) == 1 and guard_or_false(x_shape[0] == 0)



    assert all(

        ndim == x.meta["example_value"].dim() or is_empty_tensor(x) for x in tensors

    )



    if cat_dim < 0:                     

        cat_dim += ndim



    new_args = (tensors,)

    new_kwargs = {"dim": cat_dim}

    if (

        cat_node.args == new_args

        and cat_node.kwargs == new_kwargs

        and cat_node.op == "call_function"

        and cat_node.target == torch.cat

    ):

        return



    with graph.inserting_after(cat_node):

        new_cat_node = graph.call_function(

            torch.cat,

            args=new_args,

            kwargs=new_kwargs,

        )

    cat_node.replace_all_uses_with(new_cat_node)

    new_cat_node.meta.update(cat_node.meta)

    graph.erase_node(cat_node)

    counters[backend]["normalization_pass"] += 1





@register_graph_pattern(

    CallFunctionVarArgs(torch.stack, users=MULTIPLE),

    pass_dict=construct_pattern_matcher_pass("normalization_pass"),

)

def normalize_stack_default(match: Match, *args, **kwargs):

    node = match.nodes[0]

    graph = match.graph

    tensors = get_arg_value(node, 0, "tensors")

    dim = get_arg_value(node, 1, "dim") or 0

    if tensors is None or dim is None:

        log.debug("couldn't find stack args")

        return

    assert isinstance(tensors, (list, tuple))



                                                                  

    for tensor in itertools.chain([node], tensors):

        if not is_node_meta_valid(tensor):

            log.debug("example value absent for node: %s", tensor)

            return



    ndim = node.meta["example_value"].dim()

    if dim < 0:                 

        dim += ndim



    with graph.inserting_after(node):

        new_node = graph.call_function(

            node.target,                          

            args=(tensors,),

            kwargs={"dim": dim},

        )

    node.replace_all_uses_with(new_node)

    new_node.meta.update(node.meta)

    graph.erase_node(node)

    counters[backend]["normalization_pass"] += 1





def find_next_users(split_node: torch.fx.Node) -> list[torch.fx.Node]:

    next_users = []

    for getitem_node in split_node.users.keys():

        for getitem_user in getitem_node.users.keys():

            if getitem_user not in next_users:

                next_users.append(getitem_user)

    return next_users





@register_graph_pattern(

    CallMethodVarArgs("squeeze", users=MULTIPLE),

    pass_dict=construct_pattern_matcher_pass("normalization_pass"),

)

def normalize_squeeze_default(match: Match, *args, **kwargs):

    squeeze_node = match.nodes[0]

    squeeze_input = get_arg_value(squeeze_node, 0)



    if "dim" in squeeze_node.kwargs:

        assert len(squeeze_node.args) == 1

        dim = squeeze_node.kwargs["dim"]

    elif len(squeeze_node.args) == 1:

                         

        dim = None

    elif len(squeeze_node.args) == 2:

                                       

                                         

        dim = squeeze_node.args[1]

    else:

                                                               

        dim = squeeze_node.args[1:]



    if isinstance(dim, Sequence) and len(dim) == 1:

        dim = dim[0]



    with match.graph.inserting_after(squeeze_node):

        if dim is None:

            new_squeeze_node = match.graph.call_function(

                torch.squeeze, args=(squeeze_input,)

            )

        else:

            new_squeeze_node = match.graph.call_function(

                torch.squeeze, args=(squeeze_input,), kwargs={"dim": dim}

            )

    squeeze_node.replace_all_uses_with(new_squeeze_node)

    new_squeeze_node.meta.update(squeeze_node.meta)

    match.graph.erase_node(squeeze_node)





@register_graph_pattern(

    CallMethodVarArgs("reshape", users=MULTIPLE),

    pass_dict=construct_pattern_matcher_pass("normalization_pass"),

)

def normalize_reshape_default(match: Match, *args, **kwargs):

    reshape_node = match.nodes[0]

    if not is_node_meta_valid(reshape_node):

        log.debug("example value absent for node: %s", reshape_node)

        return

    reshape_input = get_arg_value(reshape_node, 0)



    if free_symbols(reshape_node.meta["example_value"].shape):

        log.debug("dynamic shape not supported: %s", reshape_node)

        return



    with match.graph.inserting_after(reshape_node):

        new_reshape_node = match.graph.call_function(

            torch.reshape,

            args=(reshape_input, tuple(reshape_node.meta["example_value"].shape)),

        )

    reshape_node.replace_all_uses_with(new_reshape_node)

    new_reshape_node.meta.update(reshape_node.meta)

    match.graph.erase_node(reshape_node)





@register_graph_pattern(

    CallMethodVarArgs("clamp", users=MULTIPLE),

    pass_dict=construct_pattern_matcher_pass("normalization_pass"),

)

@register_graph_pattern(

    CallFunctionVarArgs(torch.clamp, users=MULTIPLE),

    pass_dict=construct_pattern_matcher_pass("normalization_pass"),

)

def normalize_clamp_default(match: Match, *args, **kwargs):

    clamp_node = match.nodes[0]

    if not is_node_meta_valid(clamp_node):

        log.debug("example value absent for node: %s", clamp_node)

        return



    if free_symbols(clamp_node.meta["example_value"].shape):

        log.debug("dynamic shape not supported: %s", clamp_node)

        return

    if len(clamp_node.args) > 1:

        args = (get_arg_value(clamp_node, 0),)

        kwargs = {

            "min": get_arg_value(clamp_node, 1, kwarg_name="min"),

            "max": get_arg_value(clamp_node, 2, kwarg_name="max"),

        }

    else:

        args = clamp_node.args

        kwargs = clamp_node.kwargs

    with match.graph.inserting_after(clamp_node):

        new_clamp_node = match.graph.call_function(

            torch.clamp,

            args=args,

            kwargs=kwargs,

        )

    clamp_node.replace_all_uses_with(new_clamp_node)

    new_clamp_node.meta.update(clamp_node.meta)

    match.graph.erase_node(clamp_node)





@register_graph_pattern(

    CallMethodVarArgs("detach", users=MULTIPLE),

    pass_dict=construct_pattern_matcher_pass("normalization_pass"),

)

def normalize_detach_default(match: Match, *args, **kwargs):

    detach_node = match.nodes[0]

    if not is_node_meta_valid(detach_node):

        log.debug("example value absent for node: %s", detach_node)

        return



    if free_symbols(detach_node.meta["example_value"].shape):

        log.debug("dynamic shape not supported: %s", detach_node)

        return



    with match.graph.inserting_after(detach_node):

        new_detach_node = match.graph.call_function(

            torch.detach,

            args=detach_node.args,

        )

    detach_node.replace_all_uses_with(new_detach_node)

    new_detach_node.meta.update(detach_node.meta)

    match.graph.erase_node(detach_node)





class TorchSplit(CallFunction):

    



    def __init__(self, arg, sizes, func=torch.split) -> None:

                                                                 

        super().__init__(func, arg, sizes, _users=MULTIPLE, dim=KeywordArg("dim"))



    def _match(self, node: torch.fx.Node, ctx: MatchContext):

        m = super()._match(node, ctx)

        if not m:

            return m

        split_sections = node.args[1]

        if not isinstance(split_sections, (list, tuple)):

            return FailedMatch("split not normalized")

                                             

        seen_idxs = OrderedSet[int]()

        for user in node.users:

            if not CallFunction(operator.getitem, Arg(), Arg()).match(user):

                                                                                         

                return FailedMatch(f"user of split not a getitem: {user}")

            if not isinstance(user.args[1], int):

                return FailedMatch("only integer getitems are handled")

            if user.args[1] in seen_idxs:

                return FailedMatch(f"duplicate getitem {user.args[1]}")

            if user.args[-1] < 0:                          

                                                                                        

                return FailedMatch("negative index")

            seen_idxs.add(user.args[1])

        return m





@register_graph_pattern(

    TorchSplit(

        CallFunction(

            operator.getitem,

            TorchSplit(

                KeywordArg("first_split_input"),

                KeywordArg("first_split_sections"),

            ),

            Ignored(),

        ),

        KeywordArg("next_split_sections"),

    ),

    pass_dict=construct_pattern_matcher_pass("merge_splits_pass"),

)

def merge_splits(

    match: Match,

    first_split_input: torch.fx.Node,

    first_split_sections: list[int],

    next_split_sections: list[int],

                                                                                            

    dim: int,

):

    node = match.output_node()

                                                 

                                                   

    if len(node.users.keys()) == 0:

        return

    graph = match.graph

    first_split = node.args[0].args[0]                            

    next_split_index = node.args[0].args[1]                            



    new_split_sections = list(first_split_sections)

    new_split_sections[next_split_index : next_split_index + 1] = next_split_sections                                



    first_split_dim = _get_dim(first_split)



    to_remove = []



    with graph.inserting_before(first_split):                          

                                

        new_split = graph.call_function(

            torch.split,

            args=(first_split_input, new_split_sections),

            kwargs={"dim": first_split_dim},

        )

        if is_node_meta_valid(first_split_input):

            new_split.meta["example_value"] = torch.split(

                first_split_input.meta["example_value"],

                new_split_sections,

                dim=first_split_dim,

            )

        first_split_num_to_user = {

            user.args[1]: user

            for user in first_split.users.keys()                            

        }



        new_split_num = 0

        for split_num in range(len(first_split_sections)):

            if split_num not in first_split_num_to_user:

                new_split_num += 1

                continue

            old_getitem = first_split_num_to_user[split_num]

            if split_num != next_split_index:

                old_getitem.update_arg(0, new_split)

                old_getitem.update_arg(1, new_split_num)

                new_split_num += 1

            else:

                next_split_num_to_user = {

                    user.args[1]: user for user in node.users.keys()

                }

                                                                                

                for next_split_num in range(len(next_split_sections)):

                    with graph.inserting_after(new_split):

                        new_getitem = graph.call_function(

                            operator.getitem, args=(new_split, new_split_num)

                        )

                    new_split_num += 1

                    if next_split_num not in next_split_num_to_user:

                        continue

                    next_getitem = next_split_num_to_user[next_split_num]

                    new_getitem.meta.update(next_getitem.meta)

                    next_getitem.replace_all_uses_with(new_getitem)

                    to_remove.append(next_getitem)

                to_remove.append(node)

                to_remove.append(old_getitem)



        to_remove.append(first_split)                          

    for node in to_remove:

        graph.erase_node(node)



    counters[backend]["merge_splits_pass"] += 1





class SplitCatSimplifier:

    



    def simplify(

        self,

        graph: torch.fx.Graph,

        split_node: torch.fx.Node,

        split_sections: list[int],

    ):

                                                            

        next_users = find_next_users(split_node)

                                                                                                              

                                                                                         

        user_inputs_list = self.get_user_input_list(split_node, next_users)

                                                                                                                        

                                                                          

        simplified_split_ranges = self.get_simplified_split_ranges(

            split_sections, next_users, user_inputs_list

        )

        if not simplified_split_ranges:                               

            return

        transform_params_list = self.get_transform_params(

            split_node, next_users, user_inputs_list

        )

        if not transform_params_list:

            return



                                  

        user_inputs_list_new = self.replace_split(

            graph, split_node, split_sections, user_inputs_list, simplified_split_ranges

        )

        self.replace_cat(

            graph,

            split_node,

            next_users,

            user_inputs_list_new,

            transform_params_list,                          

        )

        self.erase_old_nodes(graph, split_node, next_users)                          

        counters[backend]["unbind_stack_pass"] += 1



    def get_user_input_list(

        self, split_node: torch.fx.Node, next_users: list[torch.fx.Node]

    ) -> list[list[Union[torch.fx.Node, _Range]]]:

        

        user_inputs_list: list[list[Union[torch.fx.Node, _Range]]] = []

        for user in next_users:

            if user.target in (torch.cat, torch.stack):

                user_inputs_list.append(self.get_merged_user_inputs(split_node, user))

            else:

                user_inputs_list.append(self.get_non_cat_node_input(split_node, user))                          

        return user_inputs_list



    def get_merged_user_inputs(

        self, split_node: torch.fx.Node, cat_node: torch.fx.Node

    ) -> list[Union[torch.fx.Node, _Range]]:

        user_inputs = get_arg_value(cat_node, 0, "tensors")

        simplified_user_inputs = []

        split_users = OrderedSet(split_node.users.keys())

        for user_input in user_inputs:

            if user_input not in split_users:

                simplified_user_inputs.append(user_input)

            else:

                                                    

                simplified_user_inputs.append(user_input.args[1])

        return self.merge_consecutive_inputs(simplified_user_inputs)



    def get_non_cat_node_input(

        self, split_node: torch.fx.Node, node: torch.fx.Node

    ) -> list[_Range]:

        

        node_input = []

        split_users = OrderedSet(split_node.users.keys())

        for node_arg in node.all_input_nodes:

            if node_arg in split_users:

                getitem_num = get_arg_value(node_arg, 1)

                node_input.append((getitem_num, getitem_num))

        return node_input



    def merge_consecutive_inputs(

        self, inputs: list[Union[torch.fx.Node, int]]

    ) -> list[Union[torch.fx.Node, _Range]]:

        

        merged_ranges = []

        cur_range = None

        for input_ in inputs:

            if isinstance(input_, int):

                if not cur_range:

                    cur_range = [input_, input_]

                elif input_ == cur_range[1] + 1:

                    cur_range[1] += 1

                else:

                    merged_ranges.append(tuple(cur_range))

                    cur_range = [input_, input_]

            else:

                if cur_range:

                    merged_ranges.append(tuple(cur_range))

                    cur_range = None

                merged_ranges.append(input_)                          

        if cur_range:

            merged_ranges.append(tuple(cur_range))

        return merged_ranges                              



    def get_simplified_split_ranges(

        self,

        split_sections,

        next_users,

        user_inputs_list: list[list[Union[torch.fx.Node, _Range]]],

    ) -> Optional[list[_Range]]:

        ranges = OrderedSet[Any]()

        for user_inputs in user_inputs_list:

            ranges.update(u for u in user_inputs if isinstance(u, tuple))



        cumulative_sizes = [0] + torch.cumsum(torch.tensor(split_sections), 0).tolist()

        split_ranges = sorted(

            [(cumulative_sizes[r[0]], cumulative_sizes[r[1] + 1]) for r in ranges]

        )



        if not self.has_non_overlapping_ranges(

            split_ranges,

        ):                                       

                                                     

            return None

        split_ranges = self.fill_gaps(split_ranges, 0, cumulative_sizes[-1])

        if len(split_sections) == len(split_ranges):                               

            return None

        counters[backend]["scmerge_split_sections_removed"] = len(split_sections) - len(

            split_ranges

        )

        return split_ranges



    def has_non_overlapping_ranges(self, ranges: list[_Range]) -> bool:

        for range_, next_range in zip(ranges, ranges[1:]):

            if range_[1] > next_range[0]:

                return False

        return True



    def fill_gaps(self, ranges: list[_Range], min_: int, max_: int) -> list[_Range]:

        cur = min_

        filled_ranges = []

        for a, b in ranges:

            if cur < a:

                filled_ranges.append((cur, a))

            filled_ranges.append((a, b))

            cur = b

        if filled_ranges[-1][1] < max_:

            filled_ranges.append((filled_ranges[-1][1], max_))

        return filled_ranges



    def get_transform_params(

        self,

        split_node: torch.fx.Node,

        next_users: list[torch.fx.Node],

        user_inputs_list: list[list[Union[torch.fx.Node, _Range]]],

    ) -> Optional[list[list[_TransformParam]]]:

        

        split_dim = _get_dim(split_node)

        split_sections = split_node.args[1]

        transform_params_list: list[list[_TransformParam]] = []



        for user_node, user_inputs in zip(next_users, user_inputs_list):

            if user_node.target not in (torch.cat, torch.stack):

                transform_params_list.append([])

                continue



            cat_dim = get_arg_value(user_node, 1, "dim")

            transform_params: list[_TransformParam] = []

            for user_input in user_inputs:

                if split_dim == cat_dim and user_node.target == torch.cat:

                                         

                    transform_params.append((None, None, None, None))

                elif isinstance(user_input, tuple):                          

                                        

                    subset_split_sections = split_sections[                       

                        user_input[0] : user_input[1]

                        + 1                       

                    ]

                                                  

                    if len(OrderedSet(subset_split_sections)) != 1:                          

                        return None



                    num_splits = len(subset_split_sections)                          

                    unflatten_params = (split_dim, (num_splits, -1))

                    movedim_params = (

                        (split_dim, cat_dim) if split_dim != cat_dim else None

                    )

                    transform_params.append(

                        (unflatten_params, movedim_params, None, None)

                    )

                elif (

                    user_node.target == torch.stack or split_dim != cat_dim

                ):                                                        

                    transform_params.append((None, None, (cat_dim,), None))

                else:                    

                    transform_params.append((None, None, None, None))

            transform_params_list.append(transform_params)

        return transform_params_list



    def replace_split(

        self,

        graph: torch.fx.Graph,

        split_node: torch.fx.Node,

        split_sections: list[int],

        user_inputs_list: list[list[Union[torch.fx.Node, _Range]]],

        split_ranges: list[_Range],

    ) -> list[list[torch.fx.Node]]:

        

        split_input = split_node.args[0]

        split_dim = _get_dim(split_node)

        if len(split_ranges) == 1:                                              

            split_items = [split_input]

        else:

            with graph.inserting_after(split_node):

                new_split = graph.call_function(

                    torch.split,

                    args=(

                        split_input,

                        [r[1] - r[0] for r in split_ranges],

                    ),

                    kwargs={"dim": split_dim},

                )

                if is_node_meta_valid(split_input):                                      

                    new_split.meta["example_value"] = torch.split(

                        split_input.meta["example_value"],                            

                        [r[1] - r[0] for r in split_ranges],

                        dim=split_dim,

                    )

                counters[backend]["scmerge_split_added"] += 1

            split_items = []

            with graph.inserting_after(new_split):

                for i in range(len(split_ranges)):

                    getitem = graph.call_function(operator.getitem, args=(new_split, i))

                    if is_node_meta_valid(new_split):

                        getitem.meta["example_value"] = new_split.meta["example_value"][

                            i

                        ]

                        split_items.append(getitem)

                                                         

        cumulative_sizes = [0] + torch.cumsum(torch.tensor(split_sections), 0).tolist()

        new_user_inputs_list = []

        for user_inputs in user_inputs_list:

            new_user_inputs = []

            for user_input in user_inputs:

                if isinstance(user_input, tuple):

                                                                           

                    new_user_inputs.append(

                        split_items[

                            split_ranges.index(

                                (

                                    cumulative_sizes[user_input[0]],

                                    cumulative_sizes[user_input[1] + 1],

                                )

                            )

                        ]

                    )

                else:

                    new_user_inputs.append(user_input)

            new_user_inputs_list.append(new_user_inputs)

        return new_user_inputs_list                              



    def replace_cat(

        self,

        graph: torch.fx.Graph,

        split_node: torch.fx.Node,

        next_users: list[torch.fx.Node],

        user_inputs_list_new,

        transform_params_list: list[list[_TransformParam]],

    ):

        split_dim = _get_dim(split_node)

        split_users = split_node.users.keys()

        new_cats = []

        for user_node, user_inputs_new, transform_params in zip(

            next_users, user_inputs_list_new, transform_params_list

        ):

            if user_node.target not in (torch.cat, torch.stack):

                                                                                                       

                                                                  

                next_cat_input = 0

                for input_node in user_node.all_input_nodes:

                    if input_node in split_users:

                        user_node.replace_input_with(

                            input_node, user_inputs_new[next_cat_input]

                        )

                        next_cat_input += 1

                continue



                                         

            cat_dim = get_arg_value(user_node, 1, "dim")

            user_inputs_new_transformed, user_inputs_new_transformed_meta = [], []

                                                                                                                          

            to_stack, to_stack_meta = [], []

            stack_dim = None

            with graph.inserting_before(user_node):

                for user_input_new, transform_param in zip(

                    user_inputs_new, transform_params

                ):

                    if not is_node_meta_valid(user_input_new):

                        log.debug("example value absent for node: %s", user_input_new)

                        return

                                      

                    (

                        unflatten_params,

                        movedim_params,

                        unsqueeze_params,

                        flatten_params,

                    ) = transform_param

                    if unsqueeze_params and (

                        stack_dim is None or stack_dim == unsqueeze_params[0]

                    ):

                        to_stack.append(user_input_new)

                        to_stack_meta.append(user_input_new.meta["example_value"])

                        stack_dim = unsqueeze_params[0]

                        continue

                    elif to_stack:

                        stacked_input = graph.call_function(

                            torch.stack, args=(to_stack,), kwargs={"dim": stack_dim}

                        )

                        stacked_input.meta["example_value"] = torch.stack(                          

                            to_stack_meta,

                            dim=stack_dim,                          

                        )

                        to_stack, to_stack_meta = [], []

                        stack_dim = None

                        user_inputs_new_transformed.append(stacked_input)

                        user_inputs_new_transformed_meta.append(

                            stacked_input.meta["example_value"]

                        )

                        if unsqueeze_params:

                            to_stack.append(user_input_new)

                            stack_dim = unsqueeze_params[0]

                            to_stack_meta.append(user_input_new.meta["example_value"])

                            continue



                    if unflatten_params:

                        user_input_new_meta = user_input_new.meta["example_value"]

                        user_input_new = graph.call_function(

                            torch.unflatten, args=(user_input_new, *unflatten_params)

                        )

                        user_input_new.meta["example_value"] = torch.unflatten(                          

                            user_input_new_meta,                          

                            *unflatten_params,                          

                        )

                    if movedim_params:

                        user_input_new_meta = user_input_new.meta["example_value"]

                        user_input_new = graph.call_function(

                            torch.movedim, args=(user_input_new, *movedim_params)

                        )

                        user_input_new.meta["example_value"] = torch.movedim(                          

                            user_input_new_meta,                          

                            *movedim_params,                          

                        )

                    if flatten_params:

                        user_input_new_meta = user_input_new.meta["example_value"]

                        user_input_new = graph.call_function(

                            torch.flatten, args=(user_input_new, *flatten_params)

                        )

                        user_input_new.meta["example_value"] = torch.flatten(                          

                            user_input_new_meta,

                            *flatten_params,                          

                        )

                    user_inputs_new_transformed.append(user_input_new)

                    user_inputs_new_transformed_meta.append(

                        user_input_new.meta["example_value"]

                    )

                if to_stack:

                    stacked_input = graph.call_function(

                        torch.stack, args=(to_stack,), kwargs={"dim": stack_dim}

                    )

                    stacked_input.meta["example_value"] = torch.stack(                          

                        to_stack_meta,

                        dim=stack_dim,                          

                    )

                    user_inputs_new_transformed.append(stacked_input)

                    user_inputs_new_transformed_meta.append(

                        stacked_input.meta["example_value"]

                    )



            with graph.inserting_after(user_node):

                if len(user_inputs_new_transformed) > 1:

                    new_cat_node = graph.call_function(

                        torch.cat,

                        args=(user_inputs_new_transformed,),

                        kwargs={"dim": cat_dim},

                    )

                    new_cat_node.meta["example_value"] = torch.cat(

                        user_inputs_new_transformed_meta,

                        dim=cat_dim,

                    )

                    counters[backend]["scmerge_cat_added"] += 1

                else:

                    new_cat_node = user_inputs_new_transformed[-1]

                    new_cat_node.meta["example_value"] = (

                        user_inputs_new_transformed_meta[-1]

                    )



            if (

                user_node.target == torch.cat

                and split_dim != cat_dim

                and split_node.target == torch.split

            ):

                with graph.inserting_after(new_cat_node):

                    new_cat_node_meta = new_cat_node.meta["example_value"]

                    new_cat_node = graph.call_function(

                        torch.flatten, args=(new_cat_node, cat_dim, cat_dim + 1)

                    )

                    new_cat_node.meta["example_value"] = torch.flatten(

                        new_cat_node_meta,

                        cat_dim,

                        cat_dim + 1,

                    )

            user_node.replace_all_uses_with(new_cat_node)

            new_cats.append(new_cat_node)



    def erase_old_nodes(

        self,

        graph: torch.fx.Graph,

        split_node: torch.fx.Node,

        next_users: list[torch.fx.Node],

    ):

        to_remove = [split_node]

        counters[backend]["scmerge_split_removed"] += 1

        to_remove.extend(split_node.users.keys())

        for next_user in next_users:

            if next_user.target not in (torch.cat, torch.stack):

                continue

            counters[backend]["scmerge_cat_removed"] += 1

            to_remove.append(next_user)

        for node in reversed(to_remove):

            if len(node.users.keys()) == 0:

                graph.erase_node(node)





class UnbindCatRemover(SplitCatSimplifier):

    



    def remove_unbind(

        self,

        graph: torch.fx.Graph,

        unbind_node: torch.fx.Node,

    ):

        if not is_node_meta_valid(unbind_node):

            return

                                                                                                             

                                                                                                     

        getitem_indices = [

            getitem_node.args[1] for getitem_node in unbind_node.users.keys()

        ]

        if not is_sorted_and_consecutive(getitem_indices) or len(                          

            getitem_indices

        ) != len(unbind_node.meta["example_value"]):

            return

        num_unbind = len(getitem_indices)

        split_sections = [1 for _ in range(num_unbind)]                                    



        super().simplify(graph, unbind_node, split_sections)



    def get_simplified_split_ranges(

        self,

        split_sections: list[int],

        next_users: list[torch.fx.Node],

        user_inputs_list: list[list[Union[torch.fx.Node, _Range]]],

    ) -> Optional[list[_Range]]:

        simplified_split_ranges = super().get_simplified_split_ranges(

            split_sections, next_users, user_inputs_list

        )

        if not simplified_split_ranges or len(simplified_split_ranges) != 1:

            return None

        return simplified_split_ranges



    def get_transform_params(

        self,

        split_node: torch.fx.Node,

        next_users: list[torch.fx.Node],

        user_inputs_list: list[list[Union[torch.fx.Node, _Range]]],

    ) -> Optional[list[list[_TransformParam]]]:

        

        split_dim = _get_dim(split_node)

        transform_params_list: list[list[_TransformParam]] = []

        for user_node, user_inputs in zip(next_users, user_inputs_list):

            cat_dim = get_arg_value(user_node, 1, "dim") or 0

            transform_params: list[_TransformParam] = []

            for user_input in user_inputs:

                if isinstance(user_input, tuple):

                                                      

                    movedim_params = (

                        (split_dim, cat_dim) if split_dim != cat_dim else None

                    )

                    flatten_params = None

                    if user_node.target == torch.cat:

                        flatten_params = (cat_dim, cat_dim + 1)

                    transform_params.append(

                        (None, movedim_params, None, flatten_params)

                    )

                elif (

                    user_node.target == torch.stack

                ):                                                                  

                    transform_params.append((None, None, (cat_dim,), None))

                else:                     

                    transform_params.append((None, None, None, None))

            transform_params_list.append(transform_params)

        return transform_params_list





class GetItem(CallFunction):

    def __init__(self, arg, index, _users=1) -> None:

        super().__init__(operator.getitem, arg, index, _users=_users)



    def find_anchor_nodes(self, ctx: MatchContext, searched: OrderedSet[torch.fx.Node]):

                                                                                            

                                                                                                         

                                        

        for pattern in self.flat_args_kwargs[0]:

            if isinstance(pattern, PatternExpr):

                for other_node in pattern.find_anchor_nodes(ctx, searched):

                    if not isinstance(other_node, torch.fx.Node):

                        continue

                    for node in other_node.users:

                        if node not in searched:

                            if self._match_fns(node):

                                yield node

                                searched.add(node)





@register_graph_pattern(

    RepeatedExpr(

        CallFunction(

            torch.squeeze,

            GetItem(

                TorchSplit(

                    KeywordArg("split_input"),

                    KeywordArg("split_sizes"),

                ),

                Ignored(),

            ),

            KeywordArg("dim"),

            _users=MULTIPLE,

        ),

    ),

    pass_dict=construct_pattern_matcher_pass("split_cat_pass"),

)

@register_graph_pattern(

    RepeatedExpr(

        CallFunction(

            torch.squeeze,

            GetItem(

                TorchSplit(

                    KeywordArg("split_input"),

                    KeywordArg("split_sizes"),

                ),

                Ignored(),

            ),

            dim=KeywordArg("dim"),

            _users=MULTIPLE,

        )

    ),

    pass_dict=construct_pattern_matcher_pass("split_cat_pass"),

)

def merge_split_squeeze(

    match: Match, split_input: torch.fx.Node, split_sizes: list[int], dim: int

):

    graph = match.graph

    split = next(node for node in match.nodes if node.target == torch.split)

    if not all(s == 1 for s in split_sizes):

        return

    if isinstance(dim, Sequence):

        return

    next_users = find_next_users(split)

    if not all(node.target == torch.squeeze for node in next_users):

        return

    with graph.inserting_before(match.output_node()):

        unbind = graph.call_function(

            torch.unbind, args=(split_input,), kwargs={"dim": dim}

        )

        if is_node_meta_valid(split_input):

            unbind.meta["example_value"] = torch.unbind(

                split_input.meta["example_value"], dim=dim

            )

        for item_index, getitem_node in sorted(

            [

                (getitem_node.args[1], getitem_node)

                for getitem_node in split.users.keys()

            ]

        ):

            squeeze = next(iter(getitem_node.users.keys()))

            new_get_item = graph.call_function(

                operator.getitem, args=(unbind, item_index)

            )

            squeeze.replace_all_uses_with(new_get_item)

            new_get_item.meta.update(squeeze.meta)

            graph.erase_node(squeeze)

            graph.erase_node(getitem_node)

    graph.erase_node(split)

    counters[backend]["split_cat_pass"] += 1





getitem_unbind = ListOf(

    GetItem(

        CallFunction(

            torch.unbind,

            KeywordArg("unbind_input"),

            dim=KeywordArg("dim"),

            _users=MULTIPLE,

        ),

        Ignored(),

        _users=MULTIPLE,

    ),

    partial=True,

)





@register_graph_pattern(

    CallFunction([torch.stack, torch.cat], getitem_unbind, Ignored(), _users=MULTIPLE),

    pass_dict=construct_pattern_matcher_pass("unbind_stack_pass"),

)

@register_graph_pattern(

    CallFunction(

        [torch.stack, torch.cat], getitem_unbind, dim=Ignored(), _users=MULTIPLE

    ),

    pass_dict=construct_pattern_matcher_pass("unbind_stack_pass"),

)

@register_graph_pattern(

    CallFunction(

        [torch.stack, torch.cat], tensors=getitem_unbind, dim=Ignored(), _users=MULTIPLE

    ),

    pass_dict=construct_pattern_matcher_pass("unbind_stack_pass"),

)

def merge_unbind_stack(match: Match, unbind_input: torch.fx.Node, dim: int):

    unbind_node = next(node for node in match.nodes if node.target == torch.unbind)

    UnbindCatRemover().remove_unbind(match.graph, unbind_node)





getitem_split = ListOf(

    CallFunction(

        operator.getitem,

        TorchSplit(

            Ignored(),

            KeywordArg("split_sections"),

        ),

        Ignored(),

        _users=MULTIPLE,

    ),

    partial=True,

)





reshape_getitem_split = ListOf(

    CallFunction(

        torch.reshape,

        CallFunction(

            operator.getitem,

            TorchSplit(

                Ignored(),

                KeywordArg("split_sections"),

            ),

            Ignored(),

            _users=MULTIPLE,

        ),

        Arg(),

        _users=MULTIPLE,

    ),

    partial=True,

)





@register_graph_pattern(

    CallFunction(

        [torch.stack, torch.cat],

        tensors=getitem_split,

        dim=Ignored(),

        _users=MULTIPLE,

    ),

    pass_dict=construct_pattern_matcher_pass("split_cat_pass"),

)

@register_graph_pattern(

    CallFunction(

        [torch.stack, torch.cat],

        getitem_split,

        dim=Ignored(),

        _users=MULTIPLE,

    ),

    pass_dict=construct_pattern_matcher_pass("split_cat_pass"),

)

@register_graph_pattern(

    CallFunction(

        [torch.stack, torch.cat],

        getitem_split,

        Ignored(),

        _users=MULTIPLE,

    ),

    pass_dict=construct_pattern_matcher_pass("split_cat_pass"),

)

def simplify_split_cat(match: Match, split_sections: list[int], dim: int):

    if not isinstance(split_sections, (list, tuple)):                      

        return

    split_node = next(node for node in match.nodes if node.target == torch.split)

    SplitCatSimplifier().simplify(match.graph, split_node, split_sections)





            

                                                 



                                   

                                             

                                                             

                                            

                                                           

                                                     



                                                   



                                   

                                             

                                                 

                                                 





def has_same_parent_node(node: torch.fx.Node):

                                                                  

    prev_node = None

    for getitem in node.args[0]:                            

        if getitem.target != operator.getitem:                            

            return False

        if prev_node is None:

            prev_node = getitem.args[0]                            

        else:

            if getitem.args[0] != prev_node:                            

                return False

    return True





def remove_zeros(split_sections: list[int]):

    

    new_split_sections, index_mapping = [], {}

    idx = 0

    for i in range(len(split_sections)):

        if split_sections[i] > 0:

            new_split_sections.append(split_sections[i])

            index_mapping[i] = idx

            idx += 1



    return new_split_sections, index_mapping





def is_sorted_and_consecutive(arr: list[int]) -> bool:

                                  

    if arr == sorted(arr):

                                                                      

        return all(x[1] - x[0] == 1 for x in zip(arr, arr[1:]))

    else:

        return False





def calculate_fused_tensor_size(split_node: torch.fx.Node, indices: list[int]) -> int:

    

    fused_tensor_size = 0

    for i in range(len(split_node.args[1])):                          

        if i in indices:

            fused_tensor_size += split_node.args[1][i]                                             

    return fused_tensor_size





@register_graph_pattern(

    CallFunction(

        torch.cat,

        getitem_split,

        dim=Ignored(),

        _users=MULTIPLE,

    ),

    pass_dict=construct_pattern_matcher_pass("merge_getitem_cat_pass"),

)

def merge_getitem_cat(match: Match, split_sections: list[int], dim: int):

    if not isinstance(split_sections, (list, tuple)):                      

        return

    graph = match.graph

    split_node = next(node for node in match.nodes if node.target == torch.split)

    split_input, _split_size, split_dim = _get_split_args_default(split_node)

                                                      

                                                        

    next_users = find_next_users(split_node)

                                                                                

    split_sections = list(split_sections)

    for cat_user in next_users:

        if cat_user.target == torch.cat:

            cat_dim = get_arg_value(cat_user, 1, "dim")

                                                                       

                                                                       

                                                        

            if (

                split_dim != cat_dim

                or not has_same_parent_node(cat_user)

                or not all(len(arg.users) == 1 for arg in cat_user.args[0])                            

            ):

                continue

                                                            

                                      

            indices = [arg.args[1] for arg in cat_user.args[0]]                            

                                                                      

                                                   

            if not is_sorted_and_consecutive(indices):                          

                continue

                                                                     

            cat_user.update_arg(0, cat_user.args[0][0])                       

                                                             

            fused_tensor_size = 0

            for i in range(len(split_node.args[1])):                          

                if i in indices:

                    fused_tensor_size += split_node.args[1][i]                                             

                                       

            split_sections[indices[0]] = calculate_fused_tensor_size(                       

                split_node,

                indices,                          

            )

                                                                  

            for i in indices[1:]:

                split_sections[i] = 0                       

                                                         

            new_split_sections, index_mapping = remove_zeros(split_sections)

            with graph.inserting_after(split_node):

                new_split_node = graph.call_function(

                    torch.split,

                    args=(split_input, split_sections),

                    kwargs={"dim": split_dim},

                )

                split_node.replace_all_uses_with(new_split_node)

                new_split_node.meta.update(split_node.meta)

                                                 

                to_remove = [cat_user]

                                                          

                new_split_getitem_nodes = list(new_split_node.users.keys())

                for getitem_node in new_split_getitem_nodes:

                    if getitem_node.args[1] in indices[1:]:

                        to_remove.append(getitem_node)

                                                 

                    elif getitem_node.args[1] == indices[0]:

                        cat_user.replace_all_uses_with(getitem_node)

                        getitem_node.meta.update(cat_user.meta)

                    else:

                                                                 

                        getitem_node.update_arg(1, index_mapping[getitem_node.args[1]])

                graph.erase_node(split_node)

                for getitem_node in to_remove:

                    graph.erase_node(getitem_node)

                                                             

                new_split_node.update_arg(1, new_split_sections)

                split_node = new_split_node

                split_sections = new_split_sections



                counters[backend]["merge_getitem_cat_pass"] += 1





                                                 



                                                     

                                             

                                                                    

                                                

                                                              

                        



                                                   



                                                               

                                             

                                                                    

                                               

                                   





@register_graph_pattern(

    CallFunction(

        torch.cat,

        getitem_split,

        dim=Ignored(),

        _users=MULTIPLE,

    ),

    pass_dict=construct_pattern_matcher_pass("mutate_cat_pass"),

)

def mutate_cat_node(match: Match, split_sections: list[int], dim: int):

    if not isinstance(split_sections, (list, tuple)):                      

        return

    graph = match.graph

    split_node = next(node for node in match.nodes if node.target == torch.split)

    _split_input, _split_size, split_dim = _get_split_args_default(split_node)

                                                      

                                                        

    next_users = find_next_users(split_node)

    for cat_user in next_users:

        if cat_user.target == torch.cat:

            cat_dim = get_arg_value(cat_user, 1, "dim") or 0

                                                                        

                                                                       

            if split_dim != cat_dim or not has_same_parent_node(cat_user):

                continue

                                                  

            indices, idx_to_getitem = [], {}

            for getitem in cat_user.args[0]:                            

                indices.append(getitem.args[1])                            

                idx_to_getitem[getitem.args[1]] = getitem                            

                                                                      

                                                   

            if not is_sorted_and_consecutive(indices):                          

                continue

                                                              

            if len(split_sections) == len(cat_user.args[0]):                          

                                                                                     

                cat_user.replace_all_uses_with(split_node.args[0])                          

                                     

                graph.erase_node(cat_user)

                counters[backend]["mutate_cat_pass"] += 1

                                                               

            elif is_node_meta_valid(split_node.args[0]):                          

                                                                    

                start_fused_size = calculate_fused_tensor_size(

                    split_node,

                    list(range(indices[0])),                          

                )

                end_fused_size = start_fused_size + calculate_fused_tensor_size(

                    split_node,

                    indices,                          

                )

                slice_list = []

                for i in range(len(split_node.args[0].meta["example_value"].shape)):                            

                    if i != split_dim:

                        slice_list.append(slice(None, None, None))

                    else:

                        slice_list.append(slice(start_fused_size, end_fused_size, None))

                with graph.inserting_after(split_node):

                    slice_node = graph.call_function(

                        operator.getitem,

                        args=(split_node.args[0], tuple(slice_list)),

                    )

                    cat_user.replace_all_uses_with(slice_node)

                    slice_node.meta.update(cat_user.meta)



                                     

                graph.erase_node(cat_user)

                counters[backend]["mutate_cat_pass"] += 1





getitem_split_aten = ListOf(

    CallFunction(

        operator.getitem,

        CallFunctionVarArgs([torch.ops.aten.split_with_sizes.default], users=MULTIPLE),

        Ignored(),

        _users=MULTIPLE,

    ),

    partial=True,

)





@register_graph_pattern(

    CallFunctionVarArgs(torch.ops.aten.split.Tensor, users=MULTIPLE),

    pass_dict=construct_pattern_matcher_pass("normalization_aten_pass"),

)

def normalize_split_default_aten(match: Match, *args, **kwargs):

    split_node = match.nodes[0]

    graph = match.graph

    split_input, split_size, split_dim = _get_split_args_default(split_node)

    if split_input is None or split_dim is None or split_size is None:

        log.debug("couldn't find split args")

        return

    if not is_node_meta_valid(split_node):

        log.debug("val absent for node: %s", split_node)

        return

    assert isinstance(split_node.meta["val"], (list, tuple))

    split_sections = [t.size()[split_dim] for t in split_node.meta["val"]]

    if any(isinstance(section, torch.SymInt) for section in split_sections):

                                                                                                   

        return

    if split_dim < 0:                       

        split_dim += split_input.meta["val"].dim()

                                                       

                                     

                                                                                           

                                                                                                 

    split_input_size = split_input.meta["val"].shape[split_dim]

    split_size = min(split_size, split_input_size)

    split_section_list = [split_size] * (len(split_node.meta["val"]))

    new_args = (split_input, split_section_list)

    new_kwargs = {"dim": split_dim}

    if (

        split_node.args == new_args

        and split_node.kwargs == new_kwargs

        and split_node.op == "call_function"

    ):

        return



    with graph.inserting_after(split_node):

        new_split_node = graph.call_function(

            torch.ops.aten.split_with_sizes.default,

            args=new_args,

            kwargs=new_kwargs,                          

        )

    split_node.replace_all_uses_with(new_split_node)

    new_split_node.meta.update(split_node.meta)

    graph.erase_node(split_node)

    counters[backend]["normalization_aten_pass"] += 1





@register_graph_pattern(

    CallFunctionVarArgs(torch.ops.aten.split_with_sizes.default, users=MULTIPLE),

    pass_dict=construct_pattern_matcher_pass("normalization_aten_pass"),

)

def normalize_split_with_size_default_aten(match: Match, *args, **kwargs):

    split_node = match.nodes[0]

    graph = match.graph

    split_input, split_sections, split_dim = _get_split_args_default(split_node)

    if split_input is None or split_dim is None or split_sections is None:

        log.debug("couldn't find split args")

        return

    if not is_node_meta_valid(split_node):

        log.debug("val absent for node: %s", split_node)

        return

    if any(isinstance(section, torch.SymInt) for section in split_sections):

                                                                                                   

        return

    if split_dim < 0:                       

        split_dim += split_input.meta["val"].dim()



    new_args = (split_input, split_sections)

    new_kwargs = {"dim": split_dim}

    if (

        split_node.args == new_args

        and split_node.kwargs == new_kwargs

        and split_node.op == "call_function"

    ):

        return



    with graph.inserting_after(split_node):

        new_split_node = graph.call_function(

            torch.ops.aten.split_with_sizes.default,

            args=new_args,

            kwargs=new_kwargs,                          

        )

    split_node.replace_all_uses_with(new_split_node)

    new_split_node.meta.update(split_node.meta)

    graph.erase_node(split_node)

    counters[backend]["normalization_aten_pass"] += 1





@register_graph_pattern(

    CallFunction(

        torch.ops.aten.cat.default,

        getitem_split_aten,

        dim=Ignored(),

        _users=MULTIPLE,

    ),

    pass_dict=construct_pattern_matcher_pass("split_cat_aten_pass"),

)

def merge_split_cat_aten(match: Match, *args, **kwargs):

    graph = match.graph

    split_node = match.nodes[0]

    threshold_to_cat = torch._inductor.config.post_grad_fusion_options[

        "split_cat_aten_pass"

    ].get("threshold_to_cat", 10)

                                               

    getitem_nodes = list(split_node.users.keys())

    for cat_node in list(getitem_nodes[0].users.keys()):

        cat_dim = get_arg_value(cat_node, 1, "dim")

        cat_inputs = get_arg_value(cat_node, 0, "tensors")

        try:

            cat_input_len = len(cat_inputs)

        except TypeError:

            continue

        if cat_input_len < threshold_to_cat:

            continue

                                                                                                 

        parent_to_indices = defaultdict(list)                               

        parent_to_getitems = defaultdict(list)                               

        for cat_input in cat_inputs:

                                            

            if cat_input.target != operator.getitem:

                continue

            current_getitem_parent = cat_input.args[0]

            split_dim = get_arg_value(current_getitem_parent, 2, "dim")

            if split_dim != cat_dim:

                break

            getitem_idx = cat_input.args[1]

            if (

                current_getitem_parent not in parent_to_indices

            ) or getitem_idx != parent_to_indices[current_getitem_parent][-1][-1] + 1:

                parent_to_indices[current_getitem_parent].append([getitem_idx])

                parent_to_getitems[current_getitem_parent].append([cat_input])

            else:

                parent_to_getitems[current_getitem_parent][-1].append(cat_input)

                parent_to_indices[current_getitem_parent][-1].append(getitem_idx)



        cat_inputs_list = list(cat_inputs)

        update_cat_arg = []

                                                                  

        for parent, indices in parent_to_indices.items():

            for idx, indice in enumerate(indices):

                start, end = indice[0], indice[-1]

                split_sections = list(parent.args[1])

                input_of_current_getitem_parent = parent.args[0]

                if len(indice) >= threshold_to_cat or len(indice) == len(

                    split_sections

                ):

                    if len(indice) != len(split_sections):

                                                               

                        slice_node = graph.call_function(

                            torch.ops.aten.slice.Tensor,

                            args=(

                                input_of_current_getitem_parent,

                                split_dim,                                    

                                sum(split_sections[:start]),

                                sum(split_sections[: end + 1]),

                            ),

                        )

                    else:

                        slice_node = input_of_current_getitem_parent

                                                                                  

                    update_cat_arg.append(

                        (

                            slice_node,

                            cat_inputs_list.index(parent_to_getitems[parent][idx][0]),

                            cat_inputs_list.index(parent_to_getitems[parent][idx][-1]),

                        )

                    )



        result = []

        i = 0

        for slice_tensor, start, end in update_cat_arg:

            while i < start:

                result.append(cat_inputs_list[i])

                i += 1

            result.append(slice_tensor)

            i = end + 1

        while i < len(cat_inputs_list):

            result.append(cat_inputs_list[i])

            i += 1



        cat_node.update_arg(0, result)

        for getitem_node in getitem_nodes:

            if len(getitem_node.users) == 0:

                graph.erase_node(getitem_node)

        if len(split_node.users) == 0:

            graph.erase_node(split_node)

        counters[backend]["split_cat_aten_pass"] += 1





@register_graph_pattern(

    CallFunction(

        torch.ops.aten.cat.default,

        ListOf(

            CallFunctionVarArgs(torch.ops.aten.select.int, users=MULTIPLE),

            partial=True,

        ),

        dim=Ignored(),

        _users=MULTIPLE,

    ),

    pass_dict=construct_pattern_matcher_pass("select_cat_aten_pass"),

)

def merge_select_cat_aten(match: Match, *args, **kwargs):

    graph = match.graph

    node = match.nodes[0]

    node_input = get_arg_value(node, 0, "tensors")

                                        

    select_nodes = list(node_input.users.keys())

    for cat_node in list(node.users.keys()):

        if cat_node.target == torch.ops.aten.cat.default:

            cat_dim = get_arg_value(cat_node, 1, "dim")

            cat_inputs = get_arg_value(cat_node, 0, "tensors")

                                                       

            if not all(

                select_node.args[1] == select_nodes[0].args[1]

                for select_node in select_nodes

            ):

                continue

                                                                                        

            if select_nodes[0].args[1] != cat_dim:

                continue

            if not is_node_meta_valid(cat_node):

                continue

                                                        

            indices = [select.args[2] for select in cat_node.args[0]]                            

            if (

                not is_sorted_and_consecutive(indices)                          

                or len(select_nodes) != len(cat_inputs)

            ):

                continue

                                                                            

            if len(indices) != select_nodes[0].args[0].meta["val"].shape[cat_dim]:                            

                continue

                                                                         

            with graph.inserting_before(node):

                view_node = graph.call_function(

                    torch.ops.aten.view.default,

                    args=(node_input, cat_node.meta["val"].shape),

                )

                                                      

            cat_node.replace_all_uses_with(view_node)

            view_node.meta.update(cat_node.meta)

                                 

            graph.erase_node(cat_node)

            for select_node in select_nodes:

                if len(select_node.users) == 0:

                    graph.erase_node(select_node)

            counters[backend]["select_cat_aten_pass"] += 1





@register_graph_pattern(

    CallFunctionVarArgs(torch.ops.aten.cat.default, users=MULTIPLE),

    pass_dict=construct_pattern_matcher_pass("normalization_aten_pass"),

)

def normalize_cat_default_aten(match: Match, *args, **kwargs):

    cat_node = match.nodes[0]

    graph = match.graph

    tensors = get_arg_value(cat_node, 0, "tensors")

    cat_dim = get_arg_value(cat_node, 1, "dim")

    if cat_dim is None:

        cat_axis = cat_node.kwargs.get("axis")

        if cat_axis is not None:

            cat_dim = cat_axis

        else:

            cat_dim = 0

    if tensors is None or cat_dim is None:

        log.debug("couldn't find cat args")

        return

    assert isinstance(tensors, (list, tuple))

    for tensor in itertools.chain([cat_node], tensors):

        if "val" not in tensor.meta:

            log.debug("val absent for node: %s", tensor)

            return



    ndim = cat_node.meta["val"].dim()



    def is_empty_tensor(x: torch.fx.Node) -> bool:

                                                                                             

        x_shape = x.meta["val"].shape

        return len(x_shape) == 1 and x_shape[0] == 0



    assert all(ndim == x.meta["val"].dim() or is_empty_tensor(x) for x in tensors)



    if cat_dim < 0:                     

        cat_dim += ndim



    with graph.inserting_after(cat_node):

        new_cat_node = graph.call_function(

            torch.ops.aten.cat.default,

            args=(tensors,),

            kwargs={"dim": cat_dim},

        )

    cat_node.replace_all_uses_with(new_cat_node)

    new_cat_node.meta.update(cat_node.meta)

    graph.erase_node(cat_node)

    counters[backend]["normalization_aten_pass"] += 1





@register_graph_pattern(

    CallFunction(

        torch.ops.aten.cat,

        ListOf(CallFunctionVarArgs(torch.ops.aten.unsqueeze)),

        _users=MULTIPLE,

    ),

    pass_dict=construct_pattern_matcher_pass("unbind_stack_aten_pass"),

)

def merge_unbind_stack_aten(match: Match, *args, **kwargs):

    node = match.nodes[-1]

    graph = match.graph

                   

    unsqueeze_nodes = list(node.args[0])                          

    cat_dim = get_arg_value(node, 1, "dim")

                                                          

    if not all(

        get_arg_value(unsqueeze_node, 0, "input").target == torch.ops.aten.select

        for unsqueeze_node in unsqueeze_nodes

    ):

        return

    select_nodes = [

        get_arg_value(unsqueeze_node, 0, "input") for unsqueeze_node in unsqueeze_nodes

    ]

    parent_of_select_node = get_arg_value(select_nodes[0], 0, "input")

                                                   

    if not all(

        select_node.target == torch.ops.aten.select for select_node in select_nodes

    ):

        return

                                                           

    if not all(

        get_arg_value(select_node, 0, "input") == parent_of_select_node

        for select_node in select_nodes

    ):

        return

    if len(unsqueeze_nodes) != len(select_nodes):

        return

                                              

    if not all(

        get_arg_value(select_node, 1, "dim") == cat_dim for select_node in select_nodes

    ):

        return

                                                                     

    if get_arg_value(select_nodes[0], 2, "index") != 0 or not is_sorted_and_consecutive(

        [get_arg_value(select_node, 2, "index") for select_node in select_nodes]

    ):

        return

                                                                                                

                                                                      

    if len(parent_of_select_node.users.keys()) != len(node.args[0]):                          

        return

    node.replace_all_uses_with(parent_of_select_node)

    graph.erase_node(node)

    for unsqueeze_node in unsqueeze_nodes:

        graph.erase_node(unsqueeze_node)

    for select_node in select_nodes:

        if len(select_node.users) == 0:

            graph.erase_node(select_node)

    counters[backend]["unbind_stack_aten_pass"] += 1





def divide_into_consecutive_sublists(indices: list[int]) -> list[list[int]]:

    n = len(indices)

    if n <= 1:

        return [indices]



                                     

    sublists = []



                              

    i = 0

    while i < n:

                                        

        sublist = [indices[i]]



                                            

        j = i + 1

        while j < n and indices[j] == indices[j - 1] + 1:

                                                       

            sublist.append(indices[j])

            j += 1



                                                         

        sublists.append(sublist)

                                

        i = j



    return sublists





def update_args_from_split_getitem(

    graph: torch.fx.Graph,

    node: torch.fx.Node,

    getitem_indices: list[int],

    parents_seen: list[torch.fx.Node],

    new_cat_args: list[torch.fx.Node],

    new_cat_args_meta: list[torch.fx.Node],

    idx_to_getitems: dict[int, torch.fx.Node],

    threshold_to_cat: int = 2,

):

    split_input, split_size, split_dim = _get_split_args_default(parents_seen[-1])

                                                                                       

    if len(split_size) == len(getitem_indices) and is_sorted_and_consecutive(

        getitem_indices

    ):

                                                            

        new_cat_args.append(split_input)

        new_cat_args_meta.append(split_input.meta["example_value"])

    else:

        if len(getitem_indices) > 0:

                                                                                                              

                                                                                                                 

            geitem_indices_sublist = divide_into_consecutive_sublists(getitem_indices)

            for sublist in geitem_indices_sublist:

                if len(sublist) >= threshold_to_cat:

                                                                                                                 

                                                          

                    start_fused_size = sum(split_size[: sublist[0]])

                    end_fused_size = sum(split_size[: sublist[-1] + 1])

                    slice_list = []

                    for i in range(len(split_input.meta["example_value"].shape)):                            

                        if i != split_dim:

                            slice_list.append(slice(None, None, None))

                        else:

                            slice_list.append(

                                slice(start_fused_size, end_fused_size, None)

                            )

                    with graph.inserting_after(node):

                        slice_node = graph.call_function(

                            operator.getitem,

                            args=(split_input, tuple(slice_list)),

                        )

                        slice_node.meta["example_value"] = split_input.meta[

                            "example_value"

                        ][tuple(slice_list)]

                        new_cat_args.append(slice_node)

                        new_cat_args_meta.append(slice_node.meta["example_value"])

                else:

                                                                                                    

                                                           

                    for i in sublist:

                        new_cat_args.append(idx_to_getitems[i])

                        new_cat_args_meta.append(

                            idx_to_getitems[i].meta["example_value"]

                        )





def reshape_cat_node(

    graph: torch.fx.Graph,

    cat_node: torch.fx.Node,

    unbind_input: torch.fx.Node,

    cat_dim: int,

    unbind_dim: int,

    cat_shape: torch.Size,

) -> torch.fx.Node:

    if cat_dim != unbind_dim:

                                                                                     

                                                                              

        with graph.inserting_after(cat_node):

            permute_list = list(range(len(cat_shape) + 1))

            permute_list[unbind_dim], permute_list[cat_dim] = (

                permute_list[cat_dim],

                permute_list[unbind_dim],

            )

            permute_node = graph.call_function(

                torch.permute,

                args=(unbind_input, permute_list),

            )

            permute_node.meta["example_value"] = torch.permute(

                unbind_input.meta["example_value"], permute_list

            )                          

    else:

        permute_node = unbind_input

    with graph.inserting_after(permute_node):

        reshape_node = graph.call_function(

            torch.reshape, args=(permute_node, tuple(cat_shape))

        )

        reshape_node.meta["example_value"] = torch.reshape(

            permute_node.meta["example_value"], tuple(cat_shape)

        )                          

    return reshape_node





def update_args_from_unbind_getitem(

    graph: torch.fx.Graph,

    node: torch.fx.Node,                     

    getitem_indices: list[int],

    parents_seen: list[torch.fx.Node],

    new_cat_args: list[torch.fx.Node],

    new_cat_args_meta: list[torch.fx.Node],

    idx_to_getitems: dict[int, torch.fx.Node],

    threshold_to_cat: int = 2,

):

    unbind_input = get_arg_value(parents_seen[-1], 0, "input")                         

    unbind_dim = get_arg_value(parents_seen[-1], 1, "dim")                       

    cat_dim = get_arg_value(node, 1, "dim")                    

                                                                                       

    size = list(unbind_input.meta["example_value"].shape)[unbind_dim]

    if size == len(getitem_indices):

        cat_shape = torch.cat(

            [idx_to_getitems[i].meta["example_value"] for i in getitem_indices],

            dim=cat_dim,

        ).shape

                                                            

        reshape_node = reshape_cat_node(

            graph, node, unbind_input, cat_dim, unbind_dim, cat_shape

        )

        new_cat_args.append(reshape_node)

        new_cat_args_meta.append(reshape_node.meta["example_value"])

    elif len(getitem_indices) >= threshold_to_cat and is_sorted_and_consecutive(

        getitem_indices

    ):

                                                                                                     

                                              

        cat_shape = torch.cat(

            [idx_to_getitems[i].meta["example_value"] for i in getitem_indices],

            dim=cat_dim,

        ).shape

        slice_list = []

        for i in range(len(cat_shape) + 1):

            if i != unbind_dim:

                slice_list.append(slice(None, None, None))                    

            else:

                slice_list.append(

                    slice(getitem_indices[0], getitem_indices[-1] + 1, None)

                )

        with graph.inserting_after(node):

            slice_node = graph.call_function(

                operator.getitem,

                args=(unbind_input, tuple(slice_list)),

            )

            slice_node.meta["example_value"] = torch.narrow(

                unbind_input.meta["example_value"],

                unbind_dim,

                getitem_indices[0],

                getitem_indices[-1] - getitem_indices[0] + 1,

            )

            reshape_node = reshape_cat_node(

                graph, node, slice_node, cat_dim, unbind_dim, cat_shape

            )

            new_cat_args.append(reshape_node)

            new_cat_args_meta.append(reshape_node.meta["example_value"])

    else:

                                                                                        

                                               

        for i in getitem_indices:

            new_cat_args.append(idx_to_getitems[i])

            new_cat_args_meta.append(idx_to_getitems[i].meta["example_value"])





def construct_cat_args(

    graph: torch.fx.Graph,

    cat_or_stack_node: torch.fx.Node,

    inputs: list[torch.fx.Node],

    split_or_unbind_node: torch.fx.Node,

    threshold_to_cat: int = 2,

    run_update_func: Callable = update_args_from_split_getitem,                          

) -> tuple[list[torch.fx.Node], list[torch.Tensor]]:

    new_cat_args, parents_seen, getitem_indices, idx_to_getitems = [], [], [], {}                               

    new_cat_args_meta = []                               

    for input in inputs:

        if input.target != operator.getitem:

                                                                            

            if len(parents_seen) > 0:

                run_update_func(                                      

                    graph,

                    cat_or_stack_node,

                    getitem_indices,

                    parents_seen,

                    new_cat_args,

                    new_cat_args_meta,

                    idx_to_getitems,                                      

                    threshold_to_cat,

                )

            new_cat_args.append(input)

            new_cat_args_meta.append(input.meta["example_value"])

                                     

            getitem_indices, idx_to_getitems = [], {}

        else:

                                                      

            parent, idx = input.args[0], input.args[1]                            

            if parent.target != split_or_unbind_node.target:                            

                new_cat_args.append(input)

                new_cat_args_meta.append(input.meta["example_value"])

                continue

                                                                                             

            if len(parents_seen) == 0:

                parents_seen.append(parent)

                idx_to_getitems[idx] = input

                getitem_indices.append(idx)

                                                                                      

                if input == inputs[-1]:

                    new_cat_args.append(input)

                    new_cat_args_meta.append(input.meta["example_value"])

                continue

                                                                                              

            if parent != parents_seen[-1] or input == inputs[-1]:

                if input == inputs[-1]:

                    getitem_indices.append(idx)

                    idx_to_getitems[idx] = input

                run_update_func(                                      

                    graph,

                    cat_or_stack_node,

                    getitem_indices,

                    parents_seen,

                    new_cat_args,

                    new_cat_args_meta,

                    idx_to_getitems,                                      

                    threshold_to_cat,

                )

                                                             

                                                                        

                                              

                                                            

                parents_seen.append(parent)

                getitem_indices, idx_to_getitems = [idx], {idx: input}

            else:

                getitem_indices.append(idx)

                idx_to_getitems[idx] = input

    return new_cat_args, new_cat_args_meta





def remove_split_unbind_children(graph: torch.fx.Graph, inputs: list[torch.fx.Node]):

    nodes = OrderedSet[Any]()

    for input in inputs:

        if input.target == operator.getitem:

            nodes.add(input.args[0])                            

        if len(input.users.keys()) == 0:

            graph.erase_node(input)

                                                       

    for node in nodes:

        if len(node.users.keys()) == 0:                            

            graph.erase_node(node)                          





                                                 



                                                   

                                                   

                                                                       

                                                

                                                          

                        



                                                   



                                                                           

                                         

                                                           





@register_graph_pattern(

    CallFunction(

        torch.cat,

        getitem_split,

        dim=Ignored(),

        _users=MULTIPLE,

    ),

    pass_dict=construct_pattern_matcher_pass("split_cat_to_slices_pass"),

)

def split_cat_to_slices(match: Match, split_sections: list[int], dim: int):

    if not isinstance(split_sections, (list, tuple)):                      

        return

    split_nodes = [node for node in match.nodes if node.target == torch.split]

    if split_nodes:

        split_node = next(node for node in split_nodes)

    else:

                                                                               

        return

    split_dim = get_arg_value(split_node, 2, "dim") or 0

    graph = match.graph

    threshold_to_cat = torch._inductor.config.pre_grad_fusion_options[

        "split_cat_to_slices_pass"

    ].get("threshold_to_cat", 10)

                                                         

    next_users = find_next_users(split_node)

    for cat_node in next_users:

        if cat_node.target != torch.cat or not is_node_meta_valid(cat_node):

            continue

        cat_inputs = get_arg_value(cat_node, 0, "tensors")                            

        new_cat_args, _ = construct_cat_args(

            graph,

            cat_node,

            cat_inputs,

            split_node,

            threshold_to_cat,

            update_args_from_split_getitem,

        )

                                                                 

                                                                          

        if len(new_cat_args) == 1:

            cat_node.replace_all_uses_with(new_cat_args[0])

                                                             

            cat_inputs = cat_node.args[0]                            

            graph.erase_node(cat_node)

            remove_split_unbind_children(graph, cat_inputs)                          

            counters[backend]["split_cat_to_slices_pass"] += 1

            continue

        if len(new_cat_args) > 1 and len(new_cat_args) < len(cat_inputs):

            new_args = (new_cat_args,)

            with graph.inserting_after(cat_node):

                new_cat_node = graph.call_function(

                    torch.cat,

                    args=new_args,

                                                     

                    kwargs={"dim": split_dim},

                )

                cat_node.replace_all_uses_with(new_cat_node)

                new_cat_node.meta.update(cat_node.meta)

                                     

                graph.erase_node(cat_node)

                remove_split_unbind_children(graph, cat_inputs)

                counters[backend]["split_cat_to_slices_pass"] += 1





                                                 



                                               

                                                   

                                                                  

                                                

                                                          

                        



                                                   



                                 

                                  

                               

                             

                               

                             





@register_graph_pattern(

    CallFunction(

        torch.cat,

        getitem_unbind,

        dim=Ignored(),

        _users=MULTIPLE,

    ),

    pass_dict=construct_pattern_matcher_pass("unbind_cat_to_view_pass"),

)

def unbind_cat_to_view(match: Match, unbind_input: torch.fx.Node, dim: int):

    unbind_node = next(node for node in match.nodes if node.target == torch.unbind)

    graph = match.graph

                                                         

    next_users = find_next_users(unbind_node)

    threshold_to_cat = torch._inductor.config.pre_grad_fusion_options[

        "unbind_cat_to_view_pass"

    ].get("threshold_to_cat", 10)

                                                         

    for cat_node in next_users:

        if cat_node.target != torch.cat or not is_node_meta_valid(cat_node):

            continue

        inputs = get_arg_value(cat_node, 0, "tensors")                            

        new_cat_args, new_cat_args_meta = construct_cat_args(

            graph,

            cat_node,

            inputs,

            unbind_node,

            threshold_to_cat,

            update_args_from_unbind_getitem,

        )

                            

                                                                 

                                                                      

        if len(new_cat_args) == 1:

            cat_node.replace_all_uses_with(new_cat_args[0])

                                                             

            cat_inputs = cat_node.args[0]                            

            graph.erase_node(cat_node)

            remove_split_unbind_children(graph, cat_inputs)                          

            counters[backend]["unbind_cat_to_view_pass"] += 1

            continue

        if len(new_cat_args) > 1 and len(new_cat_args) < len(inputs):

                                

            cat_dim = get_arg_value(cat_node, 1, "dim")

            with graph.inserting_after(cat_node):

                new_cat_node = graph.call_function(

                    torch.cat,

                    args=(new_cat_args,),

                    kwargs={"dim": cat_dim},

                )

                new_cat_node.meta["example_value"] = torch.cat(

                    new_cat_args_meta, dim=cat_dim

                )                          

                cat_node.replace_all_uses_with(new_cat_node)

                new_cat_node.meta.update(cat_node.meta)

                                                             

            cat_inputs = cat_node.args[0]                            

            graph.erase_node(cat_node)

            remove_split_unbind_children(graph, cat_inputs)                          

            counters[backend]["unbind_cat_to_view_pass"] += 1





def reshape_cat_node_to_stack(

    graph: torch.fx.Graph,

    cat_node: torch.fx.Node,

    stack_node: torch.fx.Node,

    split_or_unbind_dim: int,

) -> None:

                                                  

    stack_shape = stack_node.meta["example_value"].shape

    stack_dim = _get_dim(stack_node)

    if stack_dim != split_or_unbind_dim:

                                                                

                                                                     

        reshape_list = list(stack_shape)

        reshape_list[stack_dim], reshape_list[split_or_unbind_dim] = (

            reshape_list[split_or_unbind_dim],

            reshape_list[stack_dim],

        )

        reshape_node = graph.call_function(

            torch.reshape,

            args=(cat_node, tuple(reshape_list)),

        )

        reshape_node.meta["example_value"] = torch.reshape(

            cat_node.meta["example_value"], tuple(reshape_list)

        )

        permute_list = list(range(len(stack_shape)))

        permute_list[stack_dim], permute_list[split_or_unbind_dim] = (

            permute_list[split_or_unbind_dim],

            permute_list[stack_dim],

        )

        permute_node = graph.call_function(

            torch.permute,

            args=(reshape_node, permute_list),

        )

        permute_node.meta["example_value"] = torch.permute(

            reshape_node.meta["example_value"], permute_list

        )

    else:

                                                            

                                                 

        permute_node = cat_node

    reshape_node = graph.call_function(

        torch.Tensor.view,

        args=(permute_node, *stack_shape),                          

    )

    stack_node.replace_all_uses_with(reshape_node)

    reshape_node.meta.update(stack_node.meta)

    stack_inputs = stack_node.args[0]                            

                       

    graph.erase_node(stack_node)

                                                                        

    remove_split_unbind_children(graph, stack_inputs)                          





def convert_reshape_cat_arg_to_stack(

    graph: torch.fx.Graph,

    cat_node: torch.fx.Node,

    stack_node: torch.fx.Node,

    stack_node_shape: torch.Size,

    stack_dim: int,

    split_dim: int,

) -> torch.fx.Node:

                                                  

    cat_shape = cat_node.meta["example_value"].shape

    if stack_dim != split_dim:

        permute_list = list(range(len(cat_shape)))

        permute_list[stack_dim], permute_list[split_dim] = (

            permute_list[split_dim],

            permute_list[stack_dim],

        )

        permute_node = graph.call_function(

            torch.permute,

            args=(cat_node, permute_list),

        )

        permute_node.meta["example_value"] = torch.permute(

            cat_node.meta["example_value"], permute_list

        )

    else:

        permute_node = cat_node

    reshape_node = graph.call_function(

        torch.Tensor.view,

        args=(permute_node, tuple(stack_node_shape)),                          

    )

    reshape_node.meta["example_value"] = torch.Tensor.view(

        permute_node.meta["example_value"],

        tuple(stack_node_shape),                          

    )

    return reshape_node





                                                 

                  

                               

                      

                                            

                                      

                                                           

            



                                                   



                                                   

                                                                  

                

                                           

                               

                      

                     

                       

                     





@register_graph_pattern(

    CallFunction(

        torch.stack,

        getitem_split,

        dim=Ignored(),

        _users=MULTIPLE,

    ),

    pass_dict=construct_pattern_matcher_pass("split_stack_to_cats_pass"),

)

def split_stack_to_cats(match: Match, split_sections: list[int], dim: int):

    if not isinstance(split_sections, (list, tuple)):                      

        return

    split_node = next(node for node in match.nodes if node.target == torch.split)

    split_dim = get_arg_value(split_node, 2, "dim") or 0

    graph = match.graph

    threshold_to_cat = torch._inductor.config.pre_grad_fusion_options[

        "split_stack_to_cats_pass"

    ].get("threshold_to_cat", 10)

                                                           

    next_users = find_next_users(split_node)

    for stack_node in next_users:

        if stack_node.target != torch.stack or not is_node_meta_valid(stack_node):

            continue

        inputs = get_arg_value(stack_node, 0, "tensors")                            

        new_cat_args, new_cat_args_meta = construct_cat_args(

            graph,

            stack_node,

            inputs,

            split_node,

            threshold_to_cat,

            update_args_from_split_getitem,

        )

                                                                 

                                                                      

        if len(new_cat_args) == 1:

            reshape_cat_node_to_stack(graph, new_cat_args[0], stack_node, split_dim)

            counters[backend]["split_stack_to_cats_pass"] += 1

            continue

        if len(new_cat_args) > 1 and len(new_cat_args) < len(inputs):

            with graph.inserting_after(stack_node):

                cat_node = graph.call_function(

                    torch.cat,

                    args=(new_cat_args,),

                    kwargs={"dim": split_dim},

                )

                cat_node.meta["example_value"] = torch.cat(                          

                    new_cat_args_meta, dim=split_dim

                )

                reshape_cat_node_to_stack(graph, cat_node, stack_node, split_dim)

                counters[backend]["split_stack_to_cats_pass"] += 1





                                                 



                                               

                                                  

                                                                 

                                                 

                                                            

                        



                                                   



                                 

                                  

                               

                             

                                        

                                  

                                

                             





@register_graph_pattern(

    CallFunction(

        torch.stack,

        getitem_unbind,

        dim=Ignored(),

        _users=MULTIPLE,

    ),

    pass_dict=construct_pattern_matcher_pass("unbind_stack_to_slices_pass"),

)

def unbind_stack_to_slices(match: Match, unbind_input: torch.fx.Node, dim: int):

    unbind_node = next(node for node in match.nodes if node.target == torch.unbind)

    graph = match.graph

                                                         

    next_users = find_next_users(unbind_node)

    threshold_to_cat = torch._inductor.config.pre_grad_fusion_options[

        "unbind_stack_to_slices_pass"

    ].get("threshold_to_cat", 10)

                                                         

    for stack_node in next_users:

        if stack_node.target != torch.stack or not is_node_meta_valid(stack_node):

            continue

        inputs = get_arg_value(stack_node, 0, "tensors")                            

        new_cat_args, new_cat_args_meta = construct_cat_args(

            graph,

            stack_node,

            inputs,

            unbind_node,

            threshold_to_cat,

            update_args_from_unbind_getitem,

        )

        unbind_dim = get_arg_value(unbind_node, 1, "dim") or 0

                                                                 

                                                                      

        if len(new_cat_args) == 1:

            reshape_cat_node_to_stack(graph, new_cat_args[0], stack_node, unbind_dim)

            counters[backend]["unbind_stack_to_slices_pass"] += 1

            continue

        if len(new_cat_args) > 1 and len(new_cat_args) < len(inputs):

                                

            cat_dim = get_arg_value(stack_node, 1, "dim")

            with graph.inserting_after(stack_node):

                new_cat_node = graph.call_function(

                    torch.cat,

                    args=(new_cat_args,),

                    kwargs={"dim": cat_dim},

                )

                new_cat_node.meta["example_value"] = torch.cat(

                    new_cat_args_meta, dim=cat_dim

                )

                reshape_cat_node_to_stack(graph, new_cat_node, stack_node, unbind_dim)

            counters[backend]["unbind_stack_to_slices_pass"] += 1





                                                 

                         

                       

                                              

                              

                                  

                               

                                                

                                       

                                       

                        



                                                   

                                

                             

                                 

                             

                                          

                                  

                                      

                             





def get_view_shape_list(cat_arg: torch.fx.Node, stack_dim: int) -> list[int]:

                                     

    view_shape_list = []

    for user in cat_arg.users.keys():

        if user.target == torch.split:

            for getitem in user.users.keys():

                if getitem.target == operator.getitem:

                    reshape_user = [

                        user

                        for user in getitem.users.keys()

                        if user.target == torch.reshape

                    ]

                    if len(reshape_user) > 0:

                        view_shape_list = list(

                            reshape_user[0]

                            .meta["example_value"]

                            .unsqueeze(stack_dim)

                            .shape

                        )

                        view_shape_list[stack_dim] = -1

                        return view_shape_list

    return view_shape_list





@register_graph_pattern(

    CallFunction(

        torch.stack,

        reshape_getitem_split,

        dim=Ignored(),

        _users=MULTIPLE,

    ),

    pass_dict=construct_pattern_matcher_pass("move_reshape_out_of_split_stack_pass"),

)

def move_reshape_out_of_split_stack(match: Match, *args, **kwargs):

    split_node = next(node for node in match.nodes if node.target == torch.split)

    split_dim = _get_dim(split_node)

    split_users = list(split_node.users.keys())

    stack_nodes = [node for node in match.nodes if node.target == torch.stack]

    graph = match.graph

    threshold_to_cat = torch._inductor.config.pre_grad_fusion_options[

        "move_reshape_out_of_split_stack_pass"

    ].get("threshold_to_cat", 10)

    for stack_node in stack_nodes:

        if not is_node_meta_valid(stack_node):

            log.debug("example value absent for node: %s", stack_node)

            continue

        stack_dim = _get_dim(stack_node)

        stack_inputs = get_arg_value(stack_node, 0, "tensors")                            

        inputs = []

        for stack_input in stack_inputs:

            if stack_input.target != torch.reshape:

                inputs.append(stack_input)

            else:

                inputs.append(stack_input.args[0])                            

        new_cat_args, _new_cat_args_meta = construct_cat_args(

            graph,

            stack_node,

            inputs,

            split_node,

            threshold_to_cat,

            update_args_from_split_getitem,

        )

                                                                 

                                                                      

        if len(new_cat_args) == 1:

            reshape_node = convert_reshape_cat_arg_to_stack(

                graph,

                new_cat_args[0],

                stack_node,

                stack_node.meta["example_value"].shape,

                stack_dim,

                split_dim,

            )

            stack_node.replace_all_uses_with(reshape_node)

                               

            graph.erase_node(stack_node)

                                                                                

            remove_split_unbind_children(graph, stack_inputs)                          

            remove_split_unbind_children(graph, split_users)                          

            counters[backend]["move_reshape_out_of_split_stack_pass"] += 1

            continue

        if len(new_cat_args) > 1 and len(new_cat_args) < len(inputs):

                                                                              

                                                                                            

            stack_node_input, stack_node_input_meta, cat_inputs = [], [], []                               

            for cat_arg in new_cat_args:

                if cat_arg not in stack_inputs:

                    if len(stack_node_input) > 0:

                        with graph.inserting_after(stack_node):

                            decomposed_stack_node = graph.call_function(

                                torch.stack,

                                args=(stack_node_input,),

                                kwargs={"dim": stack_dim},

                            )

                            decomposed_stack_node.meta["example_value"] = torch.stack(

                                stack_node_input_meta, dim=stack_dim

                            )

                            cat_inputs.append(decomposed_stack_node)

                                                     

                    view_shape_list = get_view_shape_list(cat_arg, stack_dim)

                    stack_node_shape = torch.reshape(

                        cat_arg.meta["example_value"], tuple(view_shape_list)

                    ).shape                            

                    cat_inputs.append(

                        convert_reshape_cat_arg_to_stack(

                            graph,

                            cat_arg,

                            stack_node,

                            stack_node_shape,

                            stack_dim,

                            split_dim,

                        )

                    )

                    stack_node_input, stack_node_input_meta = [], []

                else:

                    stack_node_input.append(cat_arg)

                    stack_node_input_meta.append(cat_arg.meta["example_value"])



            if len(stack_node_input) > 0:

                with graph.inserting_after(stack_node):

                    decomposed_stack_node = graph.call_function(

                        torch.stack,

                        args=(stack_node_input,),

                        kwargs={"dim": stack_dim},

                    )

                    decomposed_stack_node.meta["example_value"] = torch.stack(

                        stack_node_input_meta, dim=stack_dim

                    )

                    cat_inputs.append(decomposed_stack_node)



            with graph.inserting_after(stack_node):

                cat_node = graph.call_function(

                    torch.cat,

                    args=(cat_inputs,),

                    kwargs={"dim": stack_dim},

                )

                stack_node.replace_all_uses_with(cat_node)

                cat_node.meta.update(stack_node.meta)

                graph.erase_node(stack_node)

                remove_split_unbind_children(graph, stack_inputs)                          

                remove_split_unbind_children(graph, split_users)                          

            counters[backend]["move_reshape_out_of_split_stack_pass"] += 1





view_getitem_split_aten = ListOf(

    CallFunction(

        [torch.ops.aten.reshape.default],

        CallFunction(

            operator.getitem,

            CallFunctionVarArgs(

                torch.ops.aten.split_with_sizes.default, users=MULTIPLE

            ),

            Ignored(),

            _users=MULTIPLE,

        ),

        Arg(),

        _users=MULTIPLE,

    ),

    partial=True,

)





@register_graph_pattern(

    CallFunction(

        torch.ops.aten.cat.default,

        view_getitem_split_aten,

        dim=Ignored(),

        _users=MULTIPLE,

    ),

    pass_dict=construct_pattern_matcher_pass("move_view_after_cat_aten_pass"),

)

def move_view_after_cat(match: Match, *args, **kwargs):

    split_node = next(

        node

        for node in match.nodes

        if node.target == torch.ops.aten.split_with_sizes.default

    )

    split_input, split_section, split_dim = _get_split_args_default(split_node)

    split_users = list(split_node.users.keys())

    getitem_indices = [

        getitem.args[1] for getitem in split_users if getitem.target == operator.getitem

    ]

    if not is_sorted_and_consecutive(getitem_indices):                          

        return

    cat_nodes = [

        node for node in match.nodes if node.target == torch.ops.aten.cat.default

    ]

    graph = match.graph

    for cat_node in cat_nodes:

        if not is_node_meta_valid(cat_node):

            log.debug("example value absent for node: %s", cat_node)

            continue

        cat_dim = _get_dim(cat_node)

        cat_inputs = get_arg_value(cat_node, 0, "tensors")                            

                                                     

        if len(cat_inputs) != len(split_section):

            continue

                                                        

        if not all(

            view_node.target == torch.ops.aten.reshape.default

            for view_node in cat_inputs

        ):

            continue

                                                            

        if not all(

            view_node.args[0].target == operator.getitem for view_node in cat_inputs

        ):

            continue

        view_indices = [view.args[0].args[1] for view in cat_inputs]

        if not is_sorted_and_consecutive(view_indices):                          

            continue

        if cat_dim != split_dim:

                                    

            permute_list = list(range(len(cat_node.meta["val"].shape) + 1))

            permute_list[split_dim], permute_list[cat_dim] = (

                permute_list[cat_dim],

                permute_list[split_dim],

            )

            permute_node = graph.call_function(

                torch.ops.aten.permute.default,

                args=(split_input, permute_list),

            )

        else:

            permute_node = split_input



        with graph.inserting_before(cat_node):

            view_node = graph.call_function(

                torch.ops.aten.reshape.default,

                args=(permute_node, list(cat_node.meta["val"].shape)),

            )

            cat_node.replace_all_uses_with(view_node)

            view_node.meta.update(cat_node.meta)

            graph.erase_node(cat_node)

        counters[backend]["move_view_after_cat_aten_pass"] += 1





def match_einsum_strings(s: str) -> bool:

    



                                       

    parts = s.replace("->", ",").split(",")



                                                       

    parts = [part.strip() for part in parts]



                                          

    if len(parts) != 3:

        return False



                         

    s1, s2, s3 = parts



                                                   

    if len(s1) != 3 or len(s2) != 4 or len(s3) != 3:

        return False



                    

    return s1[:2] == s2[:2] == s3[:2] and s1[2] == s2[2] and s2[3] == s3[2]





@register_graph_pattern(

    CallFunctionVarArgs(torch.functional.einsum, users=MULTIPLE),

    pass_dict=construct_pattern_matcher_pass("einsum_to_pointwise_pass"),

)

def replace_einsum_to_pointwise(match: Match, *args, **kwargs):

    def repl(input, weights):

        return (input.unsqueeze(-1) * weights).sum(-2)



    def should_replace_einsum(einsum_node) -> bool:

        equation = get_arg_value(einsum_node, 0)

        users = einsum_node.users.keys()

                                                            

        return (

            len(einsum_node.args) == 3

            and is_node_meta_valid(input)

            and is_node_meta_valid(weights)

            and any(

                user.target == "add" or user.target == operator.add for user in users

            )

            and match_einsum_strings(equation)

        )



    einsum_node = match.nodes[0]

    input, weights = get_arg_value(einsum_node, 1), get_arg_value(einsum_node, 2)

    if should_replace_einsum(einsum_node):

        match.replace_by_example(repl, [input, weights])

        counters[backend]["einsum_to_pointwise_pass"] += 1

