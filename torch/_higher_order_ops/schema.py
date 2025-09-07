import copy

from dataclasses import dataclass

from typing import Any, Optional



import torch

import torch.utils._pytree as pytree

from torch.fx.node import Target





                                                                              

                                                                              

                                                                                

                              

@dataclass(frozen=True)

class HopArgumentInfo:

                                                                    

    name: str

    example_value: Any

                              

    default_value: Any

                                                             

                                             

    is_mutated: bool

    kw_only: bool





class HopArgumentInfoGen:

    @staticmethod

    def from_example(

        example_value: Any,

        *,

        name: str = "",

        default_value: Optional[Any] = None,

        is_mutated: bool = False,

        kw_only: bool = False,

    ) -> HopArgumentInfo:

        if default_value is not None:

            assert type(example_value) == type(default_value), (

                f"example_value type {type(example_value)} doesn't match default_value type: {type(default_value)}"

            )



        return HopArgumentInfo(

            name=name,

            example_value=example_value,

            default_value=default_value,

            is_mutated=is_mutated,

            kw_only=kw_only,

        )





class CTypeGen:

    convert_to_base_ty = {

        int: torch._C.IntType.get(),

        float: torch._C.FloatType.get(),

        str: torch._C.StringType.get(),

        bool: torch._C.BoolType.get(),

    }



                                                                  

    @staticmethod

    def from_example(obj: Any) -> Any:

        import torch



        if isinstance(obj, torch.fx.GraphModule):

            return torch._C.AnyType.get()

        elif isinstance(obj, torch.SymInt):

            return torch._C.SymIntType.get()

        elif isinstance(obj, torch.SymBool):

            return torch._C.SymBoolType.get()

        return torch._C._jit_try_infer_type(obj).type()





class CArgumentGen:

    @staticmethod

    def from_hop_argument_info(

        arg_idx: int, arg_info: HopArgumentInfo, is_output: bool = False

    ) -> Any:

        typ = CTypeGen.from_example(arg_info.example_value)

        if is_output:

            return torch._C.Argument("", typ, None, None, False, None)



        alias_set = set({f"alias::a{arg_idx}"}) if arg_info.is_mutated else set()

        alias_info = torch._C._AliasInfo(arg_info.is_mutated, alias_set, alias_set)                              

        return torch._C.Argument(

            arg_info.name,

            typ,

            None,

            arg_info.default_value,

            arg_info.kw_only,

            alias_info,

        )





class HopSchemaGenerator:

    def __init__(self, hop: torch._ops.HigherOrderOperator):

        self.arg_infos: list[HopArgumentInfo] = []

        self.example_outputs: list[Any] = []

        self.schema_tree_spec: Optional[pytree.TreeSpec] = None

        self.hop = hop



    def add_arg(

        self,

        name: str,

        example_value: Any,

        default_value: Optional[Any] = None,

        is_mutated: bool = False,

        kw_only: bool = False,

    ) -> None:

        if callable(example_value):

            assert isinstance(

                example_value, (torch.fx.GraphModule, torch._ops.OperatorBase)

            ), (

                "Expect callable to be a GraphModule or an. Please call materialize_as_graph first "

                f"to turn callable arguments {example_value} into a GraphModule."

            )

        _, flat_spec = pytree.tree_flatten(example_value)

        if not flat_spec.is_leaf():

            raise RuntimeError(

                f"example_value {example_value} is not a leaf node. "

                "Please only add flattened inputs to the hop schema. "

                "If you need some structure in the arguments, please"

                "add_arg for flattened args one by one then "

                "call add_schema_tree_spec to register the original pytree "

                " spec of the args."

            )



        arg_info = HopArgumentInfoGen.from_example(

            example_value=example_value,

            name=name,

            default_value=default_value,

            is_mutated=is_mutated,

            kw_only=kw_only,

        )

        self.arg_infos.append(arg_info)



    def add_output(self, output: Any) -> None:

        self.example_outputs.append(output)



    def add_schema_tree_spec(self, *args: Any, **kwargs: Any) -> None:

        

        self.schema_tree_spec = pytree.tree_flatten((args, kwargs))[1]



    def gen_schema(self) -> torch._C.FunctionSchema:

        for i, arg_info in enumerate(self.arg_infos):

            arg_spec = pytree.tree_flatten(arg_info.example_value)[1]

            if not arg_spec.is_leaf() and self.schema_tree_spec is None:

                raise RuntimeError(

                    f"example_value of arg_infos[{i}] is {arg_info.example_value}, which is not a leaf node. "

                    "Please call add_schema_tree_spec to add a schema tree spec first. "

                    "Or consider changing the hop's signature to only take flattened arguments."

                )



        return CFunctionSchemaGen.from_hop_argument_info(

            str(self.hop),

            self.arg_infos,

            HopArgumentInfoGen.from_example(tuple(self.example_outputs), name="out"),

            self.schema_tree_spec,

        )





class CFunctionSchemaGen:

    



    @staticmethod

    def from_hop_argument_info(

        op_name: str,

        inp_argument_info: list[HopArgumentInfo],

        out_argument_info: HopArgumentInfo,

        schema_tree_spec: Optional[pytree.TreeSpec],

    ) -> Any:

        args = []

        for i, arg_info in enumerate(inp_argument_info):

            args.append(CArgumentGen.from_hop_argument_info(i, arg_info))



                                                                                          

        assert isinstance(out_argument_info.example_value, tuple), (

            f"expect out_argument_info's example_value to be a tuple but got {out_argument_info.example_value}"

        )

        assert not out_argument_info.is_mutated, (

            "out_argument_info.is_mutated should always be set to False."

        )

        rets = None

        if len(out_argument_info.example_value) == 1:

            rets = [CArgumentGen.from_hop_argument_info(0, out_argument_info, True)]

        else:

            rets = [

                CArgumentGen.from_hop_argument_info(

                    i,

                    HopArgumentInfoGen.from_example(

                        name=f"out{i}",

                        example_value=val,

                        default_value=None,

                        is_mutated=False,

                    ),

                    is_output=True,

                )

                for i, val in enumerate(out_argument_info.example_value)

            ]



        return HopSchema(

            op_name,

            "",

            args,

            rets,

            False,

            False,

            schema_tree_spec,

        )





class HopSchema(torch._C.FunctionSchema):

    def __init__(

        self,

        name: str,

        overload_name: str,

        arguments: list[torch._C.Argument],

        returns: list[torch._C.Argument],

        is_vararg: bool,

        is_varret: bool,

        schema_tree_spec: Optional[pytree.TreeSpec],

    ):

        self.tree_spec = schema_tree_spec

        self.is_vararg = is_vararg

        self.is_varret = is_varret

        super().__init__(

            name,

            overload_name,

            arguments,

            returns,

            self.is_vararg,

            self.is_varret,

        )



    def __deepcopy__(self, memo: Any) -> "HopSchema":

                                                       

                                                      

        return HopSchema(

            self.name,

            self.overload_name,

            self.arguments,

            self.returns,

            self.is_vararg,

            self.is_varret,

            copy.deepcopy(self.tree_spec),

        )





def find_hop_schema(

    gm: torch.fx.GraphModule, target: Target

) -> list[torch._C.FunctionSchema]:

    schemas = []

    for node in gm.graph.find_nodes(op="call_function", target=target):



        def _get_example_value(node: torch.fx.Node) -> Any:

            if node.op == "get_attr":

                assert isinstance(node.target, str)

                return getattr(gm, node.target)

            else:

                return (

                    node.meta["example_value"]

                    if "example_value" in node.meta

                    else node.meta["val"]

                )



        fake_args, fake_kwargs = pytree.tree_map_only(

            torch.fx.Node,

            _get_example_value,

            (node.args, node.kwargs),

        )

        schema = node.target.gen_schema(*fake_args, **fake_kwargs)

        schemas.append(schema)

    return schemas

