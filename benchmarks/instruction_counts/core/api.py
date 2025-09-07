



                     



import dataclasses

import enum

import itertools as it

import re

import textwrap

from typing import Optional, TYPE_CHECKING, Union



from worker.main import WorkerTimerArgs





if TYPE_CHECKING:

                                                                               

                                                                      

                      

    from torch.utils.benchmark.utils.timer import Language

else:

    from torch.utils.benchmark import Language





       

                                                                         

                                                                              

                                    

TimerArgs = WorkerTimerArgs





class RuntimeMode(enum.Enum):

    EAGER = "Eager"

    JIT = "TorchScript"

    EXPLICIT = ""





class AutogradMode(enum.Enum):

    FORWARD = "Forward"

    FORWARD_BACKWARD = "Forward + Backward"

    EXPLICIT = ""





@dataclasses.dataclass(frozen=True)

class AutoLabels:

    



    runtime: RuntimeMode

    autograd: AutogradMode

    language: Language



    @property

    def as_dict(self) -> dict[str, str]:

        

        return {

            "runtime": self.runtime.value,

            "autograd": self.autograd.value,

            "language": "Python" if self.language == Language.PYTHON else "C++",

        }





@dataclasses.dataclass(frozen=True)

class GroupedSetup:

    py_setup: str = ""

    cpp_setup: str = ""

    global_setup: str = ""



    def __post_init__(self) -> None:

        for field in dataclasses.fields(self):

            assert field.type == str

            value: str = getattr(self, field.name)

            object.__setattr__(self, field.name, textwrap.dedent(value))





@dataclasses.dataclass(frozen=True)

class GroupedBenchmark:

    



                                                                              

                                                                              

                                                                          

                                                                          

    py_fwd_stmt: Optional[str]

    cpp_fwd_stmt: Optional[str]



                                                                              

                                                                         

                                                

    py_model_setup: Optional[str]

    cpp_model_setup: Optional[str]



                                                                     

    inferred_model_setup: bool



                     

    setup: GroupedSetup

    signature_args: Optional[tuple[str, ...]]

    signature_output: Optional[str]

    torchscript: bool

    autograd: bool

    num_threads: tuple[int, ...]



    @classmethod

    def init_from_stmts(

        cls,

        py_stmt: Optional[str] = None,

        cpp_stmt: Optional[str] = None,

                                       

        setup: GroupedSetup = GroupedSetup(),

        signature: Optional[str] = None,

        torchscript: bool = False,

        autograd: bool = False,

        num_threads: Union[int, tuple[int, ...]] = 1,

    ) -> "GroupedBenchmark":

        

        if py_stmt is not None:

            py_stmt = textwrap.dedent(py_stmt)



        if cpp_stmt is not None:

            cpp_stmt = textwrap.dedent(cpp_stmt)



        signature_args, signature_output = cls._parse_signature(signature)

        py_model_setup = (

            cls._model_from_py_stmt(

                py_stmt=py_stmt,

                signature_args=signature_args,

                signature_output=signature_output,

            )

            if torchscript

            else None

        )



        return cls(

            py_fwd_stmt=py_stmt,

            cpp_fwd_stmt=cpp_stmt,

            py_model_setup=py_model_setup,

            cpp_model_setup=None,

            inferred_model_setup=True,

            setup=setup,

            signature_args=signature_args,

            signature_output=signature_output,

            torchscript=torchscript,

            autograd=autograd,

            num_threads=(num_threads,) if isinstance(num_threads, int) else num_threads,

        )



    @classmethod

    def init_from_model(

        cls,

        py_model_setup: Optional[str] = None,

        cpp_model_setup: Optional[str] = None,

                                       

        setup: GroupedSetup = GroupedSetup(),

        signature: Optional[str] = None,

        torchscript: bool = False,

        autograd: bool = False,

        num_threads: Union[int, tuple[int, ...]] = 1,

    ) -> "GroupedBenchmark":

        

        signature_args, signature_output = cls._parse_signature(signature)

        if signature_args is None:

            raise ValueError(

                "signature is needed when initializing from model definitions."

            )



        return cls(

            *cls._make_model_invocation(

                signature_args, signature_output, RuntimeMode.EAGER

            ),

            py_model_setup=py_model_setup,

            cpp_model_setup=cpp_model_setup,

            inferred_model_setup=False,

            setup=setup,

            signature_args=signature_args,

            signature_output=signature_output,

            torchscript=torchscript,

            autograd=autograd,

            num_threads=(num_threads,) if isinstance(num_threads, int) else num_threads,

        )



    @classmethod

    def init_from_variants(

        cls,

        py_block: str = "",

        cpp_block: str = "",

        num_threads: Union[int, tuple[int, ...]] = 1,

    ) -> dict[Union[tuple[str, ...], Optional[str]], "GroupedBenchmark"]:

        py_cases, py_setup, py_global_setup = cls._parse_variants(

            py_block, Language.PYTHON

        )

        cpp_cases, cpp_setup, cpp_global_setup = cls._parse_variants(

            cpp_block, Language.CPP

        )



        assert not py_global_setup

        setup = GroupedSetup(

            py_setup=py_setup,

            cpp_setup=cpp_setup,

            global_setup=cpp_global_setup,

        )



                                                                               

                                                                               

                                           

        variants: dict[Union[tuple[str, ...], Optional[str]], GroupedBenchmark] = {}



        seen_labels: set[str] = set()

        for label in it.chain(py_cases.keys(), cpp_cases.keys()):

            if label in seen_labels:

                continue

            seen_labels.add(label)



            py_lines = py_cases.get(label, [])

            cpp_lines = cpp_cases.get(label, [])



            n_lines = max(len(py_lines), len(cpp_lines))

            py_lines += [""] * (n_lines - len(py_lines))

            cpp_lines += [""] * (n_lines - len(cpp_lines))

            lines = [

                (py_stmt, cpp_stmt)

                for py_stmt, cpp_stmt in zip(py_lines, cpp_lines)

                if py_stmt or cpp_stmt

            ]



            for i, (py_stmt, cpp_stmt) in enumerate(lines):

                case = (f"Case: {i:>2}",) if len(lines) > 1 else ()

                variants[(label,) + case] = GroupedBenchmark.init_from_stmts(

                    py_stmt=py_stmt or None,

                    cpp_stmt=cpp_stmt or None,

                    setup=setup,

                    num_threads=num_threads,

                )



        return variants



    def __post_init__(self) -> None:

        if self.autograd and self.signature_output is None:

            raise ValueError(

                "An output variable must be specified when `autograd=True`."

            )



        if self.py_model_setup and "model" not in self.py_model_setup:

            raise ValueError(

                "`py_model_setup` appears to be missing `model` definition."

            )



        if self.cpp_model_setup and "model" not in self.cpp_model_setup:

            raise ValueError(

                "`cpp_model_setup` appears to be missing `model` definition."

            )



                                                                               

                                                                               

                                                                               



    @staticmethod

    def _parse_signature(

        signature: Optional[str],

    ) -> tuple[Optional[tuple[str, ...]], Optional[str]]:

        if signature is None:

            return None, None



        match = re.search(r"^f\((.*)\) -> (.*)$", signature)

        if match is None:

            raise ValueError(f"Invalid signature: `{signature}`")



        args: tuple[str, ...] = tuple(match.groups()[0].split(", "))

        output: str = match.groups()[1].strip()



        if "," in output:

            raise ValueError(

                f"Multiple return values are not currently allowed: `{output}`"

            )



        if output == "None":

            return args, None



        return args, output



    @staticmethod

    def _model_from_py_stmt(

        py_stmt: Optional[str],

        signature_args: Optional[tuple[str, ...]],

        signature_output: Optional[str],

    ) -> str:

        if py_stmt is None:

            raise ValueError("`py_stmt` must be defined in order to derive a model.")



        if signature_args is None:

            raise ValueError("signature is needed in order to derive a model.")



        return textwrap.dedent(

            f"""\
            def model({", ".join(signature_args)}):
            { stmt_str} 
                return {signature_output}
        """

        ).format(stmt_str=textwrap.indent(py_stmt, " " * 4))



    @staticmethod

    def _make_model_invocation(

        signature_args: tuple[str, ...],

        signature_output: Optional[str],

        runtime: RuntimeMode,

    ) -> tuple[str, str]:

        py_prefix, cpp_prefix = "", ""

        if signature_output is not None:

            py_prefix = f"{signature_output} = "

            cpp_prefix = f"auto {signature_output} = "



        if runtime == RuntimeMode.EAGER:

            model_name = "model"

            cpp_invocation = (

                f"{cpp_prefix}{model_name}->forward({', '.join(signature_args)});"

            )



        else:

            assert runtime == RuntimeMode.JIT

            model_name = "jit_model"

            cpp_invocation = textwrap.dedent(

                f"""\
                std::vector<torch::jit::IValue> ivalue_inputs({ 
                    {", ".join([f"torch::jit::IValue({a})" for a in signature_args])}
                } );
                {cpp_prefix}{model_name}.forward(ivalue_inputs);
            """

            )



             

                                                                               

                                                                         

                                                                              

                                                                          

        py_invocation = f"{py_prefix}{model_name}({', '.join(signature_args)})"



        return py_invocation, cpp_invocation



    @staticmethod

    def _parse_variants(

        block: str, language: Language

    ) -> tuple[dict[str, list[str]], str, str]:

        block = textwrap.dedent(block).strip()

        comment = "#" if language == Language.PYTHON else "//"

        label_pattern = f"{comment} @(.+)$"

        label = ""



        lines_by_label: dict[str, list[str]] = {"SETUP": [], "GLOBAL_SETUP": []}

        for line in block.splitlines(keepends=False):

            match = re.search(label_pattern, line.strip())

            if match:

                label = match.groups()[0]

                if label.replace(" ", "_").upper() in ("SETUP", "GLOBAL_SETUP"):

                    label = label.replace(" ", "_").upper()

                continue



            lines_by_label.setdefault(label, [])

            if line.startswith(comment):

                line = ""

            lines_by_label[label].append(line)



        setup = "\n".join(lines_by_label.pop("SETUP"))

        global_setup = "\n".join(lines_by_label.pop("GLOBAL_SETUP"))



        return lines_by_label, setup, global_setup





                                 

GroupedStmts = GroupedBenchmark.init_from_stmts

GroupedModules = GroupedBenchmark.init_from_model

GroupedVariants = GroupedBenchmark.init_from_variants

