from collections import defaultdict

from typing import Callable, Optional, Union



import torch

from torch import nn, Tensor





              

InputsType = Union[Tensor, tuple[Tensor, ...]]

                                                                                   

GetterReturnType = tuple[Callable[..., Tensor], InputsType]

GetterType = Callable[[torch.device], GetterReturnType]

                                                       

VType = Union[None, Tensor, tuple[Tensor, ...]]

                                                                                    

                                                                                                      

TimingResultType = dict[str, dict[str, tuple[float, ...]]]





                                          

                                                                                

                                                               

def _del_nested_attr(obj: nn.Module, names: list[str]) -> None:

    

    if len(names) == 1:

        delattr(obj, names[0])

    else:

        _del_nested_attr(getattr(obj, names[0]), names[1:])





def _set_nested_attr(obj: nn.Module, names: list[str], value: Tensor) -> None:

    

    if len(names) == 1:

        setattr(obj, names[0], value)

    else:

        _set_nested_attr(getattr(obj, names[0]), names[1:], value)





def extract_weights(mod: nn.Module) -> tuple[tuple[Tensor, ...], list[str]]:

    

    orig_params = tuple(mod.parameters())

                                            

    names = []

    for name, p in list(mod.named_parameters()):

        _del_nested_attr(mod, name.split("."))

        names.append(name)



                                                         

    params = tuple(p.detach().requires_grad_() for p in orig_params)

    return params, names





def load_weights(mod: nn.Module, names: list[str], params: tuple[Tensor, ...]) -> None:

    

    for name, p in zip(names, params):

        _set_nested_attr(mod, name.split("."), p)





                                                      

def to_markdown_table(

    res: TimingResultType, header: Optional[tuple[str, ...]] = None

) -> str:

    if header is None:

        header = ("model", "task", "mean", "var")

    out = ""



    def write_line(*args):

        nonlocal out

        out += f"| {' | '.join(str(a) for a in args)} |\n"



                              

    write_line(*header)

    write_line(*["--"] * len(header))

    for model, tasks in res.items():

        for task, line in tasks.items():

            write_line(*(model, task) + line)



    return out





def from_markdown_table(data: str) -> TimingResultType:

    out = data.strip().split("\n")

    out = out[2:]                           



    res: TimingResultType

    res = defaultdict(defaultdict)



    for line in out:

        model, task, mean, var = (f.strip() for f in line.strip().split("|") if f)

        res[model][task] = (float(mean), float(var))



    return res





def check_for_functorch():

    try:

        import functorch              



        return True

    except ImportError:

        return False

