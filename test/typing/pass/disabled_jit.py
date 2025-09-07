from enum import Enum

from typing import TypeVar

from typing_extensions import assert_never, assert_type, ParamSpec



import pytest



from torch import jit, nn, ScriptDict, ScriptFunction, ScriptList





P = ParamSpec("P")

R = TypeVar("R", covariant=True)





class Color(Enum):

    RED = 1

    GREEN = 2

    BLUE = 3





             

assert_type(jit.script(Color), type[Color])



            

assert_type(jit.script({1: 1}), ScriptDict)



            

assert_type(jit.script([0]), ScriptList)



              

scripted_module = jit.script(nn.Linear(2, 2))

assert_type(scripted_module, jit.RecursiveScriptModule)



               

                                                        

                                                   

relu: ScriptFunction = jit.script(nn.functional.relu)



                              

with pytest.raises(RuntimeError):

    assert_never(jit.script(nn.Linear))

