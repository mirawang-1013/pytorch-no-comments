                          

import logging

from functools import wraps

from inspect import unwrap

from typing import Callable, Optional





logger = logging.getLogger(__name__)



__all__ = [

    "PassManager",

    "inplace_wrapper",

    "log_hook",

    "loop_pass",

    "this_before_that_pass_constraint",

    "these_before_those_pass_constraint",

]





                                                                           

                              

def inplace_wrapper(fn: Callable) -> Callable:

    



    @wraps(fn)

    def wrapped_fn(gm):

        fn(gm)

        return gm



    return wrapped_fn





def log_hook(fn: Callable, level=logging.INFO) -> Callable:

    



    @wraps(fn)

    def wrapped_fn(gm):

        val = fn(gm)

        logger.log(level, "Ran pass %s\t Return value: %s", fn, val)

        return val



    return wrapped_fn





def loop_pass(

    base_pass: Callable,

    n_iter: Optional[int] = None,

    predicate: Optional[Callable] = None,

):

    

    assert (n_iter is not None) ^ (predicate is not None), (

        "Exactly one of `n_iter`or `predicate` must be specified."

    )



    @wraps(base_pass)

    def new_pass(source):

        output = source

        if n_iter is not None and n_iter > 0:

            for _ in range(n_iter):

                output = base_pass(output)

        elif predicate is not None:

            while predicate(output):

                output = base_pass(output)

        else:

            raise RuntimeError(

                f"loop_pass must be given positive int n_iter (given "

                f"{n_iter}) xor predicate (given {predicate})"

            )

        return output



    return new_pass





                            

 

                                                                             

                                                                     

def _validate_pass_schedule_constraint(

    constraint: Callable[[Callable, Callable], bool], passes: list[Callable]

):

    for i, a in enumerate(passes):

        for j, b in enumerate(passes[i + 1 :]):

            if constraint(a, b):

                continue

            raise RuntimeError(

                f"pass schedule constraint violated. Expected {a} before {b}"

                f" but found {a} at index {i} and {b} at index{j} in pass"

                f" list."

            )





def this_before_that_pass_constraint(this: Callable, that: Callable):

    



    def depends_on(a: Callable, b: Callable):

        return a != that or b != this



    return depends_on





def these_before_those_pass_constraint(these: Callable, those: Callable):

    



    def depends_on(a: Callable, b: Callable):

        return unwrap(a) != those or unwrap(b) != these



    return depends_on





class PassManager:

    



    passes: list[Callable]

    constraints: list[Callable]

    _validated: bool = False



    def __init__(

        self,

        passes=None,

        constraints=None,

    ):

        self.passes = passes or []

        self.constraints = constraints or []



    @classmethod

    def build_from_passlist(cls, passes):

        pm = PassManager(passes)

                                                               

        return pm



    def add_pass(self, _pass: Callable):

        self.passes.append(_pass)

        self._validated = False



    def add_constraint(self, constraint):

        self.constraints.append(constraint)

        self._validated = False



    def remove_pass(self, _passes: list[str]):

        if _passes is None:

            return

        passes_left = [ps for ps in self.passes if ps.__name__ not in _passes]

        self.passes = passes_left

        self._validated = False



    def replace_pass(self, _target, _replacement):

        passes_left = []

        for ps in self.passes:

            if ps.__name__ == _target.__name__:

                passes_left.append(_replacement)

            else:

                passes_left.append(ps)

        self.passes = passes_left

        self._validated = False



    def validate(self):

        

        if self._validated:

            return

        for constraint in self.constraints:

            _validate_pass_schedule_constraint(constraint, self.passes)

        self._validated = True



    def __call__(self, source):

        self.validate()

        out = source

        for _pass in self.passes:

            out = _pass(out)

        return out

