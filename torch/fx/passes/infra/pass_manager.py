                          

import inspect

import logging

from functools import wraps

from queue import Queue

from typing import Callable



import torch.nn as nn

from torch.fx._compatibility import compatibility

from torch.fx.graph_module import GraphModule

from torch.fx.passes.infra.pass_base import PassResult





logger = logging.getLogger(__name__)

logger.setLevel(logging.WARNING)



__all__ = ["pass_result_wrapper", "this_before_that_pass_constraint", "PassManager"]





@compatibility(is_backward_compatible=False)

def pass_result_wrapper(fn: Callable) -> Callable:

    

    if fn is None:

        return None



    @wraps(fn)

    def wrapped_fn(gm):

        res = fn(gm)

        if res is None:

            return PassResult(gm, True)

        if isinstance(res, PassResult):

            return res

        elif isinstance(res, nn.Module):

            return PassResult(res, True)



    if not inspect.isfunction(fn):

        wrapped_fn.__name__ = type(fn).__name__



    return wrapped_fn





def _validate_pass_schedule_constraint(

    constraint: Callable[[Callable, Callable], bool], passes: list[Callable]

) -> None:

    for i, a in enumerate(passes):

        for j, b in enumerate(passes[i + 1 :]):

            if constraint(a, b):

                continue

            raise RuntimeError(

                f"pass schedule constraint violated. Expected {a} before {b}"

                f" but found {a} at index {i} and {b} at index{j} in pass"

                f" list."

            )





def _topological_sort_passes(

    passes: list[Callable], constraints: list[Callable]

) -> list[Callable]:

    

    if len(constraints) == 0:

        return passes



                                                              

    graph: dict[Callable, list[Callable]] = {p: [] for p in passes}

    indegree_map: dict[Callable, int] = dict.fromkeys(passes, 0)

    candidates: Queue = Queue()

    for a in passes:

        for b in passes:

            if a == b:

                continue



            for constraint in constraints:

                if not constraint(a, b):

                    graph[b].append(a)

                    indegree_map[a] += 1



        if indegree_map[a] == 0:

            candidates.put(a)



    visited: dict[Callable, bool] = dict.fromkeys(passes, False)

    sorted_passes: list[Callable] = []



    while not candidates.empty():

        p = candidates.get()

        sorted_passes.append(p)

        visited[p] = True



        for n in graph[p]:

            if not visited[n]:

                indegree_map[n] -= 1

                if indegree_map[n] == 0:

                    candidates.put(n)



                                                                  

    cycle_passes = list(filter(lambda p: indegree_map[p] != 0, indegree_map.keys()))

    if len(cycle_passes) != 0:

        error = (

            f"Circular dependency detected within the following passes: {cycle_passes}"

        )

        raise RuntimeError(error)



    return sorted_passes





@compatibility(is_backward_compatible=False)

def this_before_that_pass_constraint(this: Callable, that: Callable) -> Callable:

    



    def depends_on(a: Callable, b: Callable):

        return a != that or b != this



    return depends_on





@compatibility(is_backward_compatible=False)

class PassManager:

    



    passes: list[Callable[[nn.Module], PassResult]]

    constraints: list[Callable[[Callable, Callable], bool]]

    _validated: bool = False

    steps: int = 1



    def __init__(

        self,

        passes=None,

        constraints=None,

        steps=None,

        run_checks_after_each_pass: bool = False,

        suppress_check_failures: bool = False,

    ):

        self.passes = passes or []

        self.constraints = constraints or []

        if steps:

            self.steps = steps



        self.run_checks_after_each_pass = run_checks_after_each_pass

        self.suppress_check_failures = suppress_check_failures



    def add_pass(self, _pass: Callable):

        

        self.passes.append(_pass)

        self._validated = False



    def add_constraint(self, constraint: Callable):

        

        self.constraints.append(constraint)

        self._validated = False



    def validate_constraints(self):

        

        if self._validated:

            return

        for constraint in self.constraints:

            _validate_pass_schedule_constraint(constraint, self.passes)

        self._validated = True



    def solve_constraints(self):

        

        self.passes = _topological_sort_passes(self.passes, self.constraints)

        self._validated = True



    def add_checks(self, check: Callable) -> None:

        

        sig = inspect.signature(check)



        if len(list(sig.parameters.values())) != 1:

            raise TypeError(

                "PassManager check function should only take in one variable, a module"

            )



        setattr(self, "check", check)              



    def check(self, module: nn.Module) -> None:

        pass



    def __call__(self, module: nn.Module) -> PassResult:

        

                                                   

        if not self._validated:

            self.solve_constraints()



                                

        self.check(module)



                                                                                

                  

        overall_modified = False

        for _ in range(self.steps):

            modified = False



                                                       

            for i, fn in enumerate(self.passes):

                fn_name = fn.__name__ if inspect.isfunction(fn) else type(fn).__name__

                logger.debug("Running pass '%s'", fn_name)



                try:

                    res = fn(module)



                    if not isinstance(res, PassResult) and not hasattr(

                        res, "graph_module"

                    ):

                        raise TypeError(

                            f"The result of the pass {fn_name} should be type PassResult."

                            + "Please wrap it with pass_result_wrapper()"

                        )

                    module = res.graph_module

                    modified = modified or res.modified



                    if isinstance(module, GraphModule):

                        logger.debug("Graph after pass '%s': %s", fn_name, module.graph)

                        module.recompile()



                                            

                    if self.run_checks_after_each_pass:

                        self.check(module)



                except Exception as e:

                    prev_pass_names = [

                        p.__name__ if inspect.isfunction(p) else type(p).__name__

                        for p in self.passes[:i]

                    ]

                    msg = f"An error occurred when running the '{fn_name}' pass after the following passes: {prev_pass_names}"

                    raise Exception(msg) from e                



                                                                                   

            overall_modified = overall_modified or modified

            if not modified:

                break



        return PassResult(module, overall_modified)

