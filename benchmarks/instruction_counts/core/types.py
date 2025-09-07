



                     



from typing import Optional, Union



from core.api import AutoLabels, GroupedBenchmark, TimerArgs





                                                                               

                                                                               

                                                                               

""" (There is a TL;DR at the end for ad-hoc benchmarks.)
The end state for representing a benchmark is:
  ```
  Tuple[
      Tuple[
          Tuple[str, ...],      # Primary key
          core.api.AutoLabels,  # Secondary key
          core.api.TimerArgs,   # Value
      ],
      ...
  ]
  ```

For example:
  ```
  [
      (("pointwise", "add"), AutoLabels(..., Language.PYTHON), TimerArgs(...)),
      (("pointwise", "add"), AutoLabels(..., Language.CPP), TimerArgs(...)),
      ...
  ]
  ```

However, such a flat list is somewhat tedious to maintain (and read), because
there is significant duplication in the key structure. So instead, we would
like to define something like:
  ```
  {
      "pointwise" : {
          "add": {
              None: GroupedStmts(...),
              "with alpha": GroupedStmts(...),
          },
          "mul": GroupedStmts(...),
      },
      "matmul": GroupedStmts(...),
  }
  ```
and then parse out a flat representation. The type declarations below are
simply formalizing the structure of nested dictionaries with string or tuple
of string keys.

TL;DR
    If you only care about writing an ad-hoc benchmark for a PR, just use a
    flat dictionary and everything will work. For example:
    ```
    {
        "case 0": TimerArgs(...),
        "case 1": TimerArgs(...),
        "case 2": GroupedStmts(...),
        ...
    }
    ```
"""



                                                                         

                                                                  

Label = tuple[str, ...]

_Label = Union[Label, Optional[str]]



_Value = Union[

    Union[TimerArgs, GroupedBenchmark],

    dict[_Label, "_Value"],

]



Definition = dict[_Label, _Value]



                                                                           

                                                                           

           

FlatIntermediateDefinition = dict[Label, Union[TimerArgs, GroupedBenchmark]]



                      

FlatDefinition = tuple[tuple[Label, AutoLabels, TimerArgs], ...]

