                                   

                                                



from typing import Union, List



ann = Union[List[str], int]



                                  

class A: ...



A.__module__ = 'testModule.typing'

A.__qualname__ = 'A'



ann1 = Union[List[A], int]

