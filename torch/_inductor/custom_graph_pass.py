import hashlib

from abc import ABC, abstractmethod

from functools import lru_cache

from typing import Any, Callable, Optional, Union

from typing_extensions import TypeAlias



import torch.fx.graph





class CustomGraphPass(ABC):

    



    @abstractmethod

    def __call__(self, graph: torch.fx.graph.Graph) -> None:

        



    @abstractmethod

    def uuid(self) -> Optional[Any]:

        





class CustomGraphModulePass(ABC):

    



    @abstractmethod

    def __call__(self, gm: torch.fx.GraphModule) -> None:

        



    @abstractmethod

    def uuid(self) -> Optional[Any]:

        





CustomGraphPassType: TypeAlias = Optional[

    Union[CustomGraphPass, Callable[[torch.fx.graph.Graph], None]]

]





@lru_cache(1)

def get_hash_for_files(paths: tuple[str], extra: str = "") -> bytes:

    

    hasher = hashlib.sha256()

    hasher.update(extra.encode("utf-8"))

    for path in paths:

        with open(path, "rb") as f:

            hasher.update(path.encode("utf-8"))

            hasher.update(f.read())

    return hasher.digest()

