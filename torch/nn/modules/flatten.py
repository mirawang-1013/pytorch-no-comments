                          

from typing import Union



from torch import Tensor

from torch.types import _size



from .module import Module





__all__ = ["Flatten", "Unflatten"]





class Flatten(Module):

    



    __constants__ = ["start_dim", "end_dim"]

    start_dim: int

    end_dim: int



    def __init__(self, start_dim: int = 1, end_dim: int = -1) -> None:

        super().__init__()

        self.start_dim = start_dim

        self.end_dim = end_dim



    def forward(self, input: Tensor) -> Tensor:

        

        return input.flatten(self.start_dim, self.end_dim)



    def extra_repr(self) -> str:

        

        return f"start_dim={self.start_dim}, end_dim={self.end_dim}"





class Unflatten(Module):

    



    NamedShape = tuple[tuple[str, int]]



    __constants__ = ["dim", "unflattened_size"]

    dim: Union[int, str]

    unflattened_size: Union[_size, NamedShape]



    def __init__(

        self, dim: Union[int, str], unflattened_size: Union[_size, NamedShape]

    ) -> None:

        super().__init__()



        if isinstance(dim, int):

            self._require_tuple_int(unflattened_size)

        elif isinstance(dim, str):

            self._require_tuple_tuple(unflattened_size)

        else:

            raise TypeError("invalid argument type for dim parameter")



        self.dim = dim

        self.unflattened_size = unflattened_size



    def _require_tuple_tuple(self, input) -> None:

        if isinstance(input, tuple):

            for idx, elem in enumerate(input):

                if not isinstance(elem, tuple):

                    raise TypeError(

                        "unflattened_size must be tuple of tuples, "

                        + f"but found element of type {type(elem).__name__} at pos {idx}"

                    )

            return

        raise TypeError(

            "unflattened_size must be a tuple of tuples, "

            + f"but found type {type(input).__name__}"

        )



    def _require_tuple_int(self, input) -> None:

        if isinstance(input, (tuple, list)):

            for idx, elem in enumerate(input):

                if not isinstance(elem, int):

                    raise TypeError(

                        "unflattened_size must be tuple of ints, "

                        + f"but found element of type {type(elem).__name__} at pos {idx}"

                    )

            return

        raise TypeError(

            f"unflattened_size must be a tuple of ints, but found type {type(input).__name__}"

        )



    def forward(self, input: Tensor) -> Tensor:

        

        return input.unflatten(self.dim, self.unflattened_size)



    def extra_repr(self) -> str:

        

        return f"dim={self.dim}, unflattened_size={self.unflattened_size}"

