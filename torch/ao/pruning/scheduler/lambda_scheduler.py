import warnings

from typing import Callable, Union



from torch.ao.pruning.sparsifier.base_sparsifier import BaseSparsifier



from .base_scheduler import BaseScheduler





__all__ = ["LambdaSL"]





class LambdaSL(BaseScheduler):

    



    def __init__(

        self,

        sparsifier: BaseSparsifier,

        sl_lambda: Union[Callable[[int], float], list[Callable[[int], float]]],

        last_epoch: int = -1,

        verbose: bool = False,

    ) -> None:

        self.sparsifier = sparsifier



        if not isinstance(sl_lambda, list) and not isinstance(sl_lambda, tuple):

            self.sl_lambdas = [sl_lambda] * len(sparsifier.groups)

        else:

            if len(sl_lambda) != len(sparsifier.groups):

                raise ValueError(

                    f"Expected {len(sparsifier.groups)} lr_lambdas, but got {len(sl_lambda)}"

                )

            self.sl_lambdas = list(sl_lambda)

        super().__init__(sparsifier, last_epoch, verbose)                                 



    def get_sl(self) -> list[float]:

        if not self._get_sl_called_within_step:

            warnings.warn(

                "To get the last sparsity level computed by the scheduler, "

                "please use `get_last_sl()`."

            )

        return [

            base_sl * lmbda(self.last_epoch)

            for lmbda, base_sl in zip(self.sl_lambdas, self.base_sl)

        ]

