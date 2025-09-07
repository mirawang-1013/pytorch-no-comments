from __future__ import annotations



from typing import Any, TYPE_CHECKING



import torch





if TYPE_CHECKING:

    from types import TracebackType





def is_available() -> bool:

    return hasattr(torch._C, "_dist_autograd_init")





if is_available() and not torch._C._dist_autograd_init():

    raise RuntimeError("Failed to initialize torch.distributed.autograd")



if is_available():

    from torch._C._distributed_autograd import (

        _current_context,

        _get_debug_info,

        _get_max_id,

        _init,

        _is_valid_context,

        _new_context,

        _release_context,

        _retrieve_context,

        backward,

        DistAutogradContext,

        get_gradients,

    )



__all__ = ["context", "is_available"]





class context:

    



    def __enter__(self) -> int:

        self.autograd_context = _new_context()

        return self.autograd_context._context_id()



    def __exit__(

        self,

        exc_type: type[BaseException] | None,

        exc_value: BaseException | None,

        traceback: TracebackType | None,

    ) -> None:

        _release_context(self.autograd_context._context_id())

