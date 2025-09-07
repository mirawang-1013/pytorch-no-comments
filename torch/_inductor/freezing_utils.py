import contextlib

import threading

from collections.abc import Generator

from typing import Any



import torch





_TLS = threading.local()





def _freezing_active() -> bool:

    return getattr(_TLS, "freezing_active", False)





@contextlib.contextmanager

def enter_freezing() -> Generator[Any, None, None]:

    

    prev = _freezing_active()

    _TLS.freezing_active = True

    try:

        yield

    finally:

        _TLS.freezing_active = prev





def record_has_frozen_params(gm: torch.fx.GraphModule) -> None:

    

    gm._has_frozen_params = True                            





def has_frozen_params(gm: torch.fx.GraphModule) -> bool:

    

    return getattr(gm, "_has_frozen_params", False)





def maybe_set_is_frozen_param(t: torch.Tensor) -> None:

    

    if _freezing_active():

        t._is_frozen_param = True                              





def is_frozen_param(t: torch.Tensor) -> bool:

    

    return getattr(t, "_is_frozen_param", False)

