from __future__ import annotations



import threading

from contextlib import contextmanager

from typing import TYPE_CHECKING





if TYPE_CHECKING:

    from collections.abc import Iterator





                                                                      

              

 

                                                                    

                                                             

                                                             

                                                                 

                                                                 

                                                               

                                                                       

                             





class Locals(threading.local):

    use_const_ref_for_mutable_tensors: bool | None = None

    use_ilistref_for_tensor_lists: bool | None = None





_locals = Locals()





def use_const_ref_for_mutable_tensors() -> bool:

    assert _locals.use_const_ref_for_mutable_tensors is not None, (

        "need to initialize local.use_const_ref_for_mutable_tensors with "

        "local.parametrize"

    )

    return _locals.use_const_ref_for_mutable_tensors





def use_ilistref_for_tensor_lists() -> bool:

    assert _locals.use_ilistref_for_tensor_lists is not None, (

        "need to initialize local.use_ilistref_for_tensor_lists with local.parametrize"

    )

    return _locals.use_ilistref_for_tensor_lists





@contextmanager

def parametrize(

    *, use_const_ref_for_mutable_tensors: bool, use_ilistref_for_tensor_lists: bool

) -> Iterator[None]:

    old_use_const_ref_for_mutable_tensors = _locals.use_const_ref_for_mutable_tensors

    old_use_ilistref_for_tensor_lists = _locals.use_ilistref_for_tensor_lists

    try:

        _locals.use_const_ref_for_mutable_tensors = use_const_ref_for_mutable_tensors

        _locals.use_ilistref_for_tensor_lists = use_ilistref_for_tensor_lists

        yield

    finally:

        _locals.use_const_ref_for_mutable_tensors = (

            old_use_const_ref_for_mutable_tensors

        )

        _locals.use_ilistref_for_tensor_lists = old_use_ilistref_for_tensor_lists

