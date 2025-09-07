



from typing import Any



from torch._dynamo import register_backend

from torch._dynamo.utils import dynamo_timed





@register_backend

def inductor(*args: Any, **kwargs: Any) -> Any:

    with dynamo_timed("inductor_import", log_pt2_compile_event=True):

                                                                                  

                                                                                    

                      

        from torch._inductor.async_compile import maybe_warm_pool



        maybe_warm_pool()



        from torch._inductor.compile_fx import compile_fx



    return compile_fx(*args, **kwargs)

