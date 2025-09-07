



from concurrent.futures import Future

from typing import Any





def wrap_future(original_result: Any) -> Future[None]:

    

    masked_future: Future[None] = Future()



    if isinstance(original_result, Future):



        def on_complete(_: Future[Any]) -> None:

            try:

                original_result.result()

                masked_future.set_result(None)

            except Exception as e:

                masked_future.set_exception(e)



        original_result.add_done_callback(on_complete)

    else:

                                                    

        masked_future.set_result(None)



    return masked_future

