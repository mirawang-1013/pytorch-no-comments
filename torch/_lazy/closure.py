                          

import os

import threading

from queue import Empty as EmptyQueue, Queue



from torch._lazy.device_context import get_device_context





class ClosureHandler:

    def __init__(self) -> None:

        pass



    def run(self, closure):

        

        closure()



    def __call__(self, closures):

        for closure in closures:

            self.run(closure)





class AsyncClosureHandler(ClosureHandler):

    



    def __init__(self, max_queue_size=100):

        super().__init__()

        self._closure_queue: Queue = Queue(

            int(os.environ.get("LTC_MAX_ASYNC_QUEUE", max_queue_size))

        )

        self._closure_exception: Queue = Queue()

        self._closure_lock = threading.Lock()

        self._closure_event_loop_finished = threading.Event()

        self._closure_event_loop = None



    def start_event_loop(self):

        

        if self._closure_event_loop is None:



            def event_loop():

                                                                                

                while True:

                    try:

                        closure = self._closure_queue.get(block=True, timeout=3)

                        closure()

                        self._closure_queue.task_done()

                    except EmptyQueue:

                        with self._closure_lock:

                            if self._closure_queue.empty():

                                self._closure_event_loop_finished.set()

                                return

                    except Exception as e:

                        self._closure_exception.put(e)

                        return



            self._closure_event_loop = threading.Thread(target=event_loop)

            self._closure_event_loop.start()



    def run(self, closure):

        with self._closure_lock:

            self._closure_queue.put(closure, block=True)

            if (

                self._closure_event_loop is None

                or not self._closure_event_loop.is_alive()

            ):

                try:

                    e = self._closure_exception.get(block=False)

                    raise RuntimeError(

                        "Cannot run asynchronous closure due to previously raised exception"

                    ) from e

                except EmptyQueue:

                    self._closure_event_loop = None

                    self.start_event_loop()





def add_step_closure(closure, args=(), run_async=False):

    

    devctx = get_device_context()

    closures_type = "async_step_closures" if run_async else "step_closures"

    step_closures = getattr(devctx, closures_type, None)

    if step_closures is None:

        step_closures = []

        setattr(devctx, closures_type, step_closures)

    step_closures.append(lambda a=args: closure(*a))





def run_step_closures():

    devctx = get_device_context()

    async_step_closures = getattr(devctx, "async_step_closures", None)

    if async_step_closures is not None:

        devctx.async_step_closures = []                              

        async_closure_handler = getattr(devctx, "async_closure_handler", None)

        if async_closure_handler is None:

            async_closure_handler = AsyncClosureHandler()

            devctx.async_closure_handler = async_closure_handler                              

        async_closure_handler(async_step_closures)



    step_closures = getattr(devctx, "step_closures", None)

    if step_closures is not None:

        devctx.step_closures = []                              

        closure_handler = getattr(devctx, "closure_handler", None)

        if closure_handler is None:

            closure_handler = ClosureHandler()

            devctx.closure_handler = closure_handler                              

        closure_handler(step_closures)

    return devctx

