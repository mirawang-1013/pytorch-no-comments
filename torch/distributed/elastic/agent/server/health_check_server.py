                      



                                                  

                      

 

                                                                       

                                                         



from typing import Callable



from torch.distributed.elastic.utils.logging import get_logger





log = get_logger(__name__)



__all__ = ["HealthCheckServer", "create_healthcheck_server"]





class HealthCheckServer:

    



    _alive_callback: Callable[[], int]

    _port: int

    _timeout: int



    def __init__(

        self, alive_callback: Callable[[], int], port: int, timeout: int

    ) -> None:

        self._alive_callback = alive_callback

        self._port = port

        self._timeout = timeout



    def start(self) -> None:

        

        log.warning("No health check server started")



    def stop(self) -> None:

        

        log.info("Stopping noop health check server.")





def create_healthcheck_server(

    alive_callback: Callable[[], int],

    port: int,

    timeout: int,

) -> HealthCheckServer:

    

    return HealthCheckServer(alive_callback, port, timeout)

