                          

                                                  

                      

 

                                                                       

                                                         



import socket

from abc import ABC, abstractmethod

from dataclasses import dataclass

from typing import Any, Callable, ClassVar, Optional



from torch.distributed import Store

from torch.distributed.elastic.utils.distributed import get_free_port





__all__ = [

    "RendezvousClosedError",

    "RendezvousConnectionError",

    "RendezvousError",

    "RendezvousGracefulExitError",

    "RendezvousHandler",

    "RendezvousHandlerCreator",

    "RendezvousHandlerRegistry",

    "RendezvousInfo",

    "RendezvousParameters",

    "RendezvousStateError",

    "RendezvousStoreInfo",

    "RendezvousTimeoutError",

    "rendezvous_handler_registry",

]





class RendezvousError(Exception):

    





class RendezvousClosedError(RendezvousError):

    





class RendezvousTimeoutError(RendezvousError):

    





class RendezvousConnectionError(RendezvousError):

    





class RendezvousStateError(RendezvousError):

    





class RendezvousGracefulExitError(RendezvousError):

    





@dataclass

class RendezvousStoreInfo:

    



    MASTER_ADDR_KEY: ClassVar[str] = "MASTER_ADDR"

    MASTER_PORT_KEY: ClassVar[str] = "MASTER_PORT"

    master_addr: str

    master_port: int



    @staticmethod

    def build(

        rank: int,

        store: Store,

        local_addr: Optional[str],

        server_port: Optional[int] = None,

    ) -> "RendezvousStoreInfo":

        

                                            

        if rank == 0:

            addr = local_addr or socket.getfqdn()

                                                                        

            port = server_port or get_free_port()

            store.set(

                RendezvousStoreInfo.MASTER_ADDR_KEY,

                addr.encode(encoding="UTF-8"),                          

            )

            store.set(

                RendezvousStoreInfo.MASTER_PORT_KEY,

                str(port).encode(encoding="UTF-8"),                          

            )



        addr = store.get(RendezvousStoreInfo.MASTER_ADDR_KEY).decode(encoding="UTF-8")

        port = int(

            store.get(RendezvousStoreInfo.MASTER_PORT_KEY).decode(encoding="UTF-8")

        )

        return RendezvousStoreInfo(master_addr=addr, master_port=port)





class RendezvousInfo:

    



    def __init__(

        self,

        store: Store,

        rank: int,

        world_size: int,

        bootstrap_store_info: RendezvousStoreInfo,

    ):

        self._store = store

        self._rank = rank

        self._world_size = world_size

        self._bootstrap_store_info = bootstrap_store_info



    @property

    def store(self) -> Store:

        

        return self._store



    @property

    def rank(self) -> int:

        

        return self._rank



    @property

    def world_size(self) -> int:

        

        return self._world_size



    @property

    def bootstrap_store_info(self) -> Optional[RendezvousStoreInfo]:

        

        return self._bootstrap_store_info





class RendezvousHandler(ABC):

    



    @abstractmethod

    def get_backend(self) -> str:

        



    @property

    def use_agent_store(self) -> bool:

        

        return False



    @abstractmethod

    def next_rendezvous(self) -> RendezvousInfo:

        



    @abstractmethod

    def is_closed(self) -> bool:

        



    @abstractmethod

    def set_closed(self):

        



    @abstractmethod

    def num_nodes_waiting(self) -> int:

        



    @abstractmethod

    def get_run_id(self) -> str:

        



    @abstractmethod

    def shutdown(self) -> bool:

        





class RendezvousParameters:

    



    def __init__(

        self,

        backend: str,

        endpoint: str,

        run_id: str,

        min_nodes: int,

        max_nodes: int,

        local_addr: Optional[str] = None,

        **kwargs,

    ):

        if not backend:

            raise ValueError("The rendezvous backend name must be a non-empty string.")



        if min_nodes < 1:

            raise ValueError(

                f"The minimum number of rendezvous nodes ({min_nodes}) must be greater than zero."

            )

        if max_nodes < min_nodes:

            raise ValueError(

                f"The maximum number of rendezvous nodes ({max_nodes}) must be greater than or "

                f"equal to the minimum number of rendezvous nodes ({min_nodes})."

            )



        self.backend = backend

        self.endpoint = endpoint

        self.run_id = run_id

        self.min_nodes = min_nodes

        self.max_nodes = max_nodes

        self.config = kwargs

        self.local_addr = local_addr



    def get(self, key: str, default: Any = None) -> Any:

        

        return self.config.get(key, default)



    def get_as_bool(self, key: str, default: Optional[bool] = None) -> Optional[bool]:

        

        value = self.get(key, default)

        if value is None or isinstance(value, bool):

            return value

        if isinstance(value, int):

            if value == 1:

                return True

            if value == 0:

                return False

        elif isinstance(value, str):

            if value.lower() in ["1", "true", "t", "yes", "y"]:

                return True

            if value.lower() in ["0", "false", "f", "no", "n"]:

                return False

        raise ValueError(

            f"The rendezvous configuration option '{key}' does not represent a valid boolean value."

        )



    def get_as_int(self, key: str, default: Optional[int] = None) -> Optional[int]:

        

        value = self.get(key, default)

        if value is None:

            return value

        try:

            return int(value)

        except ValueError as e:

            raise ValueError(

                f"The rendezvous configuration option '{key}' does not represent a valid integer "

                "value."

            ) from e





RendezvousHandlerCreator = Callable[[RendezvousParameters], RendezvousHandler]





class RendezvousHandlerRegistry:

    



    _registry: dict[str, RendezvousHandlerCreator]



    def __init__(self) -> None:

        self._registry = {}



    def register(self, backend: str, creator: RendezvousHandlerCreator) -> None:

        

        if not backend:

            raise ValueError("The rendezvous backend name must be a non-empty string.")



        current_creator: Optional[RendezvousHandlerCreator]

        try:

            current_creator = self._registry[backend]

        except KeyError:

            current_creator = None



        if current_creator is not None and current_creator != creator:

            raise ValueError(

                f"The rendezvous backend '{backend}' cannot be registered with '{creator}' as it "

                f"is already registered with '{current_creator}'."

            )



        self._registry[backend] = creator



    def create_handler(self, params: RendezvousParameters) -> RendezvousHandler:

        

        try:

            creator = self._registry[params.backend]

        except KeyError as e:

            raise ValueError(

                f"The rendezvous backend '{params.backend}' is not registered. Did you forget "

                f"to call `{self.register.__name__}`?"

            ) from e



        handler = creator(params)



                               

        if handler.get_backend() != params.backend:

            raise RuntimeError(

                f"The rendezvous backend '{handler.get_backend()}' does not match the requested "

                f"backend '{params.backend}'."

            )



        return handler





                                                                              

                      

rendezvous_handler_registry = RendezvousHandlerRegistry()

