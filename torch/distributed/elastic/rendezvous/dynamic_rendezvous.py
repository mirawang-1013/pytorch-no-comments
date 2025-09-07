                          

                                                  

                      

 

                                                                       

                                                         



import inspect

import logging

import os

import pickle

import socket

import threading

import time

import weakref

from abc import ABC, abstractmethod

from dataclasses import dataclass

from datetime import datetime, timedelta, timezone

from enum import Enum

from typing import Any, Callable, Optional



import torch.distributed as dist

from torch.distributed import Store

from torch.distributed.elastic.events import construct_and_record_rdzv_event, NodeState



from .api import (

    RendezvousClosedError,

    RendezvousError,

    RendezvousGracefulExitError,

    RendezvousHandler,

    RendezvousInfo,

    RendezvousParameters,

    RendezvousStateError,

    RendezvousStoreInfo,

    RendezvousTimeoutError,

)

from .utils import _delay, _PeriodicTimer





__all__ = [

    "RendezvousBackend",

    "RendezvousTimeout",

    "RendezvousSettings",

    "DynamicRendezvousHandler",

    "create_handler",

]



logger = logging.getLogger(__name__)





def get_method_name(depth=2):

    if len(inspect.stack()) > depth:

        return inspect.stack()[depth].function

    return "no_method_name"





Token = Any

"""Represent an opaque fencing token used by the rendezvous backend."""





class RendezvousBackend(ABC):

    



    @property

    @abstractmethod

    def name(self) -> str:

        



    @abstractmethod

    def get_state(self) -> Optional[tuple[bytes, Token]]:

        



    @abstractmethod

    def set_state(

        self, state: bytes, token: Optional[Token] = None

    ) -> Optional[tuple[bytes, Token, bool]]:

        





class RendezvousTimeout:

    



    _ZERO = timedelta(0)



    _DEFAULT_TIMEOUTS = {

        "join": timedelta(seconds=600),

        "last_call": timedelta(seconds=30),

        "close": timedelta(seconds=30),

        "heartbeat": timedelta(seconds=5),

    }



    _join: timedelta

    _last_call: timedelta

    _close: timedelta

    _heartbeat: timedelta



    def __init__(

        self,

        join: Optional[timedelta] = None,

        last_call: Optional[timedelta] = None,

        close: Optional[timedelta] = None,

        heartbeat: Optional[timedelta] = None,

    ) -> None:

        self._set_timeouts(

            join=join, last_call=last_call, close=close, heartbeat=heartbeat

        )



    @property

    def join(self) -> timedelta:

        

        return self._join



    @property

    def last_call(self) -> timedelta:

        

        return self._last_call



    @property

    def close(self) -> timedelta:

        

        return self._close



    @property

    def heartbeat(self) -> timedelta:

        

        return self._heartbeat



    def _set_timeouts(self, **timeouts: Optional[timedelta]):

        for name, timeout in timeouts.items():

            if timeout is None:

                timeout = self._DEFAULT_TIMEOUTS[name]

            if timeout <= self._ZERO:

                raise ValueError(f"The {name} timeout ({timeout}) must be positive.")

            setattr(self, "_" + name, timeout)





@dataclass(repr=False, eq=False, frozen=True)

class RendezvousSettings:

    



    run_id: str

    min_nodes: int

    max_nodes: int

    timeout: RendezvousTimeout

    keep_alive_interval: timedelta

    keep_alive_max_attempt: int





@dataclass(eq=True, order=True, frozen=True)

class _NodeDesc:

    



    addr: str

    pid: int

    local_id: int



    def __repr__(self) -> str:

        return f"{self.addr}_{self.pid}_{self.local_id}"





class _NodeDescGenerator:

    



    _lock: threading.Lock

    _local_id: int



    def __init__(self) -> None:

        self._lock = threading.Lock()



                                                                      

        self._local_id = 0



    def generate(self, local_addr: Optional[str] = None) -> _NodeDesc:

                                                                                

                                                   

        with self._lock:

            local_id = self._local_id



            self._local_id += 1



        return _NodeDesc(local_addr or socket.getfqdn(), os.getpid(), local_id)





class _RendezvousState:

    



    round: int

    complete: bool

    deadline: Optional[datetime]

    closed: bool

    participants: dict[_NodeDesc, int]

    wait_list: set[_NodeDesc]

    redundancy_list: set[_NodeDesc]

    last_heartbeats: dict[_NodeDesc, datetime]



    def __init__(self) -> None:

        self.round = 0

        self.complete = False

        self.deadline = None

        self.closed = False

        self.participants = {}

        self.wait_list = set()

        self.redundancy_list = set()

        self.last_heartbeats = {}





def _remove_participant_epilogue(

    state: _RendezvousState, settings: RendezvousSettings

) -> None:

    if state.complete:

                                                                          

        if not state.participants:

            msg = "No participants left in the rendezvous, marking rendezvous as incomplete"

            logger.debug(msg)

            state.complete = False



            state.round += 1

    else:

        if len(state.participants) < settings.min_nodes:

            msg = (

                f"Number of participants {len(state.participants)}) less than"

                f"min_nodes {settings.min_nodes}, clearning deadline in state"

            )

            logger.debug(msg)

            state.deadline = None





class _RendezvousStateHolder(ABC):

    



    @property

    @abstractmethod

    def state(self) -> _RendezvousState:

        



    @abstractmethod

    def sync(self) -> Optional[bool]:

        



    @abstractmethod

    def mark_dirty(self) -> None:

        





class _BackendRendezvousStateHolder(_RendezvousStateHolder):

    



    _backend: RendezvousBackend

    _state: _RendezvousState

    _settings: RendezvousSettings

    _cache_duration: int

    _token: Token

    _dirty: bool

    _last_sync_time: float

    _dead_nodes: list[_NodeDesc]



    def __init__(

        self,

        backend: RendezvousBackend,

        settings: RendezvousSettings,

        cache_duration: int = 1,

    ) -> None:

        self._backend = backend

        self._state = _RendezvousState()

        self._settings = settings

        self._cache_duration = cache_duration

        self._token = None

        self._dirty = False

        self._last_sync_time = -1

        self._dead_nodes = []



    def _record(self, message: str, node_state: NodeState = NodeState.RUNNING):

        construct_and_record_rdzv_event(

            name=f"{self.__class__.__name__}.{get_method_name()}",

            run_id=self._settings.run_id,

            message=message,

            node_state=node_state,

        )



    @property

    def state(self) -> _RendezvousState:

        

        return self._state



    def sync(self) -> Optional[bool]:

        

        state_bits: Optional[bytes] = None



        token = None



        has_set: Optional[bool]



        if self._dirty:

            has_set = False



            state_bits = pickle.dumps(self._state)



            set_response = self._backend.set_state(state_bits, self._token)

            if set_response is not None:

                state_bits, token, has_set = set_response

        else:

            has_set = None



            if self._cache_duration > 0:

                                                                               

                                                                  

                if self._last_sync_time >= max(

                    time.monotonic() - self._cache_duration, 0

                ):

                    return None



            get_response = self._backend.get_state()

            if get_response is not None:

                state_bits, token = get_response



        if state_bits is not None:

            try:

                self._state = pickle.loads(state_bits)

            except pickle.PickleError as exc:

                raise RendezvousStateError(

                    "The rendezvous state is corrupt. See inner exception for details."

                ) from exc

        else:

            self._state = _RendezvousState()



        if has_set and self._dead_nodes and logger.isEnabledFor(logging.DEBUG):

            node_list = ", ".join(f"'{dead_node}'" for dead_node in self._dead_nodes)



            msg = (

                f"As part of the sync operation the node(s) {node_list} have been removed from the "

                f"rendezvous '{self._settings.run_id}' since they had no heartbeat."

            )

            self._record(message=msg)

            logger.debug(msg)



        self._token = token



        self._dirty = False



        self._last_sync_time = time.monotonic()



        self._sanitize()



        return has_set



    def _sanitize(self) -> None:

        state = self._state



        expire_time = datetime.now(timezone.utc) - (

            self._settings.keep_alive_interval * self._settings.keep_alive_max_attempt

        )



                                    

        self._dead_nodes = [

            node

            for node, last_heartbeat in state.last_heartbeats.items()

            if last_heartbeat < expire_time

        ]



        participant_removed = False



        for dead_node in self._dead_nodes:

            msg = f"Detected dead node '{dead_node}', removing it from the rendezvous"

            logger.debug(msg)

            del state.last_heartbeats[dead_node]



            try:

                del state.participants[dead_node]



                participant_removed = True

            except KeyError:

                pass



            try:

                state.wait_list.remove(dead_node)

            except KeyError:

                pass



            try:

                state.redundancy_list.remove(dead_node)

            except KeyError:

                pass



        if participant_removed:

                                                                         

                                                           

            _remove_participant_epilogue(state, self._settings)



    def mark_dirty(self) -> None:

        

        self._dirty = True





class _Action(Enum):

    



    KEEP_ALIVE = 1

    ADD_TO_PARTICIPANTS = 2

    ADD_TO_WAIT_LIST = 3

    ADD_TO_REDUNDANCY_LIST = 4

    REMOVE_FROM_PARTICIPANTS = 5

    REMOVE_FROM_WAIT_LIST = 6

    REMOVE_FROM_REDUNDANCY_LIST = 7

    MARK_RENDEZVOUS_COMPLETE = 8

    MARK_RENDEZVOUS_CLOSED = 9

    SYNC = 10

    ERROR_CLOSED = 11

    ERROR_TIMEOUT = 12

    FINISH = 13





class _RendezvousContext:

    



    node: _NodeDesc

    state: _RendezvousState

    settings: RendezvousSettings



    def __init__(

        self, node: _NodeDesc, state: _RendezvousState, settings: RendezvousSettings

    ) -> None:

        self.node = node

        self.state = state

        self.settings = settings





class _RendezvousOpExecutor(ABC):

    



    @abstractmethod

    def run(

        self,

        state_handler: Callable[[_RendezvousContext, float], _Action],

        deadline: float,

        update_deadline: Optional[Callable[[timedelta], float]] = None,

    ) -> None:

        





class _DistributedRendezvousOpExecutor(_RendezvousOpExecutor):

    



    _node: _NodeDesc

    _state: _RendezvousState

    _state_holder: _RendezvousStateHolder

    _settings: RendezvousSettings



    def __init__(

        self,

        node: _NodeDesc,

        state_holder: _RendezvousStateHolder,

        settings: RendezvousSettings,

    ) -> None:

        self._node = node

        self._state_holder = state_holder

        self._settings = settings



    def _record(self, message: str, node_state: NodeState = NodeState.RUNNING) -> None:

        construct_and_record_rdzv_event(

            name=f"{self.__class__.__name__}.{get_method_name()}",

            run_id=self._settings.run_id,

            message=message,

            node_state=node_state,

            hostname=self._node.addr,

            pid=self._node.pid,

            local_id=self._node.local_id,

        )



    def run(

        self,

        state_handler: Callable[[_RendezvousContext, float], _Action],

        deadline: float,

        update_deadline: Optional[Callable[[timedelta], float]] = None,

    ) -> None:

        

        action = None

        while action != _Action.FINISH:

                                                                                

                                                                              

                                                                        

            has_set = self._state_holder.sync()

            if has_set is not None:

                if has_set:

                    msg = (

                        f"The node '{self._node}' has successfully synced its local changes with "

                        f"other nodes in the rendezvous '{self._settings.run_id}'."

                    )

                else:

                    msg = (

                        f"The node '{self._node}' has a stale state and failed to sync its local "

                        f"changes with other nodes in the rendezvous '{self._settings.run_id}'."

                    )



                self._record(message=msg)

                logger.debug(msg)



            self._state = self._state_holder.state



            ctx = _RendezvousContext(self._node, self._state, self._settings)



                                                                             

                             

            action = state_handler(ctx, deadline)



            if action == _Action.FINISH:

                continue



            if action == _Action.ERROR_CLOSED:

                raise RendezvousClosedError



            if action == _Action.ERROR_TIMEOUT:

                raise RendezvousTimeoutError



            if action == _Action.SYNC:

                                                                            

                                                                    

                _delay(seconds=1)

            else:

                if action == _Action.KEEP_ALIVE:

                    self._keep_alive()

                elif action == _Action.ADD_TO_PARTICIPANTS:

                    self._add_to_participants()

                elif action == _Action.ADD_TO_WAIT_LIST:

                    self._add_to_wait_list()

                elif action == _Action.ADD_TO_REDUNDANCY_LIST:

                    self._add_to_redundancy_list()

                elif action == _Action.REMOVE_FROM_PARTICIPANTS:

                    self._remove_from_participants()

                elif action == _Action.REMOVE_FROM_WAIT_LIST:

                    self._remove_from_wait_list()

                elif action == _Action.REMOVE_FROM_REDUNDANCY_LIST:

                    self._remove_from_redundancy_list()

                                                                                          

                    if update_deadline:

                        deadline = update_deadline(self._settings.timeout.join)

                elif action == _Action.MARK_RENDEZVOUS_COMPLETE:

                    self._mark_rendezvous_complete()

                elif action == _Action.MARK_RENDEZVOUS_CLOSED:

                    self._mark_rendezvous_closed()



                                                                  

                self._state_holder.mark_dirty()



    def _keep_alive(self) -> None:

        msg = (

            f"The node '{self._node}' updated its keep-alive heartbeat time for the rendezvous "

            f"'{self._settings.run_id}'. Pending sync."

        )

        self._record(message=msg)

        logger.debug(msg)



        self._state.last_heartbeats[self._node] = datetime.now(timezone.utc)



    def _add_to_participants(self) -> None:

        msg = (

            f"The node '{self._node}' added itself to the participants of round "

            f"{self._state.round} of the rendezvous '{self._settings.run_id}'. Pending sync."

        )

        self._record(message=msg)

        logger.debug(msg)



        state = self._state



        try:

            state.wait_list.remove(self._node)

        except KeyError:

            pass



                                                                          

                   

        state.participants[self._node] = 0



        self._keep_alive()



        if len(state.participants) == self._settings.min_nodes:

            state.deadline = (

                datetime.now(timezone.utc) + self._settings.timeout.last_call

            )



        if len(state.participants) == self._settings.max_nodes:

            self._mark_rendezvous_complete()



    def _add_to_wait_list(self) -> None:

        msg = (

            f"The node '{self._node}' added itself to the wait list of round "

            f"{self._state.round + 1} of the rendezvous '{self._settings.run_id}'. Pending sync."

        )

        self._record(message=msg)

        logger.debug(msg)



        if self._node in self._state.redundancy_list:

            self._state.redundancy_list.remove(self._node)

        self._state.wait_list.add(self._node)



        self._keep_alive()



    def _add_to_redundancy_list(self) -> None:

        msg = (

            f"The node '{self._node}' added itself to the redundancy list of round "

            f"{self._state.round + 1} of the rendezvous '{self._settings.run_id}'. Pending sync."

        )

        self._record(message=msg)

        logger.debug(msg)



        self._state.redundancy_list.add(self._node)



        self._keep_alive()



    def _remove_from_participants(self) -> None:

        msg = (

            f"The node '{self._node}' removed itself from the participants of round "

            f"{self._state.round} of the rendezvous '{self._settings.run_id}'. Pending sync."

        )

        self._record(message=msg)

        logger.debug(msg)



        state = self._state



        del state.participants[self._node]



        del state.last_heartbeats[self._node]



                                                                 

                                        

        _remove_participant_epilogue(state, self._settings)



    def _remove_from_wait_list(self) -> None:

        msg = (

            f"The node '{self._node}' removed itself from the wait list of round "

            f"{self._state.round + 1} of the rendezvous '{self._settings.run_id}'. Pending sync."

        )

        self._record(message=msg)

        logger.debug(msg)



        self._state.wait_list.remove(self._node)



        del self._state.last_heartbeats[self._node]



    def _remove_from_redundancy_list(self) -> None:

        msg = (

            f"The node '{self._node}' removed itself from the redundant list of round "

            f"{self._state.round + 1} of the rendezvous '{self._settings.run_id}'. Pending sync."

        )

        self._record(message=msg)

        logger.debug(msg)



        self._state.redundancy_list.remove(self._node)



        del self._state.last_heartbeats[self._node]



    def _mark_rendezvous_complete(self) -> None:

        msg = (

            f"The node '{self._node}' marked round {self._state.round} of the rendezvous "

            f"'{self._settings.run_id}' as complete. Pending sync."

        )

        self._record(message=msg, node_state=NodeState.SUCCEEDED)

        logger.debug(msg)



        state = self._state



        state.complete = True

        state.deadline = None



                           

        for rank, node in enumerate(sorted(state.participants)):

            state.participants[node] = rank



    def _mark_rendezvous_closed(self) -> None:

        msg = (

            f"The node '{self._node}' marked the rendezvous '{self._settings.run_id}' as closed. "

            "Pending sync."

        )

        self._record(message=msg, node_state=NodeState.SUCCEEDED)

        logger.debug(msg)



        self._state.closed = True





def _should_keep_alive(ctx: _RendezvousContext) -> bool:

    

    try:

        last_heartbeat = ctx.state.last_heartbeats[ctx.node]

    except KeyError:

        return False



    return (

        last_heartbeat <= datetime.now(timezone.utc) - ctx.settings.keep_alive_interval

    )





class _RendezvousExitOp:

    



    def __call__(self, ctx: _RendezvousContext, deadline: float) -> _Action:

        if ctx.node in ctx.state.participants:

            if time.monotonic() > deadline:

                return _Action.ERROR_TIMEOUT

            return _Action.REMOVE_FROM_PARTICIPANTS

        return _Action.FINISH





class _RendezvousJoinOp:

    



    def __call__(self, ctx: _RendezvousContext, deadline: float) -> _Action:

        state = ctx.state



                                                                        

        if state.closed:

            if ctx.node in state.redundancy_list:

                msg = f"The rendezvous '{ctx.settings.run_id}' is closed, terminating pending rendezvous."

                raise RendezvousGracefulExitError(msg)

            return _Action.ERROR_CLOSED



        if ctx.node in state.redundancy_list:

            msg = f"The node {ctx.node} is in redundancy list"

            logger.debug(msg)

                                                                                           

            if len(state.participants) == ctx.settings.max_nodes:

                if _should_keep_alive(ctx):

                    return _Action.KEEP_ALIVE

                else:

                    return _Action.SYNC

            else:

                                                                         

                msg = f"The node {ctx.node} is removed from redundancy list"

                logger.debug(msg)

                return _Action.REMOVE_FROM_REDUNDANCY_LIST



        is_participant = ctx.node in state.participants



                                                                              

                                    

        if state.complete and is_participant:

            return _Action.FINISH



        now = time.monotonic()

        if now > deadline:

            rollback_period = 5             



                                                                             

                                                                             

                                                                             

                     

            if now <= deadline + rollback_period:

                                                                             

                                                             

                if is_participant:

                    return _Action.REMOVE_FROM_PARTICIPANTS

                                                                                

                                               

                if ctx.node in state.wait_list:

                    return _Action.REMOVE_FROM_WAIT_LIST

            return _Action.ERROR_TIMEOUT



        if state.complete:

                                                                            

                                                                              

                                                          

            if len(state.participants) < ctx.settings.max_nodes:

                if ctx.node not in state.wait_list:

                    return _Action.ADD_TO_WAIT_LIST

            elif len(state.participants) >= ctx.settings.max_nodes:

                if (

                    ctx.node not in state.redundancy_list

                    and ctx.node not in state.wait_list

                ):

                    return _Action.ADD_TO_REDUNDANCY_LIST

        elif is_participant:

                                                                               

                                                                           

                          

            if (

                len(state.participants) >= ctx.settings.min_nodes

                and len(state.participants) <= ctx.settings.max_nodes

                and state.deadline is not None

            ):

                if state.deadline < datetime.now(timezone.utc):

                    msg = (

                        f"The node '{ctx.node}' marking the rendezvous complete, "

                        f"quorum established within deadline"

                    )

                    logger.debug(msg)

                    return _Action.MARK_RENDEZVOUS_COMPLETE

                else:

                    msg = f"The node '{ctx.node}' can't complete rendezvous: deadline reached"

                    logger.debug(msg)

            else:

                msg = f"The node '{ctx.node}' can't complete rendezvous: not enough participants"

                logger.debug(msg)

        else:

                                                                               

                      

            return _Action.ADD_TO_PARTICIPANTS



        if _should_keep_alive(ctx):

            return _Action.KEEP_ALIVE



                                                                              

                                                                               

                                                                               

                                          

        return _Action.SYNC





class _RendezvousCloseOp:

    



    def __call__(self, ctx: _RendezvousContext, deadline: float) -> _Action:

        if ctx.state.closed:

            return _Action.FINISH

        if time.monotonic() > deadline:

            return _Action.ERROR_TIMEOUT

        return _Action.MARK_RENDEZVOUS_CLOSED





class _RendezvousKeepAliveOp:

    



    def __call__(self, ctx: _RendezvousContext, deadline: float) -> _Action:

        if _should_keep_alive(ctx):

            if time.monotonic() > deadline:

                return _Action.ERROR_TIMEOUT

            return _Action.KEEP_ALIVE

        return _Action.FINISH





class DynamicRendezvousHandler(RendezvousHandler):

    



            

    _node_desc_generator = _NodeDescGenerator()



    _this_node: _NodeDesc

    _settings: RendezvousSettings

    _backend_name: str

    _store: Store

    _state_holder: _RendezvousStateHolder

    _op_executor: _RendezvousOpExecutor

    _heartbeat_lock: threading.Lock

    _keep_alive_timer: Optional[_PeriodicTimer]



    @classmethod

    def from_backend(

        cls,

        run_id: str,

        store: Store,

        backend: RendezvousBackend,

        min_nodes: int,

        max_nodes: int,

        local_addr: Optional[str] = None,

        timeout: Optional[RendezvousTimeout] = None,

        keep_alive_interval: int = 5,

        keep_alive_max_attempt: int = 3,

    ):

        

                                                                           

        node = cls._node_desc_generator.generate(local_addr)



        settings = RendezvousSettings(

            run_id,

            min_nodes,

            max_nodes,

            timeout or RendezvousTimeout(),

            keep_alive_interval=timedelta(seconds=keep_alive_interval),

            keep_alive_max_attempt=keep_alive_max_attempt,

        )



        state_holder = _BackendRendezvousStateHolder(backend, settings)



        return cls(node, settings, backend.name, store, state_holder)



    def __init__(

        self,

        node: _NodeDesc,

        settings: RendezvousSettings,

        backend_name: str,

        store: Store,

        state_holder: _RendezvousStateHolder,

    ) -> None:

        if not settings.run_id:

            raise ValueError("The run id must be a non-empty string.")



        if settings.min_nodes < 1:

            raise ValueError(

                f"The minimum number of nodes ({settings.min_nodes}) must be greater than zero."

            )



        if settings.max_nodes < settings.min_nodes:

            raise ValueError(

                f"The maximum number of nodes ({settings.max_nodes}) must be greater than or equal "

                f"to the minimum number of nodes ({settings.min_nodes})."

            )



        self._this_node = node



        self._settings = settings



        self._backend_name = backend_name



        self._store = store



        self._state_holder = state_holder



        self._op_executor = _DistributedRendezvousOpExecutor(

            self._this_node, self._state_holder, self._settings

        )



        self._heartbeat_lock = threading.Lock()



        self._keep_alive_timer = None



                                              

        self._shared_tcp_store_server: Optional[dist.Store] = None



        self._bootstrap_store_info: Optional[RendezvousStoreInfo] = None



    def _record(

        self,

        message: str,

        node_state: NodeState = NodeState.RUNNING,

        rank: Optional[int] = None,

    ) -> None:

        construct_and_record_rdzv_event(

            name=f"{self.__class__.__name__}.{get_method_name()}",

            run_id=self._settings.run_id,

            message=message,

            node_state=node_state,

            hostname=self._this_node.addr,

            pid=self._this_node.pid,

            local_id=self._this_node.local_id,

            rank=rank,

        )



    def _create_tcp_store_server(self, master_addr, master_port) -> dist.TCPStore:

        return dist.TCPStore(

            host_name=master_addr,

            port=master_port,

            is_master=True,

            multi_tenant=True,

        )



    @property

    def settings(self) -> RendezvousSettings:

        

        return self._settings



    def get_backend(self) -> str:

        

        return self._backend_name



    @property

    def use_agent_store(self) -> bool:

        

        return os.getenv("TORCH_DISABLE_SHARE_RDZV_TCP_STORE", "0") != "1"



    def next_rendezvous(self) -> RendezvousInfo:

        

        msg = (

            f"The node '{self._this_node}' attempts to join the next round of the rendezvous "

            f"'{self._settings.run_id}'."

        )

        self._record(message=msg)

        logger.info(msg)



        try:

            self._stop_heartbeats()



                                                                                  

                                                                                   

                                                       

            if self._state_holder.state.round == 0:

                _delay(seconds=(0, 0.3))



            exit_op = _RendezvousExitOp()

            join_op = _RendezvousJoinOp()



            deadline = self._get_deadline(self._settings.timeout.join)

            self._op_executor.run(exit_op, deadline)

            self._op_executor.run(join_op, deadline, self._get_deadline)



            self._start_heartbeats()



            rank, world_size = self._get_world()

            store = self._get_store()



        except Exception as e:

            self._record(

                message=f"{type(e).__name__}: {str(e)}",

                node_state=NodeState.FAILED,

            )

            raise



        msg = (

            f"The node '{self._this_node}' has joined round {self._state_holder.state.round} of "

            f"the rendezvous '{self._settings.run_id}' as rank {rank} in a world of size "

            f"{world_size}."

        )

        self._record(message=msg, rank=rank)

        logger.info(msg)



                                            

        if os.getenv("TORCH_DISABLE_SHARE_RDZV_TCP_STORE", "0") == "1":

            bootstrap_store_info = RendezvousStoreInfo.build(

                rank, store, local_addr=self._this_node.addr

            )

            return RendezvousInfo(

                store,

                rank,

                world_size,

                bootstrap_store_info,

            )



                                                                 

        if self._bootstrap_store_info is None:

                                                                                        

                                                                  

            server_port = 0

            if rank == 0:

                self._shared_tcp_store_server = self._create_tcp_store_server(

                    self._this_node.addr, server_port

                )

                server_port = self._shared_tcp_store_server.port

            self._bootstrap_store_info = RendezvousStoreInfo.build(

                rank,

                store,

                local_addr=self._this_node.addr,

                server_port=server_port,                                   

            )



        assert self._bootstrap_store_info is not None

        if rank == 0:

            assert self._shared_tcp_store_server is not None



        return RendezvousInfo(

            store,

            rank,

            world_size,

            self._bootstrap_store_info,                            

        )



    def is_closed(self) -> bool:

        

        try:

            with self._heartbeat_lock:

                self._state_holder.sync()



                return self._state_holder.state.closed



        except Exception as e:

            self._record(

                message=f"{type(e).__name__}: {str(e)}",

                node_state=NodeState.FAILED,

            )

            raise



    def set_closed(self) -> None:

        

        try:

            with self._heartbeat_lock:

                self._close()

        except Exception as e:

            self._record(

                message=f"{type(e).__name__}: {str(e)}",

                node_state=NodeState.FAILED,

            )

            raise



    def num_nodes_waiting(self) -> int:

        

        try:

            with self._heartbeat_lock:

                self._state_holder.sync()



                return len(self._state_holder.state.wait_list)



        except Exception as e:

            self._record(

                message=f"{type(e).__name__}: {str(e)}",

                node_state=NodeState.FAILED,

            )

            raise



    def get_run_id(self) -> str:

        

        return self._settings.run_id



    def shutdown(self) -> bool:

        

        self._stop_heartbeats()



        try:

            self._close()



            return True

        except RendezvousError as ex:

            msg = (

                f"The node '{self._this_node}' has failed to shutdown the rendezvous "

                f"'{self._settings.run_id}' due to an error of type {type(ex).__name__}."

            )

            self._record(message=msg, node_state=NodeState.FAILED)

            logger.warning(msg)



            return False

        except Exception as e:

            self._record(

                message=f"{type(e).__name__}: {str(e)}",

                node_state=NodeState.FAILED,

            )

            raise



    def _close(self) -> None:

        op = _RendezvousCloseOp()



        deadline = self._get_deadline(self._settings.timeout.close)



        self._op_executor.run(op, deadline)



        msg = f"The node '{self._this_node}' has closed the rendezvous '{self._settings.run_id}'."

        self._record(message=msg, node_state=NodeState.SUCCEEDED)

        logger.info(msg)



    @staticmethod

    def _keep_alive_weak(weak_self) -> None:

        self = weak_self()

        if self is not None:

            self._keep_alive()



    def _keep_alive(self) -> None:

        self._heartbeat_lock.acquire()



        op = _RendezvousKeepAliveOp()



        deadline = self._get_deadline(self._settings.timeout.heartbeat)



        try:

            self._op_executor.run(op, deadline)



            msg = (

                f"The node '{self._this_node}' has sent a keep-alive heartbeat to the rendezvous "

                f"'{self._settings.run_id}'."

            )

            self._record(message=msg)

            logger.debug(msg)

        except RendezvousError as ex:

            msg = (

                f"The node '{self._this_node}' has failed to send a keep-alive heartbeat to the "

                f"rendezvous '{self._settings.run_id}' due to an error of type {type(ex).__name__}."

            )

            self._record(message=msg, node_state=NodeState.FAILED)

            logger.warning(msg)

        finally:

            self._heartbeat_lock.release()



    def _start_heartbeats(self) -> None:

        self._keep_alive_timer = _PeriodicTimer(

            self._settings.keep_alive_interval, self._keep_alive_weak, weakref.ref(self)

        )



        self._keep_alive_timer.set_name(

            f"RendezvousKeepAliveTimer_{self._this_node.local_id}"

        )



        self._keep_alive_timer.start()



    def _stop_heartbeats(self) -> None:

        if self._keep_alive_timer is None:

            return



        self._keep_alive_timer.cancel()



    def _get_world(self) -> tuple[int, int]:

        state = self._state_holder.state



        return state.participants[self._this_node], len(state.participants)



    def _wrap_store(self, store: Store) -> Store:

        key_prefix = (

            f"torch.rendezvous.{self._settings.run_id}.{self._state_holder.state.round}"

        )



        return dist.PrefixStore(key_prefix, store)



    def _get_store(self) -> Store:

        return self._wrap_store(self._store)



    def _get_deadline(self, timeout: timedelta) -> float:

        return time.monotonic() + timeout.total_seconds()





def _get_timeout(params: RendezvousParameters, key: str) -> Optional[timedelta]:

    timeout = params.get_as_int(key + "_timeout")

    if timeout is None:

        return None

    return timedelta(seconds=timeout)





def create_handler(

    store: Store, backend: RendezvousBackend, params: RendezvousParameters

) -> DynamicRendezvousHandler:

    

    try:

        timeout = RendezvousTimeout(

            _get_timeout(params, "join"),

            _get_timeout(params, "last_call"),

            _get_timeout(params, "close"),

            _get_timeout(params, "heartbeat"),

        )

        keep_alive_interval = params.get_as_int("keep_alive_interval", 5)

        if keep_alive_interval is None:

            raise TypeError(

                "You passed 'keep_alive_interval=None' as a rendezvous configuration option"

            )

        keep_alive_max_attempt = params.get_as_int("keep_alive_max_attempt", 3)

        if keep_alive_max_attempt is None:

            raise TypeError(

                "You passed 'keep_alive_max_attempt=None' as a rendezvous configuration option"

            )



        return DynamicRendezvousHandler.from_backend(

            params.run_id,

            store,

            backend,

            params.min_nodes,

            params.max_nodes,

            params.local_addr,

            timeout,

            keep_alive_interval=keep_alive_interval,

            keep_alive_max_attempt=keep_alive_max_attempt,

        )

    except Exception as e:

        construct_and_record_rdzv_event(

            message=f"{type(e).__name__}: {str(e)}",

            run_id=params.run_id,

            node_state=NodeState.FAILED,

        )

        raise

