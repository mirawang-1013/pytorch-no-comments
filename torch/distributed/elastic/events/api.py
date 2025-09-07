                      

                          



                                                  

                      

 

                                                                       

                                                         



import json

from dataclasses import asdict, dataclass, field

from enum import Enum

from typing import Optional, Union





__all__ = ["EventSource", "Event", "NodeState", "RdzvEvent"]



EventMetadataValue = Union[str, int, float, bool, None]





class EventSource(str, Enum):

    



    AGENT = "AGENT"

    WORKER = "WORKER"





@dataclass

class Event:

    



    name: str

    source: EventSource

    timestamp: int = 0

    metadata: dict[str, EventMetadataValue] = field(default_factory=dict)



    def __str__(self):

        return self.serialize()



    @staticmethod

    def deserialize(data: Union[str, "Event"]) -> "Event":

        if isinstance(data, Event):

            return data

        if isinstance(data, str):

            data_dict = json.loads(data)

        data_dict["source"] = EventSource[data_dict["source"]]                                    

        return Event(**data_dict)



    def serialize(self) -> str:

        return json.dumps(asdict(self))





class NodeState(str, Enum):

    



    INIT = "INIT"

    RUNNING = "RUNNING"

    SUCCEEDED = "SUCCEEDED"

    FAILED = "FAILED"





@dataclass

class RdzvEvent:

    



    name: str

    run_id: str

    message: str

    hostname: str

    pid: int

    node_state: NodeState

    master_endpoint: str = ""

    rank: Optional[int] = None

    local_id: Optional[int] = None

    error_trace: str = ""



    def __str__(self):

        return self.serialize()



    @staticmethod

    def deserialize(data: Union[str, "RdzvEvent"]) -> "RdzvEvent":

        if isinstance(data, RdzvEvent):

            return data

        if isinstance(data, str):

            data_dict = json.loads(data)

        data_dict["node_state"] = NodeState[data_dict["node_state"]]                                    

        return RdzvEvent(**data_dict)



    def serialize(self) -> str:

        return json.dumps(asdict(self))

