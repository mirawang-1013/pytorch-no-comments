import torch





class Event:

    



    def __init__(self, enable_timing: bool = False) -> None:

        self.__eventId = torch._C._mps_acquireEvent(enable_timing)



    def __del__(self) -> None:

                                                 

        if hasattr(torch._C, "_mps_releaseEvent") and self.__eventId > 0:

            torch._C._mps_releaseEvent(self.__eventId)



    def record(self) -> None:

        

        torch._C._mps_recordEvent(self.__eventId)



    def wait(self) -> None:

        

        torch._C._mps_waitForEvent(self.__eventId)



    def query(self) -> bool:

        

        return torch._C._mps_queryEvent(self.__eventId)



    def synchronize(self) -> None:

        

        torch._C._mps_synchronizeEvent(self.__eventId)



    def elapsed_time(self, end_event: "Event") -> float:

        

        return torch._C._mps_elapsedTimeOfEvents(self.__eventId, end_event.__eventId)

