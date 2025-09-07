import collections

from typing import Optional



import torch





class _FreeEventQueue:

    



    def __init__(self) -> None:

        self._queue: collections.deque[torch.Event] = collections.deque()

        self._max_num_inflight_all_gathers = 2                      



    def enqueue(self, free_event: torch.Event) -> None:

        

        self._queue.append(free_event)



    def dequeue_if_needed(self) -> Optional[torch.Event]:

        

        if len(self._queue) >= self._max_num_inflight_all_gathers:

            return self._dequeue()

        return None



    def _dequeue(self) -> Optional[torch.Event]:

        

        if self._queue:

            event = self._queue.popleft()

            return event

        return None

