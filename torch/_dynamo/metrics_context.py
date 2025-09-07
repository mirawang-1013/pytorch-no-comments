



from __future__ import annotations



import heapq

import logging

import time

from typing import Any, Callable, Optional, TYPE_CHECKING

from typing_extensions import Self, TypeAlias





if TYPE_CHECKING:

    from collections.abc import Iterator



from torch.utils._traceback import CapturedTraceback





log = logging.getLogger(__name__)





class TopN:

    



    def __init__(self, at_most: int = 25):

        self.at_most = at_most

        self.heap: list[tuple[int, Any]] = []



    def add(self, key: Any, val: int) -> None:

                                                                                 

        fn = heapq.heappush if len(self.heap) < self.at_most else heapq.heappushpop

        fn(self.heap, (val, key))



    def __len__(self) -> int:

        return len(self.heap)



    def __iter__(self) -> Iterator[tuple[Any, int]]:

        return ((key, val) for val, key in sorted(self.heap, reverse=True))





OnExitType: TypeAlias = Callable[

    [int, int, dict[str, Any], Optional[type[BaseException]], Optional[BaseException]],

    None,

]





class MetricsContext:

    def __init__(self, on_exit: OnExitType):

        

        self._on_exit = on_exit

        self._metrics: dict[str, Any] = {}

        self._start_time_ns: int = 0

        self._level: int = 0

        self._edits: list[tuple[CapturedTraceback, set[str]]] = []



    def __enter__(self) -> Self:

        

        if self._level == 0:

                                                                   

            self._metrics = {}

            self._start_time_ns = time.time_ns()



        self._level += 1

        return self



    def __exit__(

        self,

        exc_type: Optional[type[BaseException]],

        exc_value: Optional[BaseException],

        _traceback: Any,

    ) -> None:

        

        self._level -= 1

        assert self._level >= 0

        if self._level == 0:

            try:

                end_time_ns = time.time_ns()

                self._on_exit(

                    self._start_time_ns, end_time_ns, self._metrics, exc_type, exc_value

                )

            except Exception:

                log.exception("Unexpected exception logging compilation metrics")



    def in_progress(self) -> bool:

        

        return self._level > 0



    def increment(self, metric: str, value: int) -> None:

        

        if self._level == 0:

            raise RuntimeError(f"Cannot increment {metric} outside of a MetricsContext")

        if metric not in self._metrics:

            self._metrics[metric] = 0

        self._metrics[metric] += value



    def _render_edits(self, pred: set[str]) -> str:

        return "\n\n" + "\n\n".join(

            "Previous Traceback:\n" + "".join(e.format())

            for e, k in self._edits

            if k & pred

        )



    def set(self, metric: str, value: Any, overwrite: bool = False) -> None:

        

        if self._level == 0:

            raise RuntimeError(f"Cannot set {metric} outside of a MetricsContext")

        if metric in self._metrics and not overwrite:

            raise RuntimeError(

                self._render_edits({metric})

                + f"\n\nRuntimeError: Metric '{metric}' has already been set in the current context "

                "(see above for current and previous traceback)."

            )

        self._edits.append((CapturedTraceback.extract(skip=1), {metric}))

        self._metrics[metric] = value



    def set_key_value(self, metric: str, key: str, value: Any) -> None:

        

        if self._level == 0:

            raise RuntimeError(f"Cannot set {metric} outside of a MetricsContext")

        if metric not in self._metrics:

            self._metrics[metric] = {}

        self._metrics[metric][key] = value



    def update(self, values: dict[str, Any], overwrite: bool = False) -> None:

        

        if self._level == 0:

            raise RuntimeError("Cannot update metrics outside of a MetricsContext")

        existing = self._metrics.keys() & values.keys()

        if existing and not overwrite:

            raise RuntimeError(

                self._render_edits(set(values.keys()))

                + f"\n\nRuntimeError: Metric(s) {existing} have already been set in the current context.  "

                "(see above for current and previous traceback)."

            )

        self._edits.append((CapturedTraceback.extract(skip=1), set(values.keys())))

        self._metrics.update(values)



    def update_outer(self, values: dict[str, Any]) -> None:

        

        if self._level == 0:

            raise RuntimeError("Cannot update metrics outside of a MetricsContext")

        if self._level == 1:

            self.update(values)



    def add_to_set(self, metric: str, value: Any) -> None:

        

        if self._level == 0:

            raise RuntimeError(f"Cannot add {metric} outside of a MetricsContext")

        if metric not in self._metrics:

            self._metrics[metric] = set()

        self._metrics[metric].add(value)



    def add_top_n(self, metric: str, key: Any, val: int) -> None:

        

        if self._level == 0:

            return

        if metric not in self._metrics:

            self._metrics[metric] = TopN()

        self._metrics[metric].add(key, val)





class RuntimeMetricsContext:

    def __init__(self, on_exit: OnExitType):

        

        self._on_exit = on_exit

        self._metrics: dict[str, Any] = {}

        self._start_time_ns: int = 0



    def increment(

        self, metric: str, value: int, extra: Optional[dict[str, Any]] = None

    ) -> None:

        

        if not self._metrics:

                                             

            self._start_time_ns = time.time_ns()

        if metric not in self._metrics:

            self._metrics[metric] = 0

        self._metrics[metric] += value



        if extra:

            for k, v in extra.items():

                if k not in self._metrics and v is not None:

                    self._metrics[k] = v



    def finish(self) -> None:

        

        if self._metrics:

            try:

                end_time_ns = time.time_ns()

                self._on_exit(

                    self._start_time_ns, end_time_ns, self._metrics, None, None

                )

            except Exception:

                log.exception("Unexpected exception logging runtime metrics")

            finally:

                self._metrics = {}

