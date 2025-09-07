                      

                          



                                                  

                      

 

                                                                       

                                                         



import abc

import time

from collections import namedtuple

from functools import wraps

from typing import Optional

from typing_extensions import deprecated





__all__ = [

    "MetricsConfig",

    "MetricHandler",

    "ConsoleMetricHandler",

    "NullMetricHandler",

    "MetricStream",

    "configure",

    "getStream",

    "prof",

    "profile",

    "put_metric",

    "publish_metric",

    "get_elapsed_time_ms",

    "MetricData",

]



MetricData = namedtuple("MetricData", ["timestamp", "group_name", "name", "value"])





class MetricsConfig:

    __slots__ = ["params"]



    def __init__(self, params: Optional[dict[str, str]] = None):

        self.params = params

        if self.params is None:

            self.params = {}





class MetricHandler(abc.ABC):

    @abc.abstractmethod

    def emit(self, metric_data: MetricData):

        pass





class ConsoleMetricHandler(MetricHandler):

    def emit(self, metric_data: MetricData):

        print(

            f"[{metric_data.timestamp}][{metric_data.group_name}]: {metric_data.name}={metric_data.value}"

        )





class NullMetricHandler(MetricHandler):

    def emit(self, metric_data: MetricData):

        pass





class MetricStream:

    def __init__(self, group_name: str, handler: MetricHandler):

        self.group_name = group_name

        self.handler = handler



    def add_value(self, metric_name: str, metric_value: int):

        self.handler.emit(

            MetricData(time.time(), self.group_name, metric_name, metric_value)

        )





_metrics_map: dict[str, MetricHandler] = {}

_default_metrics_handler: MetricHandler = NullMetricHandler()





                                                      

def configure(handler: MetricHandler, group: Optional[str] = None):

    if group is None:

        global _default_metrics_handler

                                                                                    

                              

        _default_metrics_handler = handler

    else:

        _metrics_map[group] = handler





def getStream(group: str):

    if group in _metrics_map:

        handler = _metrics_map[group]

    else:

        handler = _default_metrics_handler

    return MetricStream(group, handler)





def _get_metric_name(fn):

    qualname = fn.__qualname__

    split = qualname.split(".")

    if len(split) == 1:

        module = fn.__module__

        if module:

            return module.split(".")[-1] + "." + split[0]

        else:

            return split[0]

    else:

        return qualname





def prof(fn=None, group: str = "torchelastic"):

    



    def wrap(f):

        @wraps(f)

        def wrapper(*args, **kwargs):

            key = _get_metric_name(f)

            try:

                start = time.time()

                result = f(*args, **kwargs)

                put_metric(f"{key}.success", 1, group)

            except Exception:

                put_metric(f"{key}.failure", 1, group)

                raise

            finally:

                put_metric(f"{key}.duration.ms", get_elapsed_time_ms(start), group)                                    

            return result



        return wrapper



    if fn:

        return wrap(fn)

    else:

        return wrap





@deprecated("Deprecated, use `@prof` instead", category=FutureWarning)

def profile(group=None):

    



    def wrap(func):

        @wraps(func)

        def wrapper(*args, **kwargs):

            try:

                start_time = time.time()

                result = func(*args, **kwargs)

                publish_metric(group, f"{func.__name__}.success", 1)

            except Exception:

                publish_metric(group, f"{func.__name__}.failure", 1)

                raise

            finally:

                publish_metric(

                    group,

                    f"{func.__name__}.duration.ms",

                    get_elapsed_time_ms(start_time),                                    

                )

            return result



        return wrapper



    return wrap





def put_metric(metric_name: str, metric_value: int, metric_group: str = "torchelastic"):

    

    getStream(metric_group).add_value(metric_name, metric_value)





@deprecated(

    "Deprecated, use `put_metric(metric_group)(metric_name, metric_value)` instead",

    category=FutureWarning,

)

def publish_metric(metric_group: str, metric_name: str, metric_value: int):

    metric_stream = getStream(metric_group)

    metric_stream.add_value(metric_name, metric_value)





def get_elapsed_time_ms(start_time_in_seconds: float):

    

    end_time = time.time()

    return int((end_time - start_time_in_seconds) * 1000)

