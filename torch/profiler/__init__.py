



import os

from typing import Any

from typing_extensions import TypeVarTuple, Unpack



from torch._C._autograd import _supported_activities, DeviceType, kineto_available

from torch._C._profiler import _ExperimentalConfig, ProfilerActivity, RecordScope

from torch._environment import is_fbcode

from torch.autograd.profiler import KinetoStepTracker, record_function

from torch.optim.optimizer import Optimizer, register_optimizer_step_post_hook



from .profiler import (

    _KinetoProfile,

    ExecutionTraceObserver,

    profile,

    ProfilerAction,

    schedule,

    supported_activities,

    tensorboard_trace_handler,

)





__all__ = [

    "profile",

    "schedule",

    "supported_activities",

    "tensorboard_trace_handler",

    "ProfilerAction",

    "ProfilerActivity",

    "kineto_available",

    "DeviceType",

    "record_function",

    "ExecutionTraceObserver",

]



from . import itt





_Ts = TypeVarTuple("_Ts")





def _optimizer_post_hook(

    optimizer: Optimizer, args: tuple[Unpack[_Ts]], kwargs: dict[str, Any]

) -> None:

    KinetoStepTracker.increment_step("Optimizer")





if os.environ.get("KINETO_USE_DAEMON", "") or (

    is_fbcode() and os.environ.get("KINETO_FORCE_OPTIMIZER_HOOK", "")

):

    _ = register_optimizer_step_post_hook(_optimizer_post_hook)

