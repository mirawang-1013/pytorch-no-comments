from typing import TYPE_CHECKING



from torch._C._monitor import *              

from torch._C._monitor import _WaitCounter, _WaitCounterTracker





if TYPE_CHECKING:

    from torch.utils.tensorboard import SummaryWriter



STAT_EVENT = "torch.monitor.Stat"





class TensorboardEventHandler:

    



    def __init__(self, writer: "SummaryWriter") -> None:

        

        self._writer = writer



    def __call__(self, event: Event) -> None:

        if event.name == STAT_EVENT:

            for k, v in event.data.items():

                self._writer.add_scalar(k, v, walltime=event.timestamp.timestamp())

