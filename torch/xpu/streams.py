                          

import ctypes



import torch

from torch._utils import _dummy_type





if not hasattr(torch._C, "_XpuStreamBase"):

                               

    torch._C.__dict__["_XpuStreamBase"] = _dummy_type("_XpuStreamBase")

    torch._C.__dict__["_XpuEventBase"] = _dummy_type("_XpuEventBase")





class Stream(torch._C._XpuStreamBase):

    



    def __new__(cls, device=None, priority=0, **kwargs):

                                                                              

        if device is None or ("stream_id" in kwargs and "device_index" in kwargs):

            return super().__new__(cls, priority=priority, **kwargs)

        else:

            with torch.xpu.device(device):

                return super().__new__(cls, priority=priority, **kwargs)



    def wait_event(self, event) -> None:

        

        event.wait(self)



    def wait_stream(self, stream) -> None:

        

        self.wait_event(stream.record_event())



    def record_event(self, event=None):

        

        if event is None:

            event = Event()

        event.record(self)

        return event



    def query(self) -> bool:

        

        return super().query()



    def synchronize(self) -> None:

        

        super().synchronize()



    @property

    def _as_parameter_(self):

        return ctypes.c_void_p(self.sycl_queue)



    def __eq__(self, o):

        if isinstance(o, Stream):

            return super().__eq__(o)

        return False



    def __hash__(self):

        return hash((self.sycl_queue, self.device))



    def __repr__(self):

        return f"torch.xpu.Stream(device={self.device} sycl_queue={self.sycl_queue:#x})"





class Event(torch._C._XpuEventBase):

    



    def __new__(cls, enable_timing=False):

        return super().__new__(cls, enable_timing=enable_timing)



    def record(self, stream=None) -> None:

        

        if stream is None:

            stream = torch.xpu.current_stream()

        super().record(stream)



    def wait(self, stream=None) -> None:

        

        if stream is None:

            stream = torch.xpu.current_stream()

        super().wait(stream)



    def query(self) -> bool:

        

        return super().query()



    def elapsed_time(self, end_event):

        

        return super().elapsed_time(end_event)



    def synchronize(self) -> None:

        

        super().synchronize()



    @property

    def _as_parameter_(self):

        return ctypes.c_void_p(self.sycl_event)



    def __repr__(self):

        if self.sycl_event:

            return f"torch.xpu.Event(sycl_event={self.sycl_event:#x})"

        else:

            return "torch.xpu.Event(uninitialized)"

