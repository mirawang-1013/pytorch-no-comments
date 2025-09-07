                          

import contextlib

import inspect

import os.path

import tempfile

import traceback

from types import TracebackType

from typing import Optional





                                                                   

                                                          

 

                  

 

                                                                         

                                                        

                                                

 

                                                                   

                                                                   

                                                              

                                                                

                                                                  

                                                                   

                                                                 

                                                                

                                     

 

                                                                         

                                                                   

                                                                     

                     

 

                                                                    

                                                                   

                                                                     

             

 

                                                                        

 

                                                                      

                                                              

 

                                               

                                                     





@contextlib.contextmanager

def report_compile_source_on_error():

    try:

        yield

    except Exception as exc:

        tb = exc.__traceback__



                                                          

                         

        stack = []

        while tb is not None:

            filename = tb.tb_frame.f_code.co_filename

            source = tb.tb_frame.f_globals.get("__compile_source__")



            if filename == "<string>" and source is not None:

                                                                        

                                                                         

                                                                        

                                                                    

                                                                          

                                                

                 

                                                                          

                                                                       

                                                                         

                                                                              

                                                                           

                                 

                 

                                                                          

                                                                          

                                                                             

                                                                      

                                                                           

                                         



                                                                            

                                                                             

                                                                           

                with tempfile.NamedTemporaryFile(

                    mode="w", delete=False, suffix=".py"

                ) as f:

                    f.write(source)

                                                                   

                                                                   

                frame = tb.tb_frame

                code = compile("__inspect_currentframe()", f.name, "eval")

                code = code.replace(co_name=frame.f_code.co_name)

                                  

                if hasattr(frame.f_code, "co_linetable"):

                                                                         

                                                                          

                                                                 

                                                                 

                                                                       

                                                                          

                                                                                

                                                                         

                                                                        

                                                             

                    code = code.replace(                          

                        co_linetable=frame.f_code.co_linetable,                              

                        co_firstlineno=frame.f_code.co_firstlineno,                              

                    )

                fake_frame = eval(

                    code,

                    frame.f_globals,

                    {**frame.f_locals, "__inspect_currentframe": inspect.currentframe},

                )

                fake_tb = TracebackType(None, fake_frame, tb.tb_lasti, tb.tb_lineno)

                stack.append(fake_tb)

            else:

                stack.append(tb)



            tb = tb.tb_next



                                     

        tb_next = None

        for tb in reversed(stack):

            tb.tb_next = tb_next

            tb_next = tb



        raise exc.with_traceback(tb_next)              





def shorten_filename(fn, *, base=None):

    

    if base is None:

        base = os.path.dirname(os.path.dirname(__file__))

                                     

    try:

        prefix = os.path.commonpath([fn, base])

    except ValueError:

        return fn

    else:

        return fn[len(prefix) + 1 :]





def format_frame(frame, *, base=None, line=False):

    

    extra_line = ""

    if line:

        extra_line = f"{frame.line}  # "

    return f"{extra_line}{shorten_filename(frame.filename, base=base)}:{frame.lineno} in {frame.name}"





def format_traceback_short(tb):

    

    return format_frame(traceback.extract_tb(tb)[-1])





class CapturedTraceback:

    __slots__ = ["tb", "skip"]



    def __init__(self, tb, skip=0):

        self.tb = tb

        self.skip = skip



    def cleanup(self):

        self.tb = None



    def summary(self):

        import torch._C._profiler



        if self.tb is None:

                                                                 

            return traceback.StackSummary()



        return _extract_symbolized_tb(

            torch._C._profiler.symbolize_tracebacks([self.tb])[0], self.skip

        )



    def __getstate__(self):

        return (

            None,

            {

                "tb": None,                        

                "skip": self.skip,

            },

        )



    @staticmethod

    def extract(*, script=False, cpp=False, skip=0):

        

        import torch._C._profiler



        if script or cpp:

            assert skip == 0, "skip with script/cpp NYI"



        return CapturedTraceback(

            torch._C._profiler.gather_traceback(python=True, script=script, cpp=cpp),

                                                                           

                                                                     

            0 if script or cpp else skip + 1,

        )



    def format(self):

        

        return traceback.format_list(self.summary())



    @staticmethod

    def format_all(tbs):

        

        import torch._C._profiler



                                                                         

        rs: list[Optional[list[str]]] = []

        delayed_idxs = []

        for i, tb in enumerate(tbs):

            if tb.tb is None:

                rs.append([])

            else:

                rs.append(None)

                delayed_idxs.append(i)



        torch._C._profiler.symbolize_tracebacks([tbs[i].tb for i in delayed_idxs])

        for i in delayed_idxs:

            rs[i] = traceback.format_list(tbs[i].summary())



        return rs





def _extract_symbolized_tb(tb, skip):

    

    stack = traceback.StackSummary()

    for f in reversed(tb[skip:]):

        stack.append(traceback.FrameSummary(f["filename"], f["line"], f["name"]))

    return stack

