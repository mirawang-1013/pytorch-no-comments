



from inspect import (

    getsourcefile,

    getsourcelines,

    isclass,

    iscode,

    isfunction,

    ismethod,

    ismodule,

)

from time import time

from typing import Any



from coverage import CoverageData, CoveragePlugin                        





                                                                                                                      

                                                                                                     

                                                                                                

cov_data = CoverageData(basename=f".coverage.jit.{time()}")





def is_not_builtin_class(obj: Any) -> bool:

    return isclass(obj) and not type(obj).__module__ == "builtins"





class JitPlugin(CoveragePlugin):                                         

    



    def dynamic_context(self, frame: Any) -> None:

        if frame.f_code.co_name == "should_drop":

            obj = frame.f_locals["fn"]

                                                                                                                       

                                                                                                                       

                                                                                                                     

                                         

                                                                                                                        

                                                                                    

            if (

                is_not_builtin_class(obj)

                or ismodule(obj)

                or ismethod(obj)

                or isfunction(obj)

                or iscode(obj)

            ):

                filename = getsourcefile(obj)

                                                             

                if filename:

                                                                                                    

                                                                                                  

                                                                                      

                                                                

                    try:

                        sourcelines, starting_lineno = getsourcelines(obj)

                    except OSError:

                        pass

                    else:

                        line_data = {

                            filename: range(

                                starting_lineno, starting_lineno + len(sourcelines)

                            )

                        }

                        cov_data.add_lines(line_data)

        super().dynamic_context(frame)





def coverage_init(reg: Any, options: Any) -> None:

    reg.add_dynamic_context(JitPlugin())

