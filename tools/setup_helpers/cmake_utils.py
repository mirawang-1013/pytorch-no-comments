



from __future__ import annotations



import re

from typing import IO, Optional, Union





CMakeValue = Optional[Union[bool, str]]





def convert_cmake_value_to_python_value(

    cmake_value: str, cmake_type: str

) -> CMakeValue:

    



    cmake_type = cmake_type.upper()

    up_val = cmake_value.upper()

    if cmake_type == "BOOL":

                                                                                                  

        return not (

            up_val in ("FALSE", "OFF", "N", "NO", "0", "", "NOTFOUND")

            or up_val.endswith("-NOTFOUND")

        )

    elif cmake_type == "FILEPATH":

        if up_val.endswith("-NOTFOUND"):

            return None

        else:

            return cmake_value

    else:                                    

        return cmake_value





def get_cmake_cache_variables_from_file(

    cmake_cache_file: IO[str],

) -> dict[str, CMakeValue]:

    



    results = {}

    for i, line in enumerate(cmake_cache_file, 1):

        line = line.strip()

        if not line or line.startswith(("#", "//")):

                                         

            continue



                                                                                                                        

                                                                                             

         

                            

                              

                       

                        

                                                                                         

                                                                          

        matched = re.match(

            r'("?)(.+?)\1(?::\s*([a-zA-Z_-][a-zA-Z0-9_-]*)?)?\s*=\s*(.*)', line

        )

        if matched is None:                

            raise ValueError(f"Unexpected line {i} in {repr(cmake_cache_file)}: {line}")

        _, variable, type_, value = matched.groups()

        if type_ is None:

            type_ = ""

        if type_.upper() in ("INTERNAL", "STATIC"):

                                                   

            continue

        results[variable] = convert_cmake_value_to_python_value(value, type_)



    return results

