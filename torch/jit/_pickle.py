                                                                     

                     





                                                                         

                                                                       

                                                                       

                                                            



from typing import Union





def build_intlist(data: list[int]) -> list[int]:

    return data





def build_tensorlist(data: list[object]) -> list[object]:

    return data





def build_doublelist(data: list[float]) -> list[float]:

    return data





def build_boollist(data: list[bool]) -> list[bool]:

    return data





def build_tensor_from_id(data: Union[int, object]) -> Union[int, None]:

    if isinstance(data, int):

                                               

        return data

    return None





def restore_type_tag(value: object, type_str: str) -> object:

                                                                               

                                                                            

                                                       

    return value

