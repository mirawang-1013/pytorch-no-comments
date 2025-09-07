from torchgen.model import NativeFunctionsGroup





                                             

                                                               

                                                                     

                                                                  

                            





def name(g: NativeFunctionsGroup) -> str:

                                                       

    return str(g.functional.func.name).replace(".", "_")

