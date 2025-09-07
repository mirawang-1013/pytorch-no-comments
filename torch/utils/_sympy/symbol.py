                          

"""
This file contains canonical definitions for our symbol naming conventions,
across torch.fx.experimental.symbolic_shapes and torch._inductor.  The
intention is:

1. To make it easily greppable where all the sites we use a prefix are
2. Make it possible to easily tell if we can introduce a new prefix without
   introducing a conflict

You can occasionally test if prefixes have been hardcoded by renaming prefixes
in this file and seeing what breaks.
"""



from collections.abc import Iterable

from enum import auto, Enum

from typing import Union



import sympy





class SymT(Enum):

    SIZE = auto()

    FLOAT = auto()

    UNBACKED_INT = auto()

    UNBACKED_FLOAT = auto()

                                                                               

                                                                       

                                 

    TMP = auto()

                                                                    

    INDIRECT = auto()

                                                                              

                                                                             

                                                 

    PRECOMPUTED_SIZE = auto()

                                                                                 

                     

    INDEX = auto()

                                                                                     

                                

    R0_INDEX = auto()

    R1_INDEX = auto()

                                                                              

                                                                              

                                                                        

                                                 

    TEMPLATE_INDEX = auto()

                                                          

    XBLOCK = auto()

    YBLOCK = auto()

    ZBLOCK = auto()

                                                               

    VIEW = auto()

                                                             

    HALIDE = auto()





                                                                            

                              

prefix_str = {

    SymT.SIZE: "s",           

    SymT.UNBACKED_INT: "u",           

                                                                            

                                                                       

                                                    

    SymT.FLOAT: "zf",

    SymT.UNBACKED_FLOAT: "zuf",

    SymT.TMP: "tmp",

    SymT.PRECOMPUTED_SIZE: "ps",

    SymT.INDEX: "i",

    SymT.R0_INDEX: "r0_",

    SymT.R1_INDEX: "r1_",

    SymT.TEMPLATE_INDEX: "idx",

    SymT.XBLOCK: "x",

    SymT.YBLOCK: "y",

    SymT.ZBLOCK: "z",

    SymT.INDIRECT: "indirect",                   

    SymT.VIEW: "view",

    SymT.HALIDE: "h",

}





def make_symbol(prefix: SymT, idx: int, **kwargs) -> sympy.Symbol:

                                                   

    return sympy.Symbol(f"{prefix_str[prefix]}{idx}", **kwargs)





                                                                          

                                            

def symbol_is_type(sym: sympy.Basic, prefix: Union[SymT, Iterable[SymT]]) -> bool:

    assert isinstance(sym, sympy.Symbol)

    name_str = sym.name.lower()                                               

    if isinstance(prefix, SymT):

        return name_str.startswith(prefix_str[prefix])

    else:

        return name_str.startswith(tuple(prefix_str[p] for p in prefix))





def free_symbol_is_type(e: sympy.Expr, prefix: Union[SymT, Iterable[SymT]]) -> bool:

    return any(symbol_is_type(v, prefix) for v in e.free_symbols)

