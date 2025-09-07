                          

from .utils import typename





__all__ = ["VariadicSignatureType", "isvariadic", "VariadicSignatureMeta", "Variadic"]





class VariadicSignatureType(type):

                                                

    def __subclasscheck__(cls, subclass):

        other_type = subclass.variadic_type if isvariadic(subclass) else (subclass,)

        return subclass is cls or all(

            issubclass(other, cls.variadic_type)                              

            for other in other_type

        )



    def __eq__(cls, other):

        

        return isvariadic(other) and set(cls.variadic_type) == set(other.variadic_type)                              



    def __hash__(cls):

        return hash((type(cls), frozenset(cls.variadic_type)))                              





def isvariadic(obj):

    

    return isinstance(obj, VariadicSignatureType)





class VariadicSignatureMeta(type):

    



    def __getitem__(cls, variadic_type):

        if not (isinstance(variadic_type, (type, tuple)) or type(variadic_type)):

            raise ValueError(

                "Variadic types must be type or tuple of types"

                " (Variadic[int] or Variadic[(int, float)]"

            )



        if not isinstance(variadic_type, tuple):

            variadic_type = (variadic_type,)

        return VariadicSignatureType(

            f"Variadic[{typename(variadic_type)}]",

            (),

            dict(variadic_type=variadic_type, __slots__=()),

        )





class Variadic(metaclass=VariadicSignatureMeta):

    

