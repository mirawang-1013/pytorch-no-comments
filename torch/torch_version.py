from collections.abc import Iterable

from typing import Any



from torch._vendor.packaging.version import InvalidVersion, Version

from torch.version import __version__ as internal_version





__all__ = ["TorchVersion"]





class TorchVersion(str):

    



    __slots__ = ()



                                                     

    def _convert_to_version(self, inp: Any) -> Any:

        if isinstance(inp, Version):

            return inp

        elif isinstance(inp, str):

            return Version(inp)

        elif isinstance(inp, Iterable):

                                                                            

                                                                                

                       

                                             

                                                

                                                  

            return Version(".".join(str(item) for item in inp))

        else:

            raise InvalidVersion(inp)



    def _cmp_wrapper(self, cmp: Any, method: str) -> bool:

        try:

            return getattr(Version(self), method)(self._convert_to_version(cmp))

        except BaseException as e:

            if not isinstance(e, InvalidVersion):

                raise

                                                                               

                                   

            return getattr(super(), method)(cmp)





for cmp_method in ["__gt__", "__lt__", "__eq__", "__ge__", "__le__"]:

    setattr(

        TorchVersion,

        cmp_method,

        lambda x, y, method=cmp_method: x._cmp_wrapper(y, method),

    )



__version__ = TorchVersion(internal_version)

