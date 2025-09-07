                                                                             

                                                                



from __future__ import annotations



import dataclasses

import itertools

from typing import TYPE_CHECKING, TypeVar





if TYPE_CHECKING:

    from collections.abc import Generator



    from _typeshed import DataclassInstance





__all__ = ["dataclass_slots"]



_T = TypeVar("_T", bound="DataclassInstance")





def dataclass_slots(cls: type[_T]) -> type[DataclassInstance]:

    assert dataclasses.is_dataclass(cls), "Can only be used on dataclasses."



    def _get_slots(cls: type[DataclassInstance]) -> Generator[str, None, None]:

        slots = cls.__dict__.get("__slots__")

                                                                      

                                                                             

                                                                        

                                                 

        if slots is None:

            slots = []

            if getattr(cls, "__weakrefoffset__", -1) != 0:

                slots.append("__weakref__")

            if getattr(cls, "__dictrefoffset__", -1) != 0:

                slots.append("__dict__")

            yield from slots

        elif isinstance(slots, str):

            yield slots

                                                                     

                                                          

        elif not hasattr(cls, "__next__"):

            yield from slots

        else:

            raise TypeError(f"Slots of '{cls.__name__}' cannot be determined")



    def _add_slots(

        cls: type[DataclassInstance], is_frozen: bool, weakref_slot: bool

    ) -> type[DataclassInstance]:

                                                                  

                                          



                                                

        if "__slots__" in cls.__dict__:

            raise TypeError(f"{cls.__name__} already specifies __slots__")



                                              

        cls_dict = dict(cls.__dict__)

        field_names = tuple(f.name for f in dataclasses.fields(cls))

                                                                   

        inherited_slots = set(

            itertools.chain.from_iterable(map(_get_slots, cls.__mro__[1:-1]))

        )

                                                                            

                                                                                

        cls_dict["__slots__"] = tuple(

            itertools.filterfalse(

                inherited_slots.__contains__,

                itertools.chain(

                                                                              

                                                        

                    field_names,

                    ("__weakref__",) if weakref_slot else (),

                ),

            ),

        )



        for field_name in field_names:

                                                                 

                                    

            cls_dict.pop(field_name, None)



                                 

        cls_dict.pop("__dict__", None)



                                                                                 

        cls_dict.pop("__weakref__", None)             



                                       

        qualname = getattr(cls, "__qualname__", None)

        cls = type(cls.__name__, cls.__bases__, cls_dict)

        if qualname is not None:

            cls.__qualname__ = qualname



        def _dataclass_getstate(self: _T) -> object:

            fields = dataclasses.fields(self)

            return [getattr(self, f.name) for f in fields]



        def _dataclass_setstate(self: _T, state: list[object]) -> None:

            fields = dataclasses.fields(self)

            for field, value in zip(fields, state):

                                                             

                object.__setattr__(self, field.name, value)



        if is_frozen:

                                                               

            if "__getstate__" not in cls_dict:

                cls.__getstate__ = _dataclass_getstate                                           

            if "__setstate__" not in cls_dict:

                cls.__setstate__ = _dataclass_setstate                              



        return cls



    params = getattr(cls, dataclasses._PARAMS)                              

    weakref_slot = getattr(params, "weakref_slot", False)

    return _add_slots(cls, params.frozen, weakref_slot)

