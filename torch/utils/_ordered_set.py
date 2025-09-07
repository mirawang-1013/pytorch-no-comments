from __future__ import annotations



from collections.abc import (

    Hashable,

    Iterable,

    Iterator,

    MutableSet,

    Reversible,

    Set as AbstractSet,

)

from typing import Any, cast, Optional, TypeVar





T = TypeVar("T", bound=Hashable)

T_co = TypeVar("T_co", bound=Hashable, covariant=True)



__all__ = ["OrderedSet"]





class OrderedSet(MutableSet[T], Reversible[T]):

    



    __slots__ = ("_dict",)



    def __init__(self, iterable: Optional[Iterable[T]] = None):

        self._dict = dict.fromkeys(iterable, None) if iterable is not None else {}



    @staticmethod

    def _from_dict(dict_inp: dict[T, None]) -> OrderedSet[T]:

        s: OrderedSet[T] = OrderedSet()

        s._dict = dict_inp

        return s



     

                                          

     

    def __contains__(self, elem: object) -> bool:

        return elem in self._dict



    def __iter__(self) -> Iterator[T]:

        return iter(self._dict)



    def __len__(self) -> int:

        return len(self._dict)



    def __reversed__(self) -> Iterator[T]:

        return reversed(self._dict)



    def add(self, elem: T) -> None:

        self._dict[elem] = None



    def discard(self, elem: T) -> None:

        self._dict.pop(elem, None)



    def clear(self) -> None:

                                                    

        self._dict.clear()



                                                                



    @classmethod

    def _wrap_iter_in_set(cls, other: Any) -> Any:

        



        if not isinstance(other, AbstractSet) and isinstance(other, Iterable):

            return cls(other)

        else:

            return other



    def pop(self) -> T:

        if not self:

            raise KeyError("pop from an empty set")

        return self._dict.popitem()[0]



    def copy(self) -> OrderedSet[T]:

        return OrderedSet._from_dict(self._dict.copy())



    def difference(self, *others: Iterable[T]) -> OrderedSet[T]:

        res = self.copy()

        res.difference_update(*others)

        return res



    def difference_update(self, *others: Iterable[T]) -> None:

        for other in others:

            self -= other                          



    def update(self, *others: Iterable[T]) -> None:

        for other in others:

            self |= other



    def intersection(self, *others: Iterable[T]) -> OrderedSet[T]:

        res = self.copy()

        for other in others:

            if other is not self:

                res &= other                          

        return res



    def intersection_update(self, *others: Iterable[T]) -> None:

        for other in others:

            self &= other                          



    def issubset(self, other: Iterable[T]) -> bool:

        return self <= self._wrap_iter_in_set(other)



    def issuperset(self, other: Iterable[T]) -> bool:

        return self >= self._wrap_iter_in_set(other)



    def symmetric_difference(self, other: Iterable[T]) -> OrderedSet[T]:

        return self ^ other                          



    def symmetric_difference_update(self, other: Iterable[T]) -> None:

        self ^= other                          



    def union(self, *others: Iterable[T]) -> OrderedSet[T]:

        res = self.copy()

        for other in others:

            if other is self:

                continue

            res |= other

        return res



                                                              

                           

    def __sub__(self, other: AbstractSet[T_co]) -> OrderedSet[T]:

                                                 

        if isinstance(other, OrderedSet) and (len(self) * 4) > len(other):

            out = self.copy()

            out -= other

            return out

        return cast(OrderedSet[T], super().__sub__(other))



    def __ior__(self, other: Iterable[T]) -> OrderedSet[T]:                                                 

        if isinstance(other, OrderedSet):

            self._dict.update(other._dict)

            return self

        return super().__ior__(other)                          



    def __eq__(self, other: object) -> bool:

        if isinstance(other, OrderedSet):

            return self._dict == other._dict

        return super().__eq__(other)



    def __ne__(self, other: object) -> bool:

        if isinstance(other, OrderedSet):

            return self._dict != other._dict

        return super().__ne__(other)



    def __or__(self, other: AbstractSet[T_co]) -> OrderedSet[T]:

        return cast(OrderedSet[T], super().__or__(other))



    def __and__(self, other: AbstractSet[T_co]) -> OrderedSet[T]:

                                                                                

        if isinstance(other, OrderedSet) and len(self) < len(other):

            return other & self

        return cast(OrderedSet[T], super().__and__(other))



    def __xor__(self, other: AbstractSet[T_co]) -> OrderedSet[T]:

        return cast(OrderedSet[T], super().__xor__(other))



    def __repr__(self) -> str:

        return f"{self.__class__.__name__}({list(self)})"



    def __getstate__(self) -> list[T]:

        return list(self._dict.keys())



    def __setstate__(self, state: list[T]) -> None:

        self._dict = dict.fromkeys(state, None)



    def __reduce__(self) -> tuple[type[OrderedSet[T]], tuple[list[T]]]:

        return (OrderedSet, (list(self),))

