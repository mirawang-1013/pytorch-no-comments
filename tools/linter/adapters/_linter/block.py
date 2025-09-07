from __future__ import annotations



import dataclasses as dc

import itertools

import token

from enum import Enum

from functools import cached_property, total_ordering

from typing import Any, Optional, TYPE_CHECKING

from typing_extensions import Self





if TYPE_CHECKING:

    from collections.abc import Iterator, Sequence

    from tokenize import TokenInfo





_OVERRIDES = {"@override", "@typing_extensions.override", "@typing.override"}





@total_ordering

@dc.dataclass

class Block:

    



    class Category(str, Enum):

        CLASS = "class"

        DEF = "def"



    category: Category



                                                      

                                                                     

    tokens: Sequence[TokenInfo] = dc.field(repr=False)



                                                     

    name: str



                                                                                   

    begin: int



                                                        

    indent: int



                                                              

    dedent: int



                                 

    docstring: str



                                                                                  

                                



                                                           

                                                                          

    full_name: str = ""



                                                                        

    index: int = 0



                                                           

    is_local: bool = dc.field(default=False, repr=False)



                                                                

    is_method: bool = dc.field(default=False, repr=False)



                                                                               

    parent: Optional[int] = None



                                              

    children: list[int] = dc.field(default_factory=list)



    @property

    def start_line(self) -> int:

        

        return self.tokens[self.begin].start[0]



    @property

    def end_line(self) -> int:

        if 0 <= self.dedent < len(self.tokens):

            return self.tokens[self.dedent].start[0] - 1

        else:

            return self.tokens[-1].start[0]

                                                                         

             

                                    

             

                                                                                 



    @property

    def line_count(self) -> int:

        return self.end_line - self.start_line



    @property

    def is_class(self) -> bool:

        return self.category == Block.Category.CLASS



    @property

    def display_name(self) -> str:

        

        ending = "" if self.is_class else "()"

        return f"{self.category.value} {self.full_name}{ending}"



    @cached_property

    def decorators(self) -> list[str]:

        

        return _get_decorators(self.tokens, self.begin)



    @cached_property

    def is_override(self) -> bool:

        return not self.is_class and bool(_OVERRIDES.intersection(self.decorators))



    DATA_FIELDS = (

        "category",

        "children",

        "decorators",

        "display_name",

        "docstring",

        "full_name",

        "index",

        "is_local",

        "is_method",

        "line_count",

        "parent",

        "start_line",

    )



    def as_data(self) -> dict[str, Any]:

        d = {i: getattr(self, i) for i in self.DATA_FIELDS}

        d["category"] = d["category"].value

        return d



    @property

    def is_init(self) -> bool:

        return not self.is_class and self.name == "__init__"



    def contains(self, b: Block) -> bool:

        return self.start_line < b.start_line and self.end_line >= b.end_line



    def __eq__(self, o: object) -> bool:

        assert isinstance(o, Block)

        return o.tokens is self.tokens and o.index == self.index



    def __hash__(self) -> int:

        return super().__hash__()



    def __lt__(self, o: Self) -> bool:

        assert isinstance(o, Block) and o.tokens is self.tokens

        return o.index < self.index





_IGNORE = {token.COMMENT, token.DEDENT, token.INDENT, token.NL}





def _get_decorators(tokens: Sequence[TokenInfo], block_start: int) -> list[str]:

    def decorators() -> Iterator[str]:

        rev = reversed(range(block_start))

        newlines = (i for i in rev if tokens[i].type == token.NEWLINE)

        it = iter(itertools.chain(newlines, [-1]))

                                                             



        end = next(it, -1)                                          

        for begin in it:

            for i in range(begin + 1, end):

                t = tokens[i]

                if t.type == token.OP and t.string == "@":

                    useful = (t for t in tokens[i:end] if t.type not in _IGNORE)

                    yield "".join(s.string.strip("\n") for s in useful)

                    break

                elif t.type not in _IGNORE:

                    return                                        

            end = begin



    out = list(decorators())

    out.reverse()

    return out

