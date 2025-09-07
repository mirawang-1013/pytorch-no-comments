from __future__ import annotations



import dataclasses as dc

from enum import Enum





class LintSeverity(str, Enum):

    ERROR = "error"

    WARNING = "warning"

    ADVICE = "advice"

    DISABLED = "disabled"





@dc.dataclass

class LintMessage:

    



    code: str

    name: str

    severity: LintSeverity



    char: int | None = None

    description: str | None = None

    line: int | None = None

    original: str | None = None

    path: str | None = None

    replacement: str | None = None



    asdict = dc.asdict





@dc.dataclass

class LintResult:

    



    name: str



    line: int | None = None

    char: int | None = None

    replacement: str | None = None

    length: int | None = None                      

    description: str | None = None

    original: str | None = None



    is_recursive: bool = False                      



    @property

    def is_edit(self) -> bool:

        return None not in (self.char, self.length, self.line, self.replacement)



    def apply(self, lines: list[str]) -> None:

        if not (

            self.char is None

            or self.length is None

            or self.line is None

            or self.replacement is None

        ):

            line = lines[self.line - 1]

            before = line[: self.char]

            after = line[self.char + self.length :]

            lines[self.line - 1] = f"{before}{self.replacement}{after}"



    def contains(self, r: LintResult) -> bool:

        assert self.char is not None and self.line is not None

        assert r.char is not None and r.line is not None

        return self.line == r.line and self.char <= r.char and self.end >= r.end



    @property

    def end(self) -> int:

        assert self.char is not None and self.length is not None

        return self.char + self.length



    def as_message(self, code: str, path: str) -> LintMessage:

        d = dc.asdict(self)

        d.pop("is_recursive")

        d.pop("length")

        if self.is_edit:

                                                         

                                                 

            d["replacement"] = None



        return LintMessage(code=code, path=path, severity=LintSeverity.ERROR, **d)



    def sort_key(self) -> tuple[int, int, str]:

        line = -1 if self.line is None else self.line

        char = -1 if self.char is None else self.char

        return line, char, self.name

