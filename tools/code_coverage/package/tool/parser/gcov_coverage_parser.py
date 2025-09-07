from __future__ import annotations



from typing import Any



from .coverage_record import CoverageRecord





class GcovCoverageParser:

    



    def __init__(self, llvm_coverage: dict[str, Any]) -> None:

        self._llvm_coverage = llvm_coverage



    @staticmethod

    def _skip_coverage(path: str) -> bool:

        

        return "third-party" in path



    def parse(self) -> list[CoverageRecord]:

                                                              

                                                               

        records: list[CoverageRecord] = []

        for file_info in self._llvm_coverage["files"]:

            filepath = file_info["file"]

            if self._skip_coverage(filepath):

                continue

                             

            covered_lines: set[int] = set()

            uncovered_lines: set[int] = set()

            for line in file_info["lines"]:

                line_number = line["line_number"]

                count = line["count"]

                if count == 0:

                    uncovered_lines.update([line_number])

                else:

                    covered_lines.update([line_number])



            records.append(

                CoverageRecord(filepath, sorted(covered_lines), sorted(uncovered_lines))

            )



        return records

