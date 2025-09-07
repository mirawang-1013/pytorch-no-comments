from collections.abc import Iterator

from io import IOBase

from typing import Optional



from torch.utils.data.datapipes._decorator import functional_datapipe

from torch.utils.data.datapipes.datapipe import IterDataPipe





__all__ = ["StreamReaderIterDataPipe"]





@functional_datapipe("read_from_stream")

class StreamReaderIterDataPipe(IterDataPipe[tuple[str, bytes]]):

    



    def __init__(

        self, datapipe: IterDataPipe[tuple[str, IOBase]], chunk: Optional[int] = None

    ):

        self.datapipe = datapipe

        self.chunk = chunk



    def __iter__(self) -> Iterator[tuple[str, bytes]]:

        for furl, stream in self.datapipe:

            while True:

                d = stream.read(self.chunk)

                if not d:

                    stream.close()

                    break

                yield (furl, d)

