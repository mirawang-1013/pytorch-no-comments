                          

from collections.abc import Sized

from typing import TypeVar



from torch.utils.data.datapipes._decorator import functional_datapipe

from torch.utils.data.datapipes.datapipe import MapDataPipe





__all__ = ["ConcaterMapDataPipe", "ZipperMapDataPipe"]



_T_co = TypeVar("_T_co", covariant=True)





@functional_datapipe("concat")

class ConcaterMapDataPipe(MapDataPipe):

    



    datapipes: tuple[MapDataPipe]



    def __init__(self, *datapipes: MapDataPipe):

        if len(datapipes) == 0:

            raise ValueError("Expected at least one DataPipe, but got nothing")

        if not all(isinstance(dp, MapDataPipe) for dp in datapipes):

            raise TypeError("Expected all inputs to be `MapDataPipe`")

        if not all(isinstance(dp, Sized) for dp in datapipes):

            raise TypeError("Expected all inputs to be `Sized`")

        self.datapipes = datapipes                            



    def __getitem__(self, index) -> _T_co:                          

        offset = 0

        for dp in self.datapipes:

            if index - offset < len(dp):

                return dp[index - offset]

            else:

                offset += len(dp)

        raise IndexError(f"Index {index} is out of range.")



    def __len__(self) -> int:

        return sum(len(dp) for dp in self.datapipes)





@functional_datapipe("zip")

class ZipperMapDataPipe(MapDataPipe[tuple[_T_co, ...]]):

    



    datapipes: tuple[MapDataPipe[_T_co], ...]



    def __init__(self, *datapipes: MapDataPipe[_T_co]) -> None:

        if len(datapipes) == 0:

            raise ValueError("Expected at least one DataPipe, but got nothing")

        if not all(isinstance(dp, MapDataPipe) for dp in datapipes):

            raise TypeError("Expected all inputs to be `MapDataPipe`")

        if not all(isinstance(dp, Sized) for dp in datapipes):

            raise TypeError("Expected all inputs to be `Sized`")

        self.datapipes = datapipes



    def __getitem__(self, index) -> tuple[_T_co, ...]:

        res = []

        for dp in self.datapipes:

            try:

                res.append(dp[index])

            except IndexError as e:

                raise IndexError(

                    f"Index {index} is out of range for one of the input MapDataPipes {dp}."

                ) from e

        return tuple(res)



    def __len__(self) -> int:

        return min(len(dp) for dp in self.datapipes)

