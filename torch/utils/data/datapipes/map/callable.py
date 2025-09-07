                          

from typing import Callable, TypeVar



from torch.utils.data.datapipes._decorator import functional_datapipe

from torch.utils.data.datapipes.datapipe import MapDataPipe

from torch.utils.data.datapipes.utils.common import _check_unpickable_fn





__all__ = ["MapperMapDataPipe", "default_fn"]





_T_co = TypeVar("_T_co", covariant=True)





                                               

                                                           

                           

def default_fn(data):

    return data





@functional_datapipe("map")

class MapperMapDataPipe(MapDataPipe[_T_co]):

    



    datapipe: MapDataPipe

    fn: Callable



    def __init__(

        self,

        datapipe: MapDataPipe,

        fn: Callable = default_fn,

    ) -> None:

        super().__init__()

        self.datapipe = datapipe

        _check_unpickable_fn(fn)

        self.fn = fn                            



    def __len__(self) -> int:

        return len(self.datapipe)



    def __getitem__(self, index) -> _T_co:

        return self.fn(self.datapipe[index])

