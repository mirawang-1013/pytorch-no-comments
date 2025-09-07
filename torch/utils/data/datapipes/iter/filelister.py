from collections.abc import Iterator, Sequence

from typing import Union



from torch.utils.data.datapipes._decorator import functional_datapipe

from torch.utils.data.datapipes.datapipe import IterDataPipe

from torch.utils.data.datapipes.iter.utils import IterableWrapperIterDataPipe

from torch.utils.data.datapipes.utils.common import get_file_pathnames_from_root





__all__ = ["FileListerIterDataPipe"]





@functional_datapipe("list_files")

class FileListerIterDataPipe(IterDataPipe[str]):

    



    def __init__(

        self,

        root: Union[str, Sequence[str], IterDataPipe] = ".",

        masks: Union[str, list[str]] = "",

        *,

        recursive: bool = False,

        abspath: bool = False,

        non_deterministic: bool = False,

        length: int = -1,

    ) -> None:

        super().__init__()

        if isinstance(root, str):

            root = [root]

        if not isinstance(root, IterDataPipe):

            root = IterableWrapperIterDataPipe(root)

        self.datapipe: IterDataPipe = root

        self.masks: Union[str, list[str]] = masks

        self.recursive: bool = recursive

        self.abspath: bool = abspath

        self.non_deterministic: bool = non_deterministic

        self.length: int = length



    def __iter__(self) -> Iterator[str]:

        for path in self.datapipe:

            yield from get_file_pathnames_from_root(

                path, self.masks, self.recursive, self.abspath, self.non_deterministic

            )



    def __len__(self) -> int:

        if self.length == -1:

            raise TypeError(f"{type(self).__name__} instance doesn't have valid length")

        return self.length

