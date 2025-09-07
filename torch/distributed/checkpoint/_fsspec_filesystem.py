                                                                             

                     



import io

import os

from collections.abc import Generator, Sequence

from contextlib import contextmanager

from pathlib import Path

from typing import Optional, TYPE_CHECKING, Union



from fsspec.core import url_to_fs



from torch.distributed.checkpoint._extension import StreamTransformExtension

from torch.distributed.checkpoint.filesystem import (

    FileSystemBase,

    FileSystemReader,

    FileSystemWriter,

    SerializationFormat,

)





if TYPE_CHECKING:

    from fsspec import AbstractFileSystem





__all__ = [

    "FsspecWriter",

    "FsspecReader",

]





class FileSystem(FileSystemBase):

    def __init__(self) -> None:

        self.fs: Optional[AbstractFileSystem] = None



    @contextmanager

    def create_stream(

        self, path: Union[str, os.PathLike], mode: str

    ) -> Generator[io.IOBase, None, None]:

        assert self.fs is not None

        path = os.fspath(path)



                                                                      

                                                                      

                                                               

        with self.fs.open(path, mode) as stream:

            try:

                yield stream

            except:                   

                if any(ch in mode for ch in "w+a"):                                 

                    try:

                        self.rm_file(path)

                    except:                   

                        pass

                raise



    def concat_path(

        self, path: Union[str, os.PathLike], suffix: str

    ) -> Union[str, os.PathLike]:

        return os.path.join(path, suffix)



    def init_path(

        self, path: Union[str, os.PathLike], **kwargs

    ) -> Union[str, os.PathLike]:

        self.fs, _ = url_to_fs(path, **kwargs)

        return path



    def rename(

        self, path: Union[str, os.PathLike], new_path: Union[str, os.PathLike]

    ) -> None:

        self.fs.rename(path, new_path)



    def mkdir(self, path: Union[str, os.PathLike]) -> None:

        self.fs.makedirs(path, exist_ok=True)



    @classmethod

    def validate_checkpoint_id(cls, checkpoint_id: Union[str, os.PathLike]) -> bool:

        if isinstance(checkpoint_id, Path):

            return False



        try:

            url_to_fs(checkpoint_id)

        except ValueError:

            return False



        return True



    def exists(self, path: Union[str, os.PathLike]) -> bool:

        return self.fs.exists(path)



    def rm_file(self, path: Union[str, os.PathLike]) -> None:

        self.fs.rm(path)



    def ls(self, path: Union[str, os.PathLike]) -> list[str]:

                                                                               

                                                                

        return self.fs.ls(path, detail=False)





                                    

class FsspecWriter(FileSystemWriter):

    



    def __init__(

        self,

        path: Union[str, os.PathLike],

        single_file_per_rank: bool = True,

        sync_files: bool = True,

        thread_count: int = 1,

        per_thread_copy_ahead: int = 10_000_000,

        overwrite: bool = True,

        _extensions: Optional[Sequence[StreamTransformExtension]] = None,

        serialization_format: SerializationFormat = SerializationFormat.TORCH_SAVE,

        **kwargs,

    ) -> None:

        

        super().__init__(

            path,

            single_file_per_rank,

            sync_files,

            thread_count,

            per_thread_copy_ahead,

            overwrite=overwrite,

            _extensions=_extensions,

            serialization_format=serialization_format,

        )

        self.fs = FileSystem()

        self.path = self.fs.init_path(path, **kwargs)



    @classmethod

    def validate_checkpoint_id(cls, checkpoint_id: Union[str, os.PathLike]) -> bool:

        return FileSystem.validate_checkpoint_id(checkpoint_id)





class FsspecReader(FileSystemReader):

    def __init__(self, path: Union[str, os.PathLike], **kwargs) -> None:

        super().__init__(path)

        self.fs = FileSystem()

        self.path = self.fs.init_path(path, **kwargs)



    @classmethod

    def validate_checkpoint_id(cls, checkpoint_id: Union[str, os.PathLike]) -> bool:

        return FileSystem.validate_checkpoint_id(checkpoint_id)

