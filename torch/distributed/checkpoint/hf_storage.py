                          

import dataclasses

import json

import logging

import queue

import threading

from typing import Any, Optional



import torch

from torch.distributed.checkpoint import FileSystemReader, FileSystemWriter

from torch.distributed.checkpoint._consolidate_hf_safetensors import (

    consolidate_safetensors_files,

)

from torch.distributed.checkpoint._hf_utils import (

    _gen_file_name,

    _HFStorageInfo,

    _metadata_fn,

    CUSTOM_METADATA_KEY,

    SAVED_OFFSETS_KEY,

    SHARDED_DIR_NAME,

    SUFFIX,

)

from torch.distributed.checkpoint.filesystem import SerializationFormat

from torch.distributed.checkpoint.metadata import (

    ChunkStorageMetadata,

    Metadata,

    MetadataIndex,

    StorageMeta,

    TensorProperties,

    TensorStorageMetadata,

)

from torch.distributed.checkpoint.planner import (

    LoadPlan,

    LoadPlanner,

    ReadItem,

    SavePlan,

    SavePlanner,

    WriteItem,

)

from torch.distributed.checkpoint.storage import WriteResult

from torch.futures import Future





logger: logging.Logger = logging.getLogger(__name__)



__all__ = ["HuggingFaceStorageWriter", "HuggingFaceStorageReader"]





class HuggingFaceStorageWriter(FileSystemWriter):

    



    def __init__(

        self,

        path: str,

        fqn_to_index_mapping: Optional[dict[str, int]] = None,

        thread_count: int = 1,

        save_distributed: bool = False,

        enable_consolidation: bool = False,

        thread_count_consolidation: int = 1,

    ) -> None:

        



        super().__init__(

            path=path,

            serialization_format=SerializationFormat.SAFETENSORS,

            thread_count=thread_count,

        )

        self.fqn_to_index_mapping: Optional[dict[str, int]] = fqn_to_index_mapping

        self.save_distributed: bool = save_distributed

        self.enable_consolidation: bool = enable_consolidation

        self.consolidated_output_path: Optional[str] = None

        if self.enable_consolidation:

            self.consolidated_output_path = str(self.path)

            self.path = self.fs.concat_path(self.path, SHARDED_DIR_NAME)

        self.thread_count_consolidation = thread_count_consolidation



    def prepare_global_plan(self, plans: list[SavePlan]) -> list[SavePlan]:

        new_plans = []

        for i, plan in enumerate(plans, start=1):

            storage_data: dict[str, Any] = {}

            if self.fqn_to_index_mapping is not None:

                storage_data["fqn_to_index_mapping"] = self.fqn_to_index_mapping

            if self.save_distributed:

                storage_data["shard_index"] = i



            new_plans.append(dataclasses.replace(plan, storage_data=storage_data))



        return new_plans



    def write_data(

        self,

        plan: SavePlan,

        planner: SavePlanner,

    ) -> Future[list[WriteResult]]:

        if len(plan.items) == 0:

            fut: Future = Future()

            fut.set_result([])

            return fut



                                                      

        storage_data: dict[str, Any] = plan.storage_data

        storage_plan: Optional[dict[str, int]] = None

        shard_index: Optional[int] = None

        if "fqn_to_index_mapping" in storage_data:

            storage_plan = storage_data["fqn_to_index_mapping"]

        if "shard_index" in storage_data:

            shard_index = storage_data["shard_index"]



        buckets = self._split_by_storage_plan(storage_plan, plan.items)

        highest_index = max(storage_plan.values()) if storage_plan is not None else 1



        file_queue: queue.Queue = queue.Queue()

        for file_index, write_items in buckets.items():

            file_name = _gen_file_name(file_index, highest_index, shard_index)

            file_queue.put(

                (self.fs.concat_path(self.path, file_name), file_name, write_items)

            )



        return super()._write_data(planner, file_queue)



    def finish(self, metadata: Metadata, results: list[list[WriteResult]]) -> None:

        if self.save_distributed and not self.enable_consolidation:

                                                                  

                                                                  

                                                              

                                                                  

            logger.info("Not consolidating sharded checkpoint in finish step.")

            return

        if self.save_distributed:

            fqn_to_index_mapping: dict[str, int] = (

                self.fqn_to_index_mapping

                if self.fqn_to_index_mapping is not None

                else dict.fromkeys(metadata.state_dict_metadata.keys(), 1)

            )



            return consolidate_safetensors_files(

                input_dir=str(self.path),

                output_dir=self.consolidated_output_path,                          

                num_threads=self.thread_count_consolidation,

                fqn_to_index_mapping=fqn_to_index_mapping,

            )



                                                                              

                                           

        metadata_to_write = {}

        storage_md = {}

        total_size = 0

        for wr_list in results:

            storage_md.update(

                {wr.index.fqn: wr.storage_data.relative_path for wr in wr_list}

            )

            total_size += sum([wr.storage_data.length for wr in wr_list])

        metadata_to_write["metadata"] = {"total_size": total_size}

        metadata_to_write["weight_map"] = storage_md



        metadata_path = self.fs.concat_path(self.path, f"{_metadata_fn}")

        with self.fs.create_stream(metadata_path, "w") as metadata_file:

            json.dump(metadata_to_write, metadata_file, indent=2)



    def _split_by_storage_plan(

        self, storage_plan: Optional[dict[str, int]], items: list[WriteItem]

    ) -> dict[int, list[WriteItem]]:

                                                 

        if storage_plan is None:

            return {1: items}



        buckets = {}

        for item in items:

            key = item.index.fqn



            idx = storage_plan[key]

            if idx not in buckets:

                buckets[idx] = [item]

            else:

                buckets[idx].append(item)



        return buckets



    @property

    def metadata_path(self) -> str:

        return _metadata_fn





class HuggingFaceStorageReader(FileSystemReader):

    



    def __init__(self, path: str, thread_count: int = 1) -> None:

        



        super().__init__(path=path)

        self.thread_count = thread_count



    def _process_read_request(self, f, req: ReadItem, planner: LoadPlanner) -> None:

        

                                                                       

        slices = tuple(

            slice(offset, offset + length)

            for offset, length in zip(req.storage_offsets, req.lengths)

        )

        tensor = f.get_slice(req.storage_index.fqn)[slices]

        target_tensor = planner.resolve_tensor(req).detach()



        assert target_tensor.size() == tensor.size(), (

            f"req {req.storage_index} mismatch sizes {target_tensor.size()} vs {tensor.size()}"

        )



        target_tensor.copy_(tensor)

        planner.commit_tensor(req, target_tensor)



    def _read_files_from_queue(

        self,

        file_queue: queue.Queue,

        result_queue: queue.Queue,

        planner: LoadPlanner,

    ) -> None:

        from safetensors import safe_open                        



        try:

            while True:

                file_name, reqs = file_queue.get_nowait()

                with safe_open(filename=file_name, framework="pt") as f:

                    for req in reqs:

                        self._process_read_request(f, req, planner)

                result_queue.put(True)                                            

        except queue.Empty:

            pass



    def read_data(self, plan: LoadPlan, planner: LoadPlanner) -> Future[None]:

        from safetensors import safe_open                        



        per_file: dict[str, list[ReadItem]] = {}



        for read_item in plan.items:

            item_md: _HFStorageInfo = self.storage_data[read_item.storage_index]

            file_name = item_md.relative_path

            per_file.setdefault(file_name, []).append(read_item)



        if self.thread_count <= 1 or len(per_file) <= 1:

            for file_name, reqs in per_file.items():

                with safe_open(filename=file_name, framework="pt") as f:

                    for req in reqs:

                        self._process_read_request(f, req, planner)

        else:

                                                          

            file_queue: queue.Queue = queue.Queue()

            result_queue: queue.Queue = queue.Queue()



                                                  

            for file_name, reqs in per_file.items():

                file_queue.put((file_name, reqs))



                                             

            threads = []

            num_threads = min(self.thread_count, len(per_file))

            for _ in range(num_threads):

                t = threading.Thread(

                    target=self._read_files_from_queue,

                    args=(file_queue, result_queue, planner),

                )

                t.start()

                threads.append(t)



                                              

            for t in threads:

                t.join()



                                               

            processed_count = 0

            try:

                while True:

                    result_queue.get_nowait()

                    processed_count += 1

            except queue.Empty:

                pass



            assert processed_count == len(per_file), (

                f"Not all files were processed: {processed_count} out of {len(per_file)}"

            )



        fut: Future = Future()

        fut.set_result(None)

        return fut



    def read_metadata(self) -> Metadata:

        from safetensors import safe_open                        

        from safetensors.torch import _getdtype                        



        state_dict_metadata: dict[str, TensorStorageMetadata] = {}

        storage_data: dict[MetadataIndex, _HFStorageInfo] = {}



        safetensors_files = []

        for file in self.fs.ls(self.path):

            if file.endswith(SUFFIX):

                safetensors_files.append(file)



        for safetensor_file in safetensors_files:

            with safe_open(safetensor_file, framework="pt") as f:

                keys = f.keys()

                extra_metadata = f.metadata()



                dcp_sharding_info = None

                if extra_metadata and extra_metadata.get(CUSTOM_METADATA_KEY):

                    dcp_sharding_info = json.loads(

                        extra_metadata.get(CUSTOM_METADATA_KEY)

                    )



                for key in keys:

                    shape = f.get_slice(key).get_shape()

                    dtype = f.get_slice(key).get_dtype()

                                                   

                    if dcp_sharding_info is not None:

                        offset = dcp_sharding_info[key][SAVED_OFFSETS_KEY]

                    else:

                        offset = [0] * len(shape)



                    if key not in state_dict_metadata:

                        state_dict_metadata[key] = TensorStorageMetadata(

                            properties=TensorProperties(dtype=_getdtype(dtype)),

                            size=torch.Size(

                                [saved + offset for saved, offset in zip(shape, offset)]

                            ),

                            chunks=[

                                ChunkStorageMetadata(

                                    offsets=torch.Size(offset),

                                    sizes=torch.Size(shape),

                                )

                            ],

                        )

                    else:

                        state_dict_metadata[key].chunks.append(

                            ChunkStorageMetadata(

                                torch.Size(offset), sizes=torch.Size(shape)

                            )

                        )

                        size = list(state_dict_metadata[key].size)

                        for i in range(len(size)):

                            size[i] = max(size[i], shape[i] + offset[i])

                        state_dict_metadata[key].size = torch.Size(size)



                                            

                    if dcp_sharding_info is not None:

                        metadata_index = MetadataIndex(

                            fqn=key, offset=dcp_sharding_info[key][SAVED_OFFSETS_KEY]

                        )

                    else:

                        metadata_index = MetadataIndex(fqn=key, offset=[0] * len(shape))

                    storage_data[metadata_index] = _HFStorageInfo(

                        relative_path=safetensor_file,

                        shape=torch.Size(shape),

                        dtype=_getdtype(dtype),

                    )



        metadata = Metadata(

            state_dict_metadata=state_dict_metadata,                          

            storage_data=storage_data,

        )



        if getattr(metadata, "storage_meta", None) is None:

            metadata.storage_meta = StorageMeta()

        metadata.storage_meta.load_id = self.load_id                            



        return metadata

