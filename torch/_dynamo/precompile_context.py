import copy

import logging

import pickle

from abc import abstractmethod

from collections import defaultdict

from itertools import chain

from typing import Any, Callable, Generic, Optional, TypeVar, Union

from typing_extensions import override



from torch.compiler._cache import (

    _serialize_single_cache,

    CacheArtifact,

    CacheArtifactFactory,

    CacheArtifactManager,

    CacheArtifactsResult,

    CacheInfo,

)

from torch.utils._appending_byte_serializer import AppendingByteSerializer

from torch.utils._ordered_set import OrderedSet





"""
Classes and implementations related to precompile
"""



T = TypeVar("T")

logger = logging.getLogger(__name__)





class PrecompileCacheArtifact(CacheArtifact, Generic[T]):

    



    @override

    def populate_cache(self) -> None:

        raise RuntimeError("Precompile cache artifacts do not populate caches")



    @override

    def precompile_compatible(self) -> bool:

        return True



    @abstractmethod

    def after_deserialization(self) -> T:

        

        ...





class EditablePrecompileCacheArtifact(Generic[T]):

    



    def __init__(self, artifact_type: str, content: Any, key: str) -> None:

                                                                

                                                                                  

        self.content = copy.deepcopy(content)

        self.key = key

        self.artifact_type = artifact_type



    def real_encode(self) -> PrecompileCacheArtifact[T]:

        

        content = pickle.dumps(self.content)

        artifact = CacheArtifactFactory.encode_create(

            self.artifact_type, self.key, content

        )

        assert isinstance(artifact, PrecompileCacheArtifact)

        return artifact



    def edit_contents(self, edit_fn: Callable[..., Any]) -> None:

        

        self.content = edit_fn(self.content)





class PrecompileContext(CacheArtifactManager):

    



                                   

                                                                                

                                                          

                                                                                  

                                                                   

    _new_cache_artifacts_by_key: dict[

        str, Union[EditablePrecompileCacheArtifact[object], CacheArtifact]

    ] = {}

    _new_cache_artifacts: CacheArtifactsResult = defaultdict(list)

                                                                              

                                                             

    _seen_artifacts: OrderedSet[CacheArtifact] = OrderedSet()

                                                                                    

                                                

                                                                                   

    _serializer: AppendingByteSerializer[tuple[str, list[CacheArtifact]]] = (

        AppendingByteSerializer(serialize_fn=_serialize_single_cache)

    )

    _cache_info: CacheInfo = CacheInfo()



    @classmethod

    def clear(cls) -> None:

        cls._new_cache_artifacts_by_key.clear()

        super().clear()



    @override

    @classmethod

    def record_artifact(

        cls,

        artifact_type: str,

        key: str,

        content: Any,

        editable: bool = False,

    ) -> None:

        

        artifact: Union[EditablePrecompileCacheArtifact[object], CacheArtifact]

        if editable:

            artifact = EditablePrecompileCacheArtifact(artifact_type, content, key)

        else:

            artifact = CacheArtifactFactory.encode_create(artifact_type, key, content)

                                                                                 

                                                                                

                                                                             

                                                                                       

                         

            if artifact in cls._seen_artifacts:

                return

            cls._seen_artifacts.add(artifact)



        cls._new_cache_artifacts_by_key[key] = artifact



    @classmethod

    def _save_artifacts_by_type(cls) -> None:

        

        for artifact in cls._new_cache_artifacts_by_key.values():

            if isinstance(artifact, EditablePrecompileCacheArtifact):

                artifact = artifact.real_encode()

            cls._new_cache_artifacts[artifact.__class__.type()].append(artifact)

        cls._new_cache_artifacts_by_key.clear()



    @classmethod

    def edit_artifact(cls, key: str, edit_fn: Callable[..., Any]) -> None:

        

        assert key in cls._new_cache_artifacts_by_key, (

            f"Key {key} not found in artifacts"

        )

        artifact = cls._new_cache_artifacts_by_key[key]

        assert isinstance(artifact, EditablePrecompileCacheArtifact), (

            "Artifact is not editable"

        )

        artifact.edit_contents(edit_fn)



    @classmethod

    def serialize_artifact_by_key(cls, key: str) -> Optional[CacheArtifact]:

        

        result = cls._new_cache_artifacts_by_key.get(key, None)

        if isinstance(result, EditablePrecompileCacheArtifact):

            result = result.real_encode()

        return result



    @classmethod

    def serialize(cls) -> Optional[tuple[bytes, CacheInfo]]:

        cls._save_artifacts_by_type()

                                                                  

        if "precompile_dynamo" not in cls._new_cache_artifacts:

            return None

        return super().serialize()



    @staticmethod

    def populate_caches(artifacts: CacheArtifactsResult) -> CacheInfo:

        PrecompileContext._ensure_cache_artifacts_registered()



        artifacts_by_key = {}

        cache_info = CacheInfo()

        for artifact in chain(*artifacts.values()):

            if artifact.type() == "autotune":

                                                   

                artifact.populate_cache()

            else:

                artifacts_by_key[artifact.key] = artifact

            cache_info.add(artifact)



        from torch._dynamo.package import _BackendId, DynamoCache



        for dynamo_entry in artifacts["precompile_dynamo"]:

            assert isinstance(dynamo_entry, PrecompileCacheArtifact)

            cache_entry = dynamo_entry.after_deserialization()

                                                       

            backends = cache_entry.backend_ids

            backend_content: dict[_BackendId, PrecompileCacheArtifact[Any]] = {}

            for id_ in backends:

                assert id_ in artifacts_by_key, f"Backend {id_} not found in artifacts"

                artifact = artifacts_by_key[id_]

                assert isinstance(artifact, PrecompileCacheArtifact)

                backend_content[id_] = artifact

            DynamoCache.write(cache_entry, backend_content, dynamo_entry.key)



        return cache_info



    @classmethod

    def _ensure_cache_artifacts_registered(cls) -> None:

        from torch._dynamo.package import _DynamoCacheArtifact              

        from torch._functorch._aot_autograd.autograd_cache import (              

            BundledAOTAutogradCacheArtifact,

        )

