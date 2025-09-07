import copy

import dataclasses

import logging

import os

import shutil

import uuid

from pathlib import Path

from typing import Optional



from torch._dynamo.utils import counters, dynamo_timed, set_feature_use

from torch._utils_internal import justknobs_check

from torch.utils._filelock import FileLock



from .runtime.runtime_utils import triton_cache_dir

from .utils import _IS_WINDOWS, GPU_KERNEL_BIN_EXTS





log = logging.getLogger(__name__)





@dataclasses.dataclass(frozen=True)

class TritonBundleEntry:

    



    kernel_hash: str

    device: int

    directory: str





@dataclasses.dataclass(frozen=True)

class TritonKernelArtifact:

    



    filename: str

    payload: bytes = dataclasses.field(repr=False)                         





@dataclasses.dataclass(frozen=True)

class StaticallyLaunchedAutotuner:

    



    cache_key: str

    kernel_name: str

    kernel: "CachingAutotuner"                                           





@dataclasses.dataclass(frozen=True)

class TritonKernelArtifacts:

    



    kernel_hash: str

    device: int

    artifacts: list[TritonKernelArtifact]





@dataclasses.dataclass(frozen=True)

class TritonBundlerMetadata:

    



    cached_kernel_names: list[str]

    statically_launched_kernel_names: list[str]





@dataclasses.dataclass(frozen=True)

class TritonBundle:

    



    kernel_artifacts: list[TritonKernelArtifacts]

    static_autotuners: list[StaticallyLaunchedAutotuner]





class TritonBundler:

    



    _entries: Optional[list[TritonBundleEntry]] = None

    _static_autotuners: Optional[list[StaticallyLaunchedAutotuner]] = None



                                                                      

                                                          

    _REPLACE_BYTES: bytes = b"[REPLACE]"



    @staticmethod

    def is_enabled() -> bool:

        from torch._inductor import config



        if config.force_disable_caches:

            return False



        if (b := config.bundle_triton_into_fx_graph_cache) is not None:

            return b



        if not config.is_fbcode():

            return False



        return justknobs_check(

            "pytorch/remote_cache:bundle_triton_into_fx_graph_cache_v2"

        )



    @classmethod

    def begin_compile(cls) -> None:

        

        if not TritonBundler.is_enabled():

            return

        log.debug("TritonBundler.begin_compile is called")

        assert cls._entries is None

        cls._entries = []

        cls._static_autotuners = []



    @classmethod

    def end_compile(cls) -> None:

        

        log.debug("TritonBundler.end_compile is called")

        cls._entries = None

        cls._static_autotuners = None



    @classmethod

    def put(cls, kernel_hash: str, device: int) -> None:

        

        if (entries := cls._entries) is not None:

            entries.append(

                TritonBundleEntry(kernel_hash, device, triton_cache_dir(device))

            )



    @classmethod

    def put_static_autotuner(cls, key: str, kernel: "CachingAutotuner") -> None:                                           

        from torch._inductor import config



        assert config.use_static_cuda_launcher

        if (entries := cls._static_autotuners) is not None:

                                                                         

                              

            old_values = kernel.prepare_for_pickle()

            new_kernel = copy.deepcopy(kernel)

            new_kernel.prepare_for_caching()

            new_kernel._reload_kernel = None



            entries.append(

                StaticallyLaunchedAutotuner(

                    key,

                    new_kernel.inductor_meta.get("kernel_name", "unknown_kernel"),

                    new_kernel,

                )

            )



                                                             

            (

                kernel.fn.fn,

                kernel.fn.__globals__,

                kernel.fn.used_global_vals,

                kernel.fn.repr,

                kernel.launchers,

                hash_lock,

            ) = old_values

            kernel.fn._hash_lock = hash_lock



    @classmethod

    def collect_static_autotuners(

        cls,

    ) -> tuple[list[StaticallyLaunchedAutotuner], list[str]]:

        if not cls._static_autotuners:

            return [], []

        else:

            log.info(

                "Saving %d statically launchable CachingAutotuners",

                len(cls._static_autotuners),

            )

            static_autotuner_names = [i.kernel_name for i in cls._static_autotuners]

            counters["inductor"]["triton_bundler_save_static_autotuner"] += 1

            return cls._static_autotuners, static_autotuner_names



    @classmethod

    def load_autotuners(

        cls, static_autotuners: Optional[list[StaticallyLaunchedAutotuner]]

    ) -> list[str]:

        

        if not static_autotuners:

            return []



        from torch._inductor.async_compile import CompiledTritonKernels

        from torch._inductor.codecache import StaticAutotunerFuture



        log.info("Loading %d statically launchable autotuners", len(static_autotuners))

        kernel_names = []

        with dynamo_timed("TritonBundler.load_cached_static_autotuners"):

            for result in static_autotuners:

                try:

                                                                  

                    for compile_result in result.kernel.compile_results:

                        compile_result.reload_cubin_path()

                except RuntimeError as e:

                    log.warning(

                        "Failed to reload cubin file statically launchable autotuner %s: %s",

                        result.kernel_name,

                        e,

                    )

                    continue

                                                                               

                                                                              

                                                                             

                                                 

                CompiledTritonKernels._cache[result.cache_key] = StaticAutotunerFuture(

                    result.kernel

                )

                counters["inductor"]["triton_bundler_load_static_autotuner"] += 1

                kernel_names.append(result.kernel_name)

        return kernel_names



    @classmethod

    def collect(

        cls,

    ) -> tuple[TritonBundle, Optional[TritonBundlerMetadata]]:

        

        from torch._inductor import config



        if not TritonBundler.is_enabled():

            cls.end_compile()

            set_feature_use("triton_bundling", False)

            return TritonBundle([], []), None

        set_feature_use("triton_bundling", True)



        with dynamo_timed(key="TritonBundler.collect", log_pt2_compile_event=True):

            entries = cls._entries

            if entries is not None:

                result: list[TritonKernelArtifacts] = []

                kernel_names: list[str] = []

                for entry in entries:

                    artifacts: list[TritonKernelArtifact] = []

                    path = os.path.join(entry.directory, entry.kernel_hash)

                    if not os.path.exists(path):

                        continue

                    for filename in os.listdir(path):

                        filepath = os.path.join(path, filename)

                        try:

                            assert os.path.isfile(filepath)

                            with open(filepath, "rb") as file:

                                payload = file.read()

                                if filepath.endswith(".json"):

                                                                         

                                    if TritonBundler._REPLACE_BYTES in payload:

                                        log.warning(

                                            "Bundle contains illegal %s, payload: %s",

                                            TritonBundler._REPLACE_BYTES,

                                            payload,

                                        )

                                        raise AssertionError(

                                            "Bundle contains illegal bytes"

                                        )

                                                                  

                                    payload = payload.replace(

                                        str.encode(path), TritonBundler._REPLACE_BYTES

                                    )

                                artifacts.append(

                                    TritonKernelArtifact(filename, payload)

                                )

                            counters["inductor"]["triton_bundler_save_kernel"] += 1

                        except Exception:

                            log.debug("failed to collect triton kernel", exc_info=True)

                        extension = os.path.splitext(filename)[1]

                        if extension in GPU_KERNEL_BIN_EXTS.values():

                                                                                                               

                                                                           

                            kernel_names.append(Path(filename).stem)

                    if artifacts:

                        result.append(

                            TritonKernelArtifacts(

                                entry.kernel_hash,

                                entry.device,

                                artifacts,

                            )

                        )

                if config.use_static_cuda_launcher:

                    static_autotuners, static_kernel_names = (

                        cls.collect_static_autotuners()

                    )

                else:

                    static_autotuners = []

                    static_kernel_names = []

                cls.end_compile()

                return TritonBundle(result, static_autotuners), TritonBundlerMetadata(

                    kernel_names, static_kernel_names

                )

            return TritonBundle([], []), None



    @staticmethod

    def read_and_emit(bundle: TritonBundle) -> Optional[TritonBundlerMetadata]:

        

        from torch._inductor import config



        if not TritonBundler.is_enabled():

            return None



        with dynamo_timed(

            key="TritonBundler.read_and_emit", log_pt2_compile_event=True

        ):

            kernel_names: list[str] = []



            for artifacts in bundle.kernel_artifacts:

                basedir = triton_cache_dir(artifacts.device)

                directory = os.path.join(basedir, artifacts.kernel_hash)



                if os.path.exists(directory) and len(os.listdir(directory)) != 0:

                                                                        

                                                        

                    log.debug(

                        "Bailing out TritonBundler.read_and_emit, %s is non empty",

                        directory,

                    )

                    continue



                Path(basedir).mkdir(parents=True, exist_ok=True)



                                                   

                rnd_id = str(uuid.uuid4())

                tmp_dir = os.path.join(basedir, f"tmp.{rnd_id}")

                os.makedirs(tmp_dir)



                for artifact in artifacts.artifacts:

                    filepath = os.path.join(tmp_dir, artifact.filename)

                    with open(filepath, "wb") as file:

                        payload = artifact.payload

                        if artifact.filename.endswith(".json"):

                            payload = payload.replace(

                                TritonBundler._REPLACE_BYTES, str.encode(directory)

                            )

                        file.write(payload)

                    counters["inductor"]["triton_bundler_read_and_emit_kernel"] += 1

                    extension = os.path.splitext(artifact.filename)[1]

                    if extension in GPU_KERNEL_BIN_EXTS.values():

                                                                                                          

                                                                       

                        kernel_names.append(Path(artifact.filename).stem)



                if _IS_WINDOWS:

                    with FileLock(directory + ".lock"):

                        if os.path.exists(directory):

                            shutil.rmtree(directory)

                        os.replace(tmp_dir, directory)

                else:

                                             

                    try:

                        os.replace(tmp_dir, directory)

                    except OSError:

                        log.warning("Directory %s is not empty - skipping!", tmp_dir)



            if config.use_static_cuda_launcher:

                static_kernel_names = TritonBundler.load_autotuners(

                    bundle.static_autotuners

                )

            else:

                static_kernel_names = []

            return TritonBundlerMetadata(kernel_names, static_kernel_names)

