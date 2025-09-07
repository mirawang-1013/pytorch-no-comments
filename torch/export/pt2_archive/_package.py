import glob

import io

import json

import logging

import os

import tempfile

import zipfile

from dataclasses import dataclass

from typing import Any, IO, Optional, TYPE_CHECKING, Union

from typing_extensions import TypeAlias



import torch

import torch.utils._pytree as pytree

from torch._export.serde import schema

from torch._export.serde.serialize import (

    _dict_to_dataclass,

    deserialize_device,

    deserialize_scalar_type,

    deserialize_size,

    deserialize_storage_offset,

    deserialize_stride,

    ExportedProgramDeserializer,

    serialize,

    SerializedArtifact,

)

from torch._inductor.cpp_builder import normalize_path_separator

from torch.export import ExportedProgram

from torch.export._tree_utils import reorder_kwargs

from torch.export.pt2_archive._package_weights import (

    get_complete,

    group_weights,

    Weights,

)

from torch.export.pt2_archive.constants import (

    AOTINDUCTOR_DIR,

    ARCHIVE_FORMAT_PATH,

    ARCHIVE_FORMAT_VALUE,

    ARCHIVE_VERSION_PATH,

    ARCHIVE_VERSION_VALUE,

    CONSTANTS_CONFIG_FILENAME_FORMAT,

    CONSTANTS_DIR,

    CUSTOM_OBJ_FILENAME_PREFIX,

    EXTRA_DIR,

    MODELS_DIR,

    MODELS_FILENAME_FORMAT,

    SAMPLE_INPUTS_FILENAME_FORMAT,

    TENSOR_CONSTANT_FILENAME_PREFIX,

    WEIGHT_FILENAME_PREFIX,

    WEIGHTS_CONFIG_FILENAME_FORMAT,

    WEIGHTS_DIR,

)

from torch.types import FileLike





if TYPE_CHECKING:

    from torch.utils._ordered_set import OrderedSet





DEFAULT_PICKLE_PROTOCOL = 2

AOTI_FILES: TypeAlias = Union[

    list[Union[str, Weights]], dict[str, list[Union[str, Weights]]]

]





logger: logging.Logger = logging.getLogger(__name__)





def is_pt2_package(serialized_model: Union[bytes, str]) -> bool:

    

    try:

        zip_reader = zipfile.ZipFile(

            io.BytesIO(serialized_model)

            if isinstance(serialized_model, bytes)

            else serialized_model

        )

        root_folder = zip_reader.namelist()[0].split(os.path.sep)[0]

        archive_format_path = f"{root_folder}/{ARCHIVE_FORMAT_PATH}"

        if archive_format_path in zip_reader.namelist():

            return zip_reader.read(archive_format_path) == b"pt2"

    except Exception as ex:

        logger.info("Model is not a PT2 package: %s", str(ex))

    return False





class PT2ArchiveWriter:

    



    def __init__(self, archive_path_or_buffer: FileLike):

        if isinstance(archive_path_or_buffer, str):

            archive_path_or_buffer = normalize_path_separator(archive_path_or_buffer)

        self.archive_file = torch._C.PyTorchFileWriter(archive_path_or_buffer)                          

                                                                    

                                                                                                                   

                                                                                                 

        self.archive_file.set_min_version(6)



    def __enter__(self) -> "PT2ArchiveWriter":

        return self



    def __exit__(self, *args: Any) -> None:

        if not self.has_record(ARCHIVE_FORMAT_PATH):

            self.write_string(ARCHIVE_FORMAT_PATH, ARCHIVE_FORMAT_VALUE)



        if not self.has_record(ARCHIVE_VERSION_PATH):

            self.write_string(ARCHIVE_VERSION_PATH, ARCHIVE_VERSION_VALUE)



        self.close()



    def has_record(self, name: str) -> bool:

        

        return name in self.archive_file.get_all_written_records()



    def count_prefix(self, prefix: str) -> int:

        

        return sum(

            1

            for record in self.archive_file.get_all_written_records()

            if record.startswith(prefix)

        )



    def write_bytes(self, name: str, data: bytes) -> None:

        

        assert isinstance(data, bytes), f"Expected bytes but got {type(data)}"

        self.archive_file.write_record(name, data, len(data))



    def write_string(self, name: str, data: str) -> None:

        

        assert isinstance(data, str), f"Expected string but got {type(data)}"

        data_bytes = data.encode()

        self.write_bytes(name, data_bytes)



    def write_file(self, name: str, file_path: str) -> None:

        

        assert os.path.isfile(file_path), f"{file_path} is not a valid file path"



        with open(file_path, "rb") as f:

            file_bytes = f.read()

            self.write_bytes(name, file_bytes)



    def write_folder(self, archive_dir: str, folder_dir: str) -> None:

        

        assert os.path.isdir(folder_dir), f"{folder_dir} is not a valid directory path"



        file_paths = filter(

            os.path.isfile, glob.glob(f"{folder_dir}/**", recursive=True)

        )

        for file_path in file_paths:

            filename = os.path.relpath(file_path, folder_dir)

            archive_path = os.path.join(archive_dir, filename)

            self.write_file(archive_path, file_path)



    def close(self) -> None:

        

        self.archive_file.write_end_of_file()





class PT2ArchiveReader:

    



    def __init__(self, archive_path_or_buffer: FileLike):

        if isinstance(archive_path_or_buffer, str):

            archive_path_or_buffer = normalize_path_separator(archive_path_or_buffer)

        self.archive_file = torch._C.PyTorchFileReader(archive_path_or_buffer)                          

        assert self.read_string(ARCHIVE_FORMAT_PATH) == ARCHIVE_FORMAT_VALUE, (

            "Invalid archive format"

        )



    def __enter__(self) -> "PT2ArchiveReader":

        return self



    def __exit__(self, *args: Any) -> None:

                                                                

        pass



    def read_bytes(self, name: str) -> bytes:

        

        return self.archive_file.get_record(name)



    def read_string(self, name: str) -> str:

        

        data = self.read_bytes(name)

        return data.decode()



    def archive_version(self) -> int:

        

        try:

            archive_version = self.read_string(ARCHIVE_VERSION_PATH)

        except Exception:

                                                                                            

                                                               

            archive_version = "0"



        return int(archive_version)



    def get_file_names(self) -> list[str]:

        

        return self.archive_file.get_all_records()





is_pt2_package.__module__ = "torch.export.pt2_archive"

PT2ArchiveWriter.__module__ = "torch.export.pt2_archive"

PT2ArchiveReader.__module__ = "torch.export.pt2_archive"





def _package_aoti_files(

    archive_writer: PT2ArchiveWriter,

    aoti_files: Optional[AOTI_FILES],

    pickle_protocol: int = DEFAULT_PICKLE_PROTOCOL,

) -> None:

    if aoti_files is None:

        return



    if isinstance(aoti_files, list):

        aoti_files = {"model": aoti_files}



    assert isinstance(aoti_files, dict)



    all_weights: dict[str, Weights] = {}                        

    weights_configs: dict[

        str, dict[str, Any]

    ] = {}                                                                    



    for model_name, files in aoti_files.items():

        num_so_files = 0

        weights_configs[model_name] = {}



        for file in files:

            if file == "":

                continue



            if isinstance(file, Weights):

                all_weights[model_name] = file

                continue



            if file.endswith(".so"):

                num_so_files += 1

                if num_so_files > 1:

                    raise RuntimeError(

                        f"Multiple .so files found in {files}. "

                        "You might need to clear your cache "

                        "directory before calling aoti_compile again."

                    )



            filename = os.path.basename(file)

            if filename.startswith(CUSTOM_OBJ_FILENAME_PREFIX):

                new_filepath = os.path.join(CONSTANTS_DIR, filename)

            else:

                new_filepath = os.path.join(AOTINDUCTOR_DIR, model_name, filename)

            logger.debug(

                "Saving AOTI generated file %s to archive in %s", file, new_filepath

            )

            archive_writer.write_file(

                str(new_filepath),

                file,

            )



    if len(all_weights) > 0:

                       

        grouped_tensors: list[OrderedSet[tuple[str, str]]] = group_weights(all_weights)

        for idx, group in enumerate(grouped_tensors):

            filename = f"{WEIGHT_FILENAME_PREFIX}{idx}"

            model_name, weight_name = get_complete(group, all_weights)

            complete_tensor, _ = all_weights[model_name].get_weight(weight_name)

            buffer = io.BytesIO()

            torch.save(complete_tensor, buffer, pickle_protocol=pickle_protocol)

            archive_writer.write_bytes(

                os.path.join(WEIGHTS_DIR, filename), buffer.getvalue()

            )

            for model_name, weight_name in group:

                _, w_property = all_weights[model_name].get_weight(weight_name)

                weights_configs[model_name][weight_name] = (

                    filename,

                    w_property.shape,

                    w_property.stride,

                    w_property.offset,

                )



        for model_name, weights_config in weights_configs.items():

            archive_writer.write_string(

                os.path.join(AOTINDUCTOR_DIR, model_name, "weights_config.json"),

                json.dumps(weights_config),

            )

            logger.debug("packaging weights_config for model %s", model_name)

            logger.debug(weights_config)





def _package_exported_programs(

    archive_writer: PT2ArchiveWriter,

    exported_programs: Optional[Union[ExportedProgram, dict[str, ExportedProgram]]],

    opset_version: Optional[dict[str, int]] = None,

    pickle_protocol: int = DEFAULT_PICKLE_PROTOCOL,

) -> None:

    if exported_programs is None:

        return



    if isinstance(exported_programs, ExportedProgram):

        exported_programs = {"model": exported_programs}



    assert isinstance(exported_programs, dict)



    for model_name, ep in exported_programs.items():

        artifact: SerializedArtifact = serialize(ep, opset_version, pickle_protocol)



        archive_writer.write_bytes(

            MODELS_FILENAME_FORMAT.format(model_name), artifact.exported_program

        )

                                                                               

        archive_writer.write_bytes(f"{WEIGHTS_DIR}{model_name}.pt", artifact.state_dict)

        archive_writer.write_bytes(

            f"{CONSTANTS_DIR}{model_name}.pt", artifact.constants

        )

        archive_writer.write_bytes(

            SAMPLE_INPUTS_FILENAME_FORMAT.format(model_name),

            artifact.example_inputs,

        )





def _package_extra_files(

    archive_writer: PT2ArchiveWriter, extra_files: Optional[dict[str, Any]]

) -> None:

    if extra_files is None:

        return



    for extra_file_name, content in extra_files.items():

        archive_writer.write_string(f"{EXTRA_DIR}{extra_file_name}", content)





def package_pt2(

    f: FileLike,

    *,

    exported_programs: Optional[

        Union[ExportedProgram, dict[str, ExportedProgram]]

    ] = None,

    aoti_files: Optional[AOTI_FILES] = None,

    extra_files: Optional[dict[str, Any]] = None,

    opset_version: Optional[dict[str, int]] = None,

    pickle_protocol: int = DEFAULT_PICKLE_PROTOCOL,

) -> FileLike:

    

    assert not (

        exported_programs is None and aoti_files is None and extra_files is None

    ), (

        "No value passed in for `exported_programs`, `aoti_files`, and "

        "`extra_files`, implying that you do not plan on saving anything."

    )



    if not (

        (isinstance(f, (io.IOBase, IO)) and f.writable() and f.seekable())

        or (isinstance(f, (str, os.PathLike)) and os.fspath(f).endswith(".pt2"))

        or (isinstance(f, tempfile._TemporaryFileWrapper) and f.name.endswith(".pt2"))

    ):

                                       

        logger.warning(

            "Expect archive file to be a file ending in .pt2, or is a buffer. "

            "Instead got {%s}",

            f,

        )



    if isinstance(f, (str, os.PathLike)):

        f = os.fspath(f)



    with PT2ArchiveWriter(f) as archive_writer:

        _package_exported_programs(

            archive_writer, exported_programs, pickle_protocol=pickle_protocol

        )

        _package_aoti_files(

            archive_writer,

            aoti_files,

            pickle_protocol=pickle_protocol,

        )

        _package_extra_files(archive_writer, extra_files)



    if isinstance(f, (io.IOBase, IO)):

        f.seek(0)

    return f





class AOTICompiledModel:

    



    def __init__(self, loader: torch._C._aoti.AOTIModelPackageLoader) -> None:

        self.loader = loader



    def __call__(self, *args, **kwargs):                                

        call_spec = self.loader.get_call_spec()

        in_spec = pytree.treespec_loads(call_spec[0])

        out_spec = pytree.treespec_loads(call_spec[1])

        flat_inputs = pytree.tree_flatten((args, reorder_kwargs(kwargs, in_spec)))[0]

        flat_inputs = [x for x in flat_inputs if isinstance(x, torch.Tensor)]

        flat_outputs = self.loader.boxed_run(flat_inputs)

        return pytree.tree_unflatten(flat_outputs, out_spec)



    def get_metadata(self) -> dict[str, str]:

        return self.loader.get_metadata()



    def load_constants(

        self,

        constants_map: dict[str, torch.Tensor],

        *,

        check_full_update: bool,

        user_managed: bool = False,

    ) -> None:

        

        self.loader.load_constants(

            constants_map, False, check_full_update, user_managed

        )



    def get_constant_fqns(self) -> list[str]:

        return self.loader.get_constant_fqns()



    def __deepcopy__(self, memo: Optional[dict[Any, Any]]) -> "AOTICompiledModel":

        logger.warning(

            "AOTICompiledModel deepcopy warning: AOTICompiledModel.loader is not deepcopied."

        )

        return AOTICompiledModel(self.loader)





@dataclass

class PT2ArchiveContents:

    exported_programs: dict[str, ExportedProgram]

    aoti_runners: dict[str, AOTICompiledModel]

    extra_files: dict[str, Any]





def _create_flat_tensor_from_bytes(

    tensor_bytes: bytes,

    tensor_meta: schema.TensorMeta,

) -> torch.Tensor:

    

    dtype = deserialize_scalar_type(tensor_meta.dtype)

    size = deserialize_size(tensor_meta.sizes)

    device = deserialize_device(tensor_meta.device)



    if len(tensor_bytes) != 0:

        tensor = torch.frombuffer(

            tensor_bytes, dtype=dtype, requires_grad=tensor_meta.requires_grad

        ).to(device)

    else:

                                                       

        logger.warning(

            "Cannot call torch.frombuffer() on empty bytes. "

            "Creating a tensor with zeros as workaround."

        )

        tensor = torch.zeros(size, dtype=dtype, device=device)



    return tensor





def _build_file_map(

    archive_reader: PT2ArchiveReader,

    config: schema.PayloadConfig,

    base_dir: str,

) -> dict[str, torch.Tensor]:

    

    file_map: dict[str, torch.Tensor] = {}

    for payload_meta in config.config.values():

                              

        if payload_meta.use_pickle:

            continue

                                                  

        if payload_meta.path_name in file_map:

            continue



        tensor_bytes = archive_reader.read_bytes(

            os.path.join(base_dir, payload_meta.path_name)

        )

        assert payload_meta.tensor_meta is not None

        tensor = _create_flat_tensor_from_bytes(tensor_bytes, payload_meta.tensor_meta)

        file_map[payload_meta.path_name] = tensor



    return file_map





def _load_payload_config(

    archive_reader: PT2ArchiveReader,

    config_file: str,

) -> schema.PayloadConfig:

    

    return _dict_to_dataclass(

        schema.PayloadConfig,

        json.loads(archive_reader.read_string(config_file)),

    )





def _load_state_dict(

    archive_reader: PT2ArchiveReader,

    model_name: str,

) -> Union[dict[str, torch.Tensor], bytes]:

    legacy_weights_file = f"{WEIGHTS_DIR}{model_name}.pt"

    if legacy_weights_file in archive_reader.get_file_names():

        return archive_reader.read_bytes(legacy_weights_file)

    else:

        weights_config_file = WEIGHTS_CONFIG_FILENAME_FORMAT.format(model_name)

        assert weights_config_file in archive_reader.get_file_names(), (

            f"{weights_config_file} not found in PT2 archive"

        )

        weights_config = _load_payload_config(archive_reader, weights_config_file)

                                                                                     

        state_dict_file_map = _build_file_map(

            archive_reader, weights_config, WEIGHTS_DIR

        )

                                                                                    

                                                      

        state_dict: dict[str, torch.Tensor] = {}

        for weight_fqn, payload_meta in weights_config.config.items():

            if payload_meta.use_pickle:

                weight_bytes = archive_reader.read_bytes(

                    os.path.join(WEIGHTS_DIR, payload_meta.path_name)

                )

                state_dict[weight_fqn] = torch.load(

                    io.BytesIO(weight_bytes), weights_only=False

                )

            else:

                tensor_meta = payload_meta.tensor_meta

                assert tensor_meta is not None

                weight_tensor = torch.as_strided(

                    input=state_dict_file_map[payload_meta.path_name],

                    size=deserialize_size(tensor_meta.sizes),

                    stride=deserialize_stride(tensor_meta.strides),

                    storage_offset=deserialize_storage_offset(

                        tensor_meta.storage_offset

                    ),

                )

                if payload_meta.is_param:

                    state_dict[weight_fqn] = torch.nn.Parameter(weight_tensor)

                else:

                    state_dict[weight_fqn] = weight_tensor



        return state_dict





def _load_constants(

    archive_reader: PT2ArchiveReader,

    model_name: str,

) -> Union[dict[str, torch.Tensor], bytes]:

    legacy_constants_file = f"{CONSTANTS_DIR}{model_name}.pt"

    if legacy_constants_file in archive_reader.get_file_names():

        return archive_reader.read_bytes(legacy_constants_file)

    else:

        constants_config_file = CONSTANTS_CONFIG_FILENAME_FORMAT.format(model_name)

        assert constants_config_file in archive_reader.get_file_names(), (

            f"{constants_config_file} not found in PT2 archive"

        )

        constants_config = _load_payload_config(archive_reader, constants_config_file)

                                                                                    

        constant_file_map = _build_file_map(

            archive_reader, constants_config, CONSTANTS_DIR

        )

                                                                                          

                                                        

        constants: dict[str, torch.Tensor] = {}

        for constant_fqn, payload_meta in constants_config.config.items():

            path_name = payload_meta.path_name

            if path_name.startswith(TENSOR_CONSTANT_FILENAME_PREFIX):

                if payload_meta.use_pickle:

                    constant_bytes = archive_reader.read_bytes(

                        os.path.join(CONSTANTS_DIR, path_name)

                    )

                    constants[constant_fqn] = torch.load(

                        io.BytesIO(constant_bytes), weights_only=False

                    )

                else:

                    tensor_meta = payload_meta.tensor_meta

                    assert tensor_meta is not None

                    constant_tensor = torch.as_strided(

                        input=constant_file_map[path_name],

                        size=deserialize_size(tensor_meta.sizes),

                        stride=deserialize_stride(tensor_meta.strides),

                        storage_offset=deserialize_storage_offset(

                            tensor_meta.storage_offset

                        ),

                    )

                    constants[constant_fqn] = constant_tensor



            elif path_name.startswith(CUSTOM_OBJ_FILENAME_PREFIX):

                constant_bytes = archive_reader.read_bytes(

                    os.path.join(CONSTANTS_DIR, path_name)

                )

                constants[constant_fqn] = torch._C._pickle_load_obj(constant_bytes)



            else:

                raise RuntimeError(f"Unsupported constant type: {path_name}")



        return constants





def _load_exported_programs(

    archive_reader: PT2ArchiveReader,

    file_names: list[str],

    expected_opset_version: Optional[dict[str, int]],

) -> dict[str, ExportedProgram]:

    exported_program_files = [

        file for file in file_names if file.startswith(MODELS_DIR)

    ]

    exported_programs = {}

    for file in exported_program_files:

        prefix, suffix = MODELS_FILENAME_FORMAT.split(

            "{}"

        )                                                    

        model_name = file[

            len(prefix) : -len(suffix)

        ]                                                



        sample_inputs_file = SAMPLE_INPUTS_FILENAME_FORMAT.format(model_name)

        serialized_sample_inputs = archive_reader.read_bytes(sample_inputs_file)



        from torch._export.serde.serialize import _bytes_to_dataclass



        exported_program_bytes = archive_reader.read_bytes(file)

        serialized_exported_program = _bytes_to_dataclass(

            schema.ExportedProgram, exported_program_bytes

        )

        state_dict = _load_state_dict(archive_reader, model_name)

        constants = _load_constants(archive_reader, model_name)



        ep = ExportedProgramDeserializer(expected_opset_version).deserialize(

            serialized_exported_program,

            state_dict,

            constants,

            serialized_sample_inputs,

        )



        exported_programs[model_name] = ep



    return exported_programs





def _load_extra_files(

    archive_reader: PT2ArchiveReader, file_names: list[str]

) -> dict[str, Any]:

    extra_files = [file for file in file_names if file.startswith(EXTRA_DIR)]



    extra_file_contents: dict[str, Any] = {}

    for file in extra_files:

        contents = archive_reader.read_string(file)

        extra_file_contents[file[len(EXTRA_DIR) :]] = contents



    return extra_file_contents





def load_pt2(

    f: FileLike,

    *,

    expected_opset_version: Optional[dict[str, int]] = None,

    run_single_threaded: bool = False,

    num_runners: int = 1,

    device_index: int = -1,

    load_weights_from_disk: bool = False,

) -> PT2ArchiveContents:                          

    



    from torch._inductor.cpp_builder import normalize_path_separator



    if not (

        (isinstance(f, (io.IOBase, IO)) and f.readable() and f.seekable())

        or (isinstance(f, (str, os.PathLike)) and os.fspath(f).endswith(".pt2"))

    ):

                                              

        logger.warning(

            "Unable to load package. f must be a buffer or a file ending in "

            ".pt2. Instead got {%s}",

            f,

        )



    if isinstance(f, (str, os.PathLike)):

        f = os.fspath(f)



    weights = {}

    weight_maps = {}

    with PT2ArchiveReader(f) as archive_reader:

        version = archive_reader.read_string(ARCHIVE_VERSION_PATH)

        if version != ARCHIVE_VERSION_VALUE:

            raise ValueError(

                f"Saved archive version {version} does not match our current "

                f"archive version {ARCHIVE_VERSION_VALUE}."

            )



        file_names = archive_reader.get_file_names()



        exported_programs = _load_exported_programs(

            archive_reader, file_names, expected_opset_version

        )

        extra_files = _load_extra_files(archive_reader, file_names)



                                        

        aoti_model_names: set[str] = set()

        for file in file_names:

            if file.startswith(AOTINDUCTOR_DIR):

                file_end = file[

                    len(AOTINDUCTOR_DIR) :

                ]                                   

                file_end = normalize_path_separator(

                    file_end

                )                                           

                model_name = file_end.split("/")[

                    0

                ]                                               

                aoti_model_names.add(model_name)

                if load_weights_from_disk and file.endswith("weights_config.json"):

                    weight_map = json.loads(archive_reader.read_string(file))

                    weight_maps[model_name] = weight_map

            elif load_weights_from_disk and file.startswith(WEIGHTS_DIR):

                weight_file_name = file[

                    len(WEIGHTS_DIR) :

                ]                               

                weight_bytes = archive_reader.read_bytes(file)

                loaded_weight = torch.load(io.BytesIO(weight_bytes))

                weights[weight_file_name] = loaded_weight



    if isinstance(f, (io.IOBase, IO)):

        if len(aoti_model_names) > 0:

                                                                       

            with tempfile.NamedTemporaryFile(suffix=".pt2") as tf:

                f.seek(0)

                tf.write(f.read())

                f.seek(0)

                logger.debug("Writing buffer to tmp file located at %s.", tf.name)



                aoti_runners = {

                    model_name: AOTICompiledModel(

                        torch._C._aoti.AOTIModelPackageLoader(

                            tf.name,

                            model_name,

                            run_single_threaded,

                            num_runners,

                            device_index,

                        )

                    )

                    for model_name in aoti_model_names

                }

        else:

            aoti_runners = {}

    else:

        aoti_runners = {

            model_name: AOTICompiledModel(

                torch._C._aoti.AOTIModelPackageLoader(

                    f, model_name, run_single_threaded, num_runners, device_index

                )

            )

            for model_name in aoti_model_names

        }



    if weight_maps:

        for model_name in aoti_model_names:

            model_weights = {}

            for weight_name, (file, shape, stride, storage_offset) in weight_maps[

                model_name

            ].items():

                weight = weights[file]

                model_weights[weight_name] = weight.as_strided(

                    shape, stride, storage_offset

                )



                                                                                      

            aoti_runners[model_name].load_constants(

                model_weights, check_full_update=True, user_managed=True

            )



    return PT2ArchiveContents(exported_programs, aoti_runners, extra_files)





def load_weights_to_pt2_contents(

    pt2_contents: PT2ArchiveContents, weights_map: dict[str, Any]

) -> None:

    

    for model_name, weights in weights_map.items():

        if model_name not in pt2_contents.aoti_runners:

            raise RuntimeError(f"Model {model_name} not found in PT2 archive contents.")

        pt2_contents.aoti_runners[model_name].load_constants(

            weights, check_full_update=True, user_managed=True

        )

