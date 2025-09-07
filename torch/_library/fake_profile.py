import contextlib

import io

import logging

import os

from collections.abc import Generator

from dataclasses import dataclass

from typing import Any, Callable, Optional, Union



import torch

from torch._library.custom_ops import _maybe_get_opdef

from torch.types import FileLike





log = logging.getLogger(__name__)





class MissingOpProfile(RuntimeError):

    





@dataclass(frozen=True)

class TensorMetadata:

    rank: int

    dtype: torch.dtype

    device: torch.device

    layout: torch.layout



    @staticmethod

    def maybe_from_tensor(t: Any) -> Optional["TensorMetadata"]:

        if not isinstance(t, torch.Tensor):

            return None

        return TensorMetadata(t.dim(), t.dtype, t.device, t.layout)





@dataclass(frozen=True)

class OpProfile:

    args_profile: tuple[Optional[TensorMetadata]]

    out_profile: Union[TensorMetadata, tuple[TensorMetadata]]





def _generate_fake_kernel(op_name: str, op_profile: set[OpProfile]) -> Callable:

    def _match_args(args_profile: tuple[Optional[TensorMetadata]], args: Any) -> bool:

        return all(

            TensorMetadata.maybe_from_tensor(arg) == args_profile[i]

            for i, arg in enumerate(args)

        )



    def _generate_res(

        out_profile: Union[TensorMetadata, tuple[TensorMetadata]],

    ) -> Union[torch.Tensor, list[torch.Tensor]]:

        ctx = torch.library.get_ctx()



        def _generate_tensor_out(t: TensorMetadata) -> torch.Tensor:

            fake_shape = [ctx.new_dynamic_size() for _ in range(t.rank)]

            fake_strides = [-1] * t.rank

            expected = 1

            fake_stride = expected

            for i in range(t.rank):

                fake_strides[i] = fake_stride                            

                fake_stride = fake_stride * fake_shape[i]                            



            return torch.empty_strided(

                fake_shape,

                fake_strides,

                device=t.device,

                dtype=t.dtype,

                layout=t.layout,

            )



        if isinstance(out_profile, TensorMetadata):

            return _generate_tensor_out(out_profile)

        else:

            return [_generate_tensor_out(t) for t in out_profile]



    def _fake_kernel(*args, **kwargs):                                

        for profile in op_profile:

            if _match_args(profile.args_profile, (*args, *kwargs.values())):

                return _generate_res(profile.out_profile)



        raise MissingOpProfile(

            f"No fake kernel was found for {op_name}, and although we have "

            "previously registered some profiles to generate a fake kernel, "

            f"no profiles match the given inputs: {args, kwargs}."

        )



    return _fake_kernel





@contextlib.contextmanager

def unsafe_generate_fake_kernels(op_profiles: dict[str, set[OpProfile]]) -> Generator:

    



    libs: list[torch.library.Library] = []

                                                                       

    old_fake_impls: dict[str, Callable] = {}

    for op_name, profiles in op_profiles.items():

        log.warning(

            "Registering fake profile for %s. This will override any existing "

            "fake kernel registration.",

            op_name,

        )



        op_name_split = op_name.split(".")

        namespace, op_name_str = op_name_split[0], op_name_split[1]

        op_str = f"{namespace}::{op_name_str}"



        fake_kernel = _generate_fake_kernel(op_str, profiles)



        if opdef := _maybe_get_opdef(op_str):

                                                                               

                                                         

            if opdef._abstract_fn is not None:

                old_fake_impls[op_str] = opdef._abstract_fn

            opdef.register_fake(fake_kernel)



        else:

                                                                           

                                                                              

                                                                             

                    

            newlib = torch.library.Library(namespace, "FRAGMENT")                

            torch.library.register_fake(

                op_str, fake_kernel, lib=newlib, allow_override=True

            )

            libs.append(newlib)



    try:

        yield libs

    finally:

                                                                            

                               

        for lib in libs:

            lib._destroy()



                                               

        for op_str, old_fake in old_fake_impls.items():

            opdef = _maybe_get_opdef(op_str)

            assert opdef is not None

            opdef.register_fake(old_fake)





def get_torch_version() -> str:

    version = torch.__version__.split(".")

    return f"{int(version[0])}.{int(version[1])}"





def generate_yaml_from_profiles(op_profiles: dict[str, set[OpProfile]]) -> str:

    

    import yaml



    from torch._export.serde.serialize import (

        _TORCH_TO_SERIALIZE_DTYPE,

        _TORCH_TO_SERIALIZE_LAYOUT,

    )



    def serialize_tensor_metadata(t: TensorMetadata) -> dict:

        return {

            "rank": t.rank,

            "dtype": _TORCH_TO_SERIALIZE_DTYPE[t.dtype].value,

            "device": str(t.device),

            "layout": _TORCH_TO_SERIALIZE_LAYOUT[t.layout].value,

        }



    def serialize_op_profile(op: OpProfile) -> dict:

        return {

            "args_profile": [

                serialize_tensor_metadata(arg)

                for arg in op.args_profile

                if arg is not None

            ],

            "out_profile": (

                serialize_tensor_metadata(op.out_profile)

                if isinstance(op.out_profile, TensorMetadata)

                else [serialize_tensor_metadata(out) for out in op.out_profile]

            ),

        }



    serialized_data = {

        operator: [serialize_op_profile(profile) for profile in profiles]

        for operator, profiles in op_profiles.items()

    }

    return yaml.dump(

        {"torch_version": get_torch_version(), "operators": serialized_data},

        sort_keys=False,

    )





def save_op_profiles(op_profiles: dict[str, set[OpProfile]], f: FileLike) -> None:

    

    yaml_str = generate_yaml_from_profiles(op_profiles)



    if isinstance(f, (str, os.PathLike)):

        f = os.fspath(f)



        with open(f, "w") as file:

            file.write(yaml_str)



    elif isinstance(f, io.BytesIO):

        f.write(yaml_str.encode("utf-8"))



    else:

        raise ValueError(f"Invalid type of file {f}")





def read_profiles_from_yaml(yaml_str: str) -> dict[str, set[OpProfile]]:

    

    import yaml



    from torch._export.serde.serialize import (

        _SERIALIZE_TO_TORCH_DTYPE,

        _SERIALIZE_TO_TORCH_LAYOUT,

    )



    def deserialize_tensor_metadata(data: dict) -> TensorMetadata:

        return TensorMetadata(

            rank=data["rank"],

            dtype=_SERIALIZE_TO_TORCH_DTYPE[data["dtype"]],

            device=torch.device(data["device"]),

            layout=_SERIALIZE_TO_TORCH_LAYOUT[data["layout"]],

        )



    def deserialize_op_profile(data: dict) -> OpProfile:

        args_profile = tuple(

            deserialize_tensor_metadata(arg) for arg in data["args_profile"]

        )

        out_profile_data = data["out_profile"]

        out_profile: Union[tuple[TensorMetadata], TensorMetadata] = (

            tuple(deserialize_tensor_metadata(out) for out in out_profile_data)                            

            if isinstance(out_profile_data, list)

            else deserialize_tensor_metadata(out_profile_data)

        )

        return OpProfile(args_profile=args_profile, out_profile=out_profile)                          



    loaded_data = yaml.safe_load(yaml_str)

    loaded_torch_version = loaded_data["torch_version"]



    if loaded_torch_version != get_torch_version():

        raise RuntimeError(

            "Unable to load outdated profile. It was saved with torch version: "

            f"{loaded_torch_version} but the current torch version is: {get_torch_version()}"

        )



    operators_data = loaded_data["operators"]

    return {

        operator: {deserialize_op_profile(profile) for profile in profiles}

        for operator, profiles in operators_data.items()

    }





def load_op_profiles(f: FileLike) -> dict[str, set[OpProfile]]:

    

    if isinstance(f, (str, os.PathLike)):

        f = os.fspath(f)



        with open(f) as file:

            yaml_str = file.read()



    elif isinstance(f, io.BytesIO):

        yaml_str = f.read().decode("utf-8")



    else:

        raise ValueError(f"Invalid type of file {f}")



    return read_profiles_from_yaml(yaml_str)

