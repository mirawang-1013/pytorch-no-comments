from __future__ import annotations



import dataclasses

import itertools

import math

import os

from functools import partial

from threading import Lock

from typing import Any, Callable, Optional, TYPE_CHECKING



import sympy



import torch

from torch.utils._ordered_set import OrderedSet

from torch.utils._triton import has_triton_stable_tma_api



from .. import config, config as inductor_config

from ..kernel_inputs import KernelInputs, MMKernelInputs

from ..utils import get_backend_num_stages, get_num_sms, TMA_DESCRIPTOR_SIZE

from ..virtualized import V

from .base import TemplateConfigHeuristics

from .registry import register_template_heuristic





if TYPE_CHECKING:

    from collections.abc import Generator



    from triton import Config as TritonConfig





              

@dataclasses.dataclass

class BaseConfig:

    



    block_m: int

    block_n: int

    block_k: int

    num_stages: int

    num_warps: int

    hint_override: Optional[int] = None





@dataclasses.dataclass

class GemmConfig(BaseConfig):

    



    group_m: int = 8





ConvConfig = BaseConfig





                       

@dataclasses.dataclass

class FlexConfig:

    



    block_m: int

    block_n: int

    num_stages: int

    num_warps: int





@dataclasses.dataclass

class FlexDecodeConfig:

    



    block_n: int

    num_stages: int

    num_warps: int





              

@dataclasses.dataclass

class ROCmGemmConfig(GemmConfig):

    



    matrix_instr_nonkdim: int = 16

    waves_per_eu: int = 0

    kpack: int = 2





@dataclasses.dataclass

class ROCmConvConfig(ConvConfig):

    



    matrix_instr_nonkdim: int = 16

    waves_per_eu: int = 0

    kpack: int = 2





@dataclasses.dataclass

class ROCmFlexConfig(FlexConfig):

    



    matrix_instr_nonkdim: int = 0

    waves_per_eu: int = 0

    kpack: int = 2





@dataclasses.dataclass

class ROCmFlexDecodeConfig(FlexDecodeConfig):

    



    matrix_instr_nonkdim: int = 0

    waves_per_eu: int = 0

    kpack: int = 2





class BaseHeuristicSingleton(type):

    



    _instances: dict[type[Any], Any] = {}

    _lock: Lock = Lock()



    def __call__(

        cls: BaseHeuristicSingleton, *args: Any, **kwargs: Any

    ) -> BaseConfigHeuristic:

        with cls._lock:

            if cls not in cls._instances:

                instance = super().__call__()

                cls._instances[cls] = instance

            return cls._instances[cls]





class BaseConfigHeuristic(metaclass=BaseHeuristicSingleton):

    



    def __init__(self) -> None:

                                                                                               

                                                                               

        self.has_int8_tensor: bool = False

                                         

                                                                                   

        self.should_scale_configs: bool = True

                                                                                         

                                                                              

                                                            

        self.mm_configs: list[BaseConfig] = [

            GemmConfig(32, 32, 16, 1, 2),

            GemmConfig(32, 32, 128, 2, 4),

            GemmConfig(32, 64, 32, 5, 8),

            GemmConfig(64, 32, 32, 5, 8),

            GemmConfig(64, 32, 128, 5, 4),

            GemmConfig(64, 64, 16, 2, 4),

            GemmConfig(64, 64, 32, 2, 4),

            GemmConfig(64, 64, 64, 3, 8),

            GemmConfig(64, 64, 128, 5, 4),

            GemmConfig(64, 128, 32, 3, 4),

            GemmConfig(64, 128, 32, 4, 8),

            GemmConfig(64, 128, 64, 3, 4),

            GemmConfig(64, 128, 128, 4, 4),

            GemmConfig(128, 64, 32, 3, 4),

            GemmConfig(128, 64, 32, 4, 8),

            GemmConfig(128, 128, 32, 2, 8),

            GemmConfig(128, 128, 32, 3, 4),

            GemmConfig(128, 128, 64, 3, 4),

            GemmConfig(128, 128, 64, 5, 8),

        ]



                                          

        self.exhaustive_configs: list[BaseConfig] = [

            GemmConfig(BLOCK_M, BLOCK_N, BLOCK_K, num_stages, num_warps, group_m)

            for BLOCK_M, BLOCK_N, BLOCK_K in itertools.product(

                [16, 32, 64, 128, 256], repeat=3

            )

            for num_stages in [1, 2, 3, 4, 5]

            for num_warps in [2, 4, 8]

            for group_m in [8]

        ]



                                                                       

                                                                                                            

                                                                                                            

                                                                                                              

                                                                                          

        self.extra_mm_configs: list[BaseConfig] = [

            GemmConfig(16, 32, 16, 3, 2),

            GemmConfig(16, 32, 32, 4, 2),

            GemmConfig(16, 32, 32, 5, 2),

            GemmConfig(64, 64, 128, 3, 4),

            GemmConfig(128, 64, 32, 2, 2),

            GemmConfig(128, 64, 64, 3, 8),

            GemmConfig(128, 64, 128, 4, 8),

            GemmConfig(128, 128, 32, 4, 4),

            GemmConfig(128, 128, 64, 3, 8),

            GemmConfig(128, 128, 64, 5, 4),

        ]



        self.int8_mm_configs: list[BaseConfig] = [

            GemmConfig(64, 64, 32, 2, 4),

            GemmConfig(64, 128, 32, 3, 4),

            GemmConfig(128, 64, 32, 3, 4),

            GemmConfig(64, 128, 32, 4, 8),

            GemmConfig(128, 64, 32, 4, 8),

            GemmConfig(64, 32, 32, 5, 8),

            GemmConfig(32, 64, 32, 5, 8),

            GemmConfig(128, 128, 32, 2, 8),

            GemmConfig(64, 64, 64, 3, 8),

            GemmConfig(128, 256, 128, 3, 8),

            GemmConfig(256, 128, 128, 3, 8),

        ]



        self.mixed_mm_configs: list[BaseConfig] = [

            GemmConfig(16, 128, 256, 3, 4),

            GemmConfig(16, 128, 256, 5, 8),

        ]



        self.persistent_mm_configs: list[BaseConfig] = [

            GemmConfig(128, 256, 64, 3, 8),

            GemmConfig(128, 128, 64, 3, 8),

            GemmConfig(128, 128, 128, 3, 8),

            GemmConfig(128, 128, 128, 3, 4),

            GemmConfig(128, 128, 64, 4, 8),

            GemmConfig(128, 128, 64, 5, 8),

            GemmConfig(256, 128, 64, 4, 8),

            GemmConfig(128, 128, 64, 5, 4),

        ]



        self.scaled_mm_configs: list[BaseConfig] = [

            GemmConfig(128, 256, 32, 3, 8),

            GemmConfig(256, 128, 32, 3, 8),

            GemmConfig(256, 64, 32, 4, 4),

            GemmConfig(64, 256, 32, 4, 4),

            GemmConfig(128, 128, 32, 4, 4),

            GemmConfig(128, 64, 32, 4, 4),

            GemmConfig(64, 128, 32, 4, 4),

            GemmConfig(128, 32, 32, 4, 4),

            GemmConfig(64, 32, 32, 5, 2),

            GemmConfig(256, 128, 128, 3, 8),

            GemmConfig(256, 64, 128, 4, 4),

            GemmConfig(64, 256, 128, 4, 4),

            GemmConfig(128, 128, 128, 4, 4),

            GemmConfig(128, 64, 64, 4, 4),

            GemmConfig(64, 128, 64, 4, 4),

            GemmConfig(128, 32, 64, 4, 4),

            GemmConfig(64, 32, 64, 5, 2),

            GemmConfig(16, 32, 32, 2, 2),

            GemmConfig(16, 64, 32, 2, 2),

            GemmConfig(16, 128, 32, 2, 4),

            GemmConfig(16, 256, 32, 2, 4),

            GemmConfig(16, 32, 64, 2, 2),

            GemmConfig(16, 64, 64, 2, 2),

            GemmConfig(16, 128, 64, 2, 4),

            GemmConfig(16, 256, 64, 2, 4),

            GemmConfig(32, 32, 32, 2, 2),

            GemmConfig(32, 64, 32, 2, 2),

            GemmConfig(32, 128, 32, 2, 4),

            GemmConfig(32, 256, 32, 2, 4),

            GemmConfig(32, 32, 64, 2, 2),

            GemmConfig(32, 64, 64, 2, 2),

            GemmConfig(32, 128, 64, 2, 4),

            GemmConfig(32, 256, 64, 2, 4),

            GemmConfig(16, 32, 32, 3, 2),

            GemmConfig(16, 64, 32, 3, 2),

            GemmConfig(16, 128, 32, 3, 4),

            GemmConfig(16, 256, 32, 3, 4),

            GemmConfig(16, 32, 64, 3, 2),

            GemmConfig(16, 64, 64, 3, 2),

            GemmConfig(16, 128, 64, 3, 4),

            GemmConfig(16, 256, 64, 3, 4),

            GemmConfig(32, 32, 32, 3, 2),

            GemmConfig(32, 64, 32, 3, 2),

            GemmConfig(32, 128, 32, 3, 4),

            GemmConfig(32, 256, 32, 3, 4),

            GemmConfig(32, 32, 64, 3, 2),

            GemmConfig(32, 64, 64, 3, 2),

            GemmConfig(32, 128, 64, 3, 4),

            GemmConfig(32, 256, 64, 3, 4),

            GemmConfig(16, 32, 32, 4, 2),

            GemmConfig(16, 64, 32, 4, 2),

            GemmConfig(16, 128, 32, 4, 4),

            GemmConfig(16, 256, 32, 4, 4),

            GemmConfig(16, 32, 64, 4, 2),

            GemmConfig(16, 64, 64, 4, 2),

            GemmConfig(16, 128, 64, 4, 4),

            GemmConfig(16, 256, 64, 4, 4),

            GemmConfig(32, 32, 32, 4, 2),

            GemmConfig(32, 64, 32, 4, 2),

            GemmConfig(32, 128, 32, 4, 4),

            GemmConfig(32, 256, 32, 4, 4),

            GemmConfig(32, 32, 64, 4, 2),

            GemmConfig(32, 64, 64, 4, 2),

            GemmConfig(32, 128, 64, 4, 4),

            GemmConfig(32, 256, 64, 4, 4),

            GemmConfig(16, 32, 32, 5, 2),

            GemmConfig(16, 64, 32, 5, 2),

            GemmConfig(16, 128, 32, 5, 4),

            GemmConfig(16, 256, 32, 5, 4),

            GemmConfig(16, 32, 64, 5, 2),

            GemmConfig(16, 64, 64, 5, 2),

            GemmConfig(16, 128, 64, 5, 4),

            GemmConfig(16, 256, 64, 5, 4),

            GemmConfig(32, 32, 32, 5, 2),

            GemmConfig(32, 64, 32, 5, 2),

            GemmConfig(32, 128, 32, 5, 4),

            GemmConfig(32, 256, 32, 5, 4),

            GemmConfig(32, 32, 64, 5, 2),

            GemmConfig(32, 64, 64, 5, 2),

            GemmConfig(32, 128, 64, 5, 4),

            GemmConfig(32, 256, 64, 5, 4),

            GemmConfig(16, 32, 32, 6, 2),

            GemmConfig(16, 64, 32, 6, 2),

            GemmConfig(16, 128, 32, 6, 4),

            GemmConfig(16, 256, 32, 6, 4),

            GemmConfig(16, 32, 64, 6, 2),

            GemmConfig(16, 64, 64, 6, 2),

            GemmConfig(16, 128, 64, 6, 4),

            GemmConfig(16, 256, 64, 6, 4),

            GemmConfig(32, 32, 32, 6, 2),

            GemmConfig(32, 64, 32, 6, 2),

            GemmConfig(32, 128, 32, 6, 4),

            GemmConfig(32, 256, 32, 6, 4),

            GemmConfig(32, 32, 64, 6, 2),

            GemmConfig(32, 64, 64, 6, 2),

            GemmConfig(32, 128, 64, 6, 4),

            GemmConfig(32, 256, 64, 6, 4),

        ]



        self.scaled_persistent_mm_configs: list[BaseConfig] = [

            GemmConfig(128, 128, 64, 3, 8),

            GemmConfig(128, 128, 128, 3, 8),

            GemmConfig(128, 128, 128, 4, 8),

            GemmConfig(128, 128, 128, 4, 4),

            GemmConfig(128, 128, 128, 3, 4),

            GemmConfig(128, 128, 128, 5, 4),

            GemmConfig(128, 128, 128, 5, 8),

            GemmConfig(128, 128, 128, 6, 8),

            GemmConfig(128, 128, 64, 4, 8),

        ]



                                                                            

                                              

        self.mm_plus_mm_configs: list[BaseConfig] = [

            GemmConfig(64, 64, 32, 2, 4),

            GemmConfig(64, 64, 32, 3, 8),

            GemmConfig(64, 64, 32, 4, 16),

            GemmConfig(64, 32, 32, 4, 8),

            GemmConfig(32, 64, 32, 4, 8),

            GemmConfig(128, 128, 32, 1, 8),

            GemmConfig(64, 64, 64, 1, 8),

            GemmConfig(32, 32, 128, 1, 8),

            GemmConfig(64, 64, 16, 2, 4),

            GemmConfig(32, 32, 16, 1, 2),

        ]



        self.conv_configs: list[BaseConfig] = [

            ConvConfig(64, 256, 16, 2, 4),

            ConvConfig(256, 64, 16, 2, 4),

            ConvConfig(1024, 16, 16, 1, 8),

            ConvConfig(128, 128, 32, 2, 8),

            ConvConfig(64, 64, 32, 2, 4),

            ConvConfig(64, 256, 32, 2, 8),

            ConvConfig(256, 64, 32, 2, 8),

        ]



        self.flex_attn_fwd_autotune_configs: list[FlexConfig] = [

            FlexConfig(128, 64, 3, 4),

            FlexConfig(128, 128, 3, 4),

            FlexConfig(128, 128, 2, 8),

            FlexConfig(64, 128, 3, 4),

            FlexConfig(64, 64, 3, 4),

        ]



        self.flex_attn_bwd_autotune_configs: list[FlexConfig] = [

            FlexConfig(BLOCK1, BLOCK2, s, w)

            for BLOCK1 in [32, 64]

            for BLOCK2 in [32, 64, 128]

            for s in [1, 3, 4, 5]              

            for w in ([4, 8] if BLOCK1 >= 128 or BLOCK2 >= 128 else [4])

            if BLOCK2 % BLOCK1 == 0

        ]



        self.flex_decode_autotune_configs: list[FlexDecodeConfig] = [

            FlexDecodeConfig(64, 3, 2),

            FlexDecodeConfig(32, 3, 2),

            FlexDecodeConfig(128, 3, 2),

        ]



        self.exhaustive_flex_attn_fwd_configs: list[FlexConfig] = [

            FlexConfig(BLOCK_M, BLOCK_N, num_stages, num_warps)

            for BLOCK_M in [16, 32, 64, 128]

            for BLOCK_N in [32, 64, 128]

            for num_stages in [1, 3, 4, 5]

            for num_warps in [2, 4, 8]

        ]



        self.exhaustive_flex_attn_bwd_configs: list[FlexConfig] = [

            FlexConfig(BLOCK1, BLOCK2, num_stages, num_warps)

            for BLOCK1 in [16, 32, 64, 128]

            for BLOCK2 in [16, 32, 64, 128]

            for num_stages in [1, 3, 4, 5]

            for num_warps in [2, 4, 8]

            if BLOCK2 % BLOCK1 == 0

        ]



        self.exhaustive_flex_decode_configs: list[FlexDecodeConfig] = [

            FlexDecodeConfig(block_n, num_stages, num_warps)

            for block_n in [16, 32, 64, 128]

            for num_stages in [1, 3, 4, 5]

            for num_warps in [2, 4, 8]

        ]



    def _finalize_mm_configs(

        self,

        configs: list[BaseConfig],

    ) -> Generator[TritonConfig, None, None]:

        

        used: OrderedSet[tuple[Optional[int], ...]] = OrderedSet()



        max_mm_configs = config.test_configs.max_mm_configs



        for conf in configs:

                                                            

            num_warps = min(conf.num_warps, conf.block_m * conf.block_n // 256)



                                                         

            key: tuple[Optional[int], ...] = (

                conf.block_m,

                conf.block_n,

                conf.block_k,

                conf.num_stages,

                conf.hint_override,

                num_warps,

            )



                                                                    

            group_m = getattr(conf, "group_m", None)

            if group_m is not None:

                key += (group_m,)



            if key not in used and (

                max_mm_configs is None or len(used) < max_mm_configs

            ):

                used.add(key)

                kwargs = {

                    "BLOCK_M": conf.block_m,

                    "BLOCK_N": conf.block_n,

                    "BLOCK_K": conf.block_k,

                    "hint_override": conf.hint_override,

                }

                if group_m is not None:

                    kwargs["GROUP_M"] = group_m

                yield self.triton_config(conf.num_stages, num_warps, **kwargs)



    def _scale_mm_configs(

        self,

        m: int,

        n: int,

        k: int,

        configs: list[BaseConfig],

        scale: float,

        has_int8_tensor: bool,

        exclude: Callable[[sympy.Integer, sympy.Integer, sympy.Integer], bool],

        hint_override: Optional[int] = None,

    ) -> list[BaseConfig]:

        

        if not self.should_scale_configs:

            return configs

        from ..runtime.runtime_utils import next_power_of_2



        min_block_size = 16

        min_block_size_k = 32 if (has_int8_tensor or self.has_int8_tensor) else 16



        scaled_configs = []

        for hint_override in [None] + config.multi_kernel_hints:

            m_hint = max(

                next_power_of_2(

                    V.graph.sizevars.size_hint(

                        m,

                        fallback=config.unbacked_symint_fallback,                          

                        hint_override=hint_override,

                    )

                ),

                min_block_size,

            )

            n_hint = max(

                next_power_of_2(

                    V.graph.sizevars.size_hint(

                        n,

                        fallback=config.unbacked_symint_fallback,                          

                        hint_override=hint_override,

                    )

                ),

                min_block_size,

            )

            k_hint = max(

                next_power_of_2(

                    V.graph.sizevars.size_hint(

                        k,

                        fallback=config.unbacked_symint_fallback,                          

                        hint_override=hint_override,

                    )

                ),

                min_block_size_k,

            )



            for c in configs:

                scaled_config = dataclasses.replace(

                    c,

                    block_m=max(min(int(c.block_m * scale), m_hint), min_block_size),

                    block_n=max(min(int(c.block_n * scale), n_hint), min_block_size),

                    block_k=max(min(int(c.block_k * scale), k_hint), min_block_size_k),

                    hint_override=hint_override,

                )



                if not exclude(

                    scaled_config.block_m, scaled_config.block_n, scaled_config.block_k

                ):

                    scaled_configs.append(scaled_config)



        return scaled_configs



    def _prune_exhaustive_configs(

        self,

        configs: list[BaseConfig],

        dtype_size: int,

    ) -> list[BaseConfig]:

        import torch



        pruned_configs = []

        for gemm_config in configs:

            device = torch.cuda.current_device()

            props = torch.cuda.get_device_properties(device)

            sm_available = props.shared_memory_per_block_optin                              

            NUM_REG = 255



            acc_regs = math.ceil(

                gemm_config.block_m * gemm_config.block_n / (gemm_config.num_warps * 32)

            )



            shared_mem_accum = dtype_size * (

                gemm_config.block_m * gemm_config.block_k

                + gemm_config.block_n * gemm_config.block_k

            )



                                                        

            if shared_mem_accum * gemm_config.num_stages > sm_available:

                continue

                                                                                           

            elif acc_regs > NUM_REG:

                continue



            pruned_configs.append(gemm_config)



        return pruned_configs



    def _filter_configs(self, configs: list[BaseConfig]) -> list[BaseConfig]:

        

        return configs



    def preprocess_mm_configs(

        self,

        m: int,

        n: int,

        k: int,

        configs: list[BaseConfig],

        has_int8_tensor: bool = False,

        scale: float = 1.0,

        exclude: Callable[

            [sympy.Integer, sympy.Integer, sympy.Integer], bool

        ] = lambda m, n, k: False,

        dtype_size: int = 0,

        op_name: str = "mm",                                           

    ) -> Generator[TritonConfig, None, None]:

        configs = self._filter_configs(configs)

        scaled_configs = self._scale_mm_configs(

            m, n, k, configs, scale, has_int8_tensor, exclude

        )

        if config.max_autotune_gemm_search_space == "EXHAUSTIVE":

            assert dtype_size > 0, "dtype_size must be provided for exhaustive search"

            scaled_configs = self._prune_exhaustive_configs(scaled_configs, dtype_size)

        return self._finalize_mm_configs(scaled_configs)



    def triton_config(

        self, num_stages: int, num_warps: int, **kwargs: Any

    ) -> TritonConfig:

        from triton import Config as TritonConfig                              



        return TritonConfig(kwargs, num_stages=num_stages, num_warps=num_warps)



    def get_mm_configs(self) -> partial[Generator[TritonConfig, None, None]]:

        return partial(self.preprocess_mm_configs, configs=self.mm_configs)



    def get_exhaustive_mm_configs(self) -> partial[Generator[TritonConfig, None, None]]:

        return partial(self.preprocess_mm_configs, configs=self.exhaustive_configs)



    def get_conv_configs(self) -> partial[Generator[TritonConfig, None, None]]:

        return partial(

            self.preprocess_mm_configs, configs=self.conv_configs, op_name="conv"

        )



                       

    def get_flex_attn_fwd_configs(self, head_dim: int, dtype: Any) -> list[FlexConfig]:

        flex_attn_fwd_configs: list[FlexConfig] = []



        if config.max_autotune:

            if config.max_autotune_flex_search_space == "EXHAUSTIVE":

                return self.exhaustive_flex_attn_fwd_configs

            flex_attn_fwd_configs += self.flex_attn_fwd_autotune_configs



        if head_dim <= 256:

            if dtype == torch.float32:

                default_config = FlexConfig(64, 64, 3, 4)

            else:

                default_config = FlexConfig(128, 64, 3, 4)

        else:

            if dtype == torch.float32:

                default_config = FlexConfig(32, 16, 3, 4)

            else:

                default_config = FlexConfig(64, 32, 3, 4)



        if default_config not in flex_attn_fwd_configs:

            flex_attn_fwd_configs.append(default_config)



        return flex_attn_fwd_configs



    def get_flex_attn_bwd_configs(self, head_dim: int, dtype: Any) -> list[FlexConfig]:

        flex_attn_bwd_configs: list[FlexConfig] = []



        if config.max_autotune:

            if config.max_autotune_flex_search_space == "EXHAUSTIVE":

                return self.exhaustive_flex_attn_bwd_configs

            flex_attn_bwd_configs += self.flex_attn_bwd_autotune_configs



        default_config = FlexConfig(16, 16, 1, 4)



        if default_config not in flex_attn_bwd_configs:

            flex_attn_bwd_configs.append(default_config)



        return flex_attn_bwd_configs



    def get_flex_decode_configs(

        self, head_dim: int, dtype: Any

    ) -> list[FlexDecodeConfig]:

        flex_decode_configs: list[FlexDecodeConfig] = []



        if config.max_autotune:

            if config.max_autotune_flex_search_space == "EXHAUSTIVE":

                return self.exhaustive_flex_decode_configs

            flex_decode_configs += self.flex_decode_autotune_configs



        default_config = FlexDecodeConfig(block_n=64, num_stages=1, num_warps=2)



        if default_config not in flex_decode_configs:

            flex_decode_configs.append(default_config)



        return flex_decode_configs





class CPUConfigHeuristic(BaseConfigHeuristic):

    



    def _get_cpu_exclude_function(

        self, method: str = "bmm"

    ) -> Callable[[sympy.Integer, sympy.Integer, sympy.Integer], bool]:

        

        if method in ("conv"):



            def exclude_conv(

                m: sympy.Integer, n: sympy.Integer, k: sympy.Integer

            ) -> bool:

                                                                                             

                if m > 256 or n > 256 or k > 256:

                    return True

                return m * n * k > 2**17



            return exclude_conv

        elif method in ("mm", "addmm", "int_mm"):



            def exclude_mm(

                m: sympy.Integer, n: sympy.Integer, k: sympy.Integer

            ) -> bool:

                return m * n > 2**13



            return exclude_mm

        else:                                                     



            def exclude_bmm(

                m: sympy.Integer, n: sympy.Integer, k: sympy.Integer

            ) -> bool:

                if m > 128 or n > 128 or k > 128:

                    return True

                return m * n > 2**12



            return exclude_bmm



    def preprocess_mm_configs(

        self,

        m: int,

        n: int,

        k: int,

        configs: list[BaseConfig],

        has_int8_tensor: bool = False,

        scale: float = 1.0,

        exclude: Callable[

            [sympy.Integer, sympy.Integer, sympy.Integer], bool

        ] = lambda m, n, k: False,

        dtype_size: int = 0,

        op_name: str = "mm",                                           

    ) -> Generator[TritonConfig, None, None]:

        

                                                                   

        cpu_exclude_fn = self._get_cpu_exclude_function(op_name)



                                                              

        return super().preprocess_mm_configs(

            m,

            n,

            k,

            configs=configs,

            has_int8_tensor=has_int8_tensor,

            scale=0.5,

            exclude=cpu_exclude_fn,

            dtype_size=dtype_size,

            op_name=op_name,

        )





class CUDAConfigHeuristic(BaseConfigHeuristic):

    



    def __init__(self) -> None:

        super().__init__()



        self.sm_120_default_flex_config = {

            (torch.float32, 64): FlexConfig(128, 32, 2, 4),

            (torch.float32, 128): FlexConfig(128, 32, 2, 4),

            (torch.float32, 256): FlexConfig(64, 16, 2, 4),

            (torch.bfloat16, 64): FlexConfig(128, 64, 2, 4),

            (torch.bfloat16, 128): FlexConfig(128, 64, 2, 8),

            (torch.bfloat16, 256): FlexConfig(32, 64, 2, 4),

            (torch.float16, 64): FlexConfig(128, 64, 2, 4),

            (torch.float16, 128): FlexConfig(128, 64, 2, 8),

            (torch.float16, 256): FlexConfig(32, 64, 2, 4),

        }



        self.sm_100_default_flex_config = {

            (torch.float32, 64): FlexConfig(128, 32, 3, 4),

            (torch.float32, 128): FlexConfig(32, 64, 3, 4),

            (torch.float32, 256): FlexConfig(32, 32, 3, 4),

            (torch.bfloat16, 64): FlexConfig(128, 128, 3, 4),

            (torch.bfloat16, 128): FlexConfig(128, 64, 3, 8),

            (torch.bfloat16, 256): FlexConfig(64, 32, 3, 4),

            (torch.float16, 64): FlexConfig(128, 128, 3, 4),

            (torch.float16, 128): FlexConfig(128, 64, 3, 8),

            (torch.float16, 256): FlexConfig(64, 32, 3, 4),

        }



        self.h100_default_flex_config = {

            (torch.float32, 64): FlexConfig(128, 32, 3, 4),

            (torch.float32, 128): FlexConfig(32, 64, 3, 4),

            (torch.float32, 256): FlexConfig(32, 32, 3, 4),

            (torch.bfloat16, 64): FlexConfig(128, 128, 3, 4),

            (torch.bfloat16, 128): FlexConfig(128, 64, 3, 8),

            (torch.bfloat16, 256): FlexConfig(64, 32, 3, 4),

            (torch.float16, 64): FlexConfig(128, 128, 3, 4),

            (torch.float16, 128): FlexConfig(128, 64, 3, 8),

            (torch.float16, 256): FlexConfig(64, 32, 3, 4),

        }



        self.a100_default_flex_config = {

            (torch.float32, 64): FlexConfig(128, 32, 3, 4),

            (torch.float32, 128): FlexConfig(128, 32, 3, 4),

            (torch.float32, 256): FlexConfig(64, 16, 3, 4),

            (torch.bfloat16, 64): FlexConfig(128, 64, 3, 4),

            (torch.bfloat16, 128): FlexConfig(128, 64, 3, 8),

            (torch.bfloat16, 256): FlexConfig(32, 64, 3, 4),

            (torch.float16, 64): FlexConfig(128, 64, 3, 4),

            (torch.float16, 128): FlexConfig(128, 64, 3, 8),

            (torch.float16, 256): FlexConfig(32, 64, 3, 4),

        }



    def get_flex_attn_fwd_configs(self, head_dim: int, dtype: Any) -> list[FlexConfig]:

        capability = torch.cuda.get_device_capability()

        flex_attn_fwd_configs: list[FlexConfig] = []



        if config.max_autotune:

            if config.max_autotune_flex_search_space == "EXHAUSTIVE":

                return self.exhaustive_flex_attn_fwd_configs

            flex_attn_fwd_configs += self.flex_attn_fwd_autotune_configs



        if head_dim <= 256:

            if dtype == torch.float32:

                default_config = FlexConfig(64, 64, 3, 4)

            else:

                default_config = FlexConfig(128, 64, 3, 4)

            if capability >= (12, 0):

                default_config = self.sm_120_default_flex_config.get(

                    (dtype, head_dim), default_config

                )

            elif capability >= (10, 0):

                default_config = self.sm_100_default_flex_config.get(

                    (dtype, head_dim), default_config

                )

            elif capability == (9, 0):

                default_config = self.h100_default_flex_config.get(

                    (dtype, head_dim), default_config

                )

            elif capability >= (8, 0):

                default_config = self.a100_default_flex_config.get(

                    (dtype, head_dim), default_config

                )

        else:

            if dtype == torch.float32:

                default_config = FlexConfig(32, 16, 3, 4)

            else:

                default_config = FlexConfig(64, 32, 3, 4)



        if default_config not in flex_attn_fwd_configs:

            flex_attn_fwd_configs.append(default_config)



        return flex_attn_fwd_configs



    def get_flex_attn_bwd_configs(self, head_dim: int, dtype: Any) -> list[FlexConfig]:

        capability = torch.cuda.get_device_capability()



        flex_attn_bwd_configs: list[FlexConfig] = []



        if config.max_autotune:

            if config.max_autotune_flex_search_space == "EXHAUSTIVE":

                return self.exhaustive_flex_attn_bwd_configs

            flex_attn_bwd_configs += self.flex_attn_bwd_autotune_configs



        if dtype == torch.float32:

            default_config = FlexConfig(16, 16, 1, 4)

        elif head_dim <= 256 and capability == (9, 0):        

            if head_dim == 64:

                default_config = FlexConfig(64, 64, 3, 4)

            elif head_dim == 128:

                default_config = FlexConfig(64, 128, 3, 8)

            else:

                default_config = FlexConfig(64, 64, 2, 4)

        elif head_dim <= 256 and capability >= (10, 0):        

            if head_dim == 64 or head_dim == 128:

                default_config = FlexConfig(32, 32, 2, 4)

            else:

                default_config = FlexConfig(32, 32, 1, 4)

        elif capability >= (8, 0):        

            if head_dim == 64:

                default_config = FlexConfig(32, 128, 3, 4)

            elif head_dim == 128:

                                                          

                num_stages = 3 if capability[1] == 0 else 2

                default_config = FlexConfig(64, 64, num_stages, 4)

            else:

                default_config = FlexConfig(64, 64, 2, 4)

        else:                                               

            default_config = FlexConfig(16, 16, 1, 4)



        if default_config not in flex_attn_bwd_configs:

            flex_attn_bwd_configs.append(default_config)



        return flex_attn_bwd_configs



    def get_flex_decode_configs(

        self, head_dim: int, dtype: Any

    ) -> list[FlexDecodeConfig]:

        capability = torch.cuda.get_device_capability()



        default_config = FlexDecodeConfig(64, 1, 2)



        flex_decode_configs: list[FlexDecodeConfig] = []



        if config.max_autotune:

            if config.max_autotune_flex_search_space == "EXHAUSTIVE":

                return self.exhaustive_flex_decode_configs

            flex_decode_configs += self.flex_decode_autotune_configs



        if capability in [(9, 0), (10, 0), (10, 3)]:                         

            if head_dim > 128 and dtype == torch.float32:

                default_config = FlexDecodeConfig(64, 1, 2)

            else:

                default_config = FlexDecodeConfig(64, 3, 2)

        else:

            default_config = FlexDecodeConfig(64, 1, 2)



        if default_config not in flex_decode_configs:

            flex_decode_configs.append(default_config)



        return flex_decode_configs





class ROCmConfigHeuristic(BaseConfigHeuristic):

    



    def __init__(self) -> None:

        super().__init__()



        self.default_num_stages = get_backend_num_stages()



        self.mm_configs: list[BaseConfig] = [

            ROCmGemmConfig(

                16, 16, 256, self.default_num_stages, 4, group_m=4, waves_per_eu=2

            ),

            ROCmGemmConfig(32, 16, 256, self.default_num_stages, 4, group_m=4),

            ROCmGemmConfig(

                32, 32, 16, self.default_num_stages, 4, group_m=8, waves_per_eu=2

            ),

            ROCmGemmConfig(32, 32, 128, self.default_num_stages, 4, group_m=8),

            ROCmGemmConfig(32, 64, 64, self.default_num_stages, 4, group_m=8),

            ROCmGemmConfig(

                64, 16, 128, self.default_num_stages, 4, group_m=8, waves_per_eu=2

            ),

            ROCmGemmConfig(64, 32, 32, self.default_num_stages, 4, group_m=8),

            ROCmGemmConfig(64, 32, 64, self.default_num_stages, 4, group_m=8),

            ROCmGemmConfig(64, 32, 64, self.default_num_stages, 8, group_m=8),

            ROCmGemmConfig(64, 32, 128, self.default_num_stages, 4, group_m=8),

            ROCmGemmConfig(64, 64, 16, self.default_num_stages, 4, group_m=8),

            ROCmGemmConfig(64, 64, 64, self.default_num_stages, 4, group_m=4),

            ROCmGemmConfig(64, 64, 128, self.default_num_stages, 8, group_m=16),

            ROCmGemmConfig(64, 64, 256, self.default_num_stages, 8, group_m=4),

            ROCmGemmConfig(

                64, 128, 32, self.default_num_stages, 4, group_m=4, waves_per_eu=2

            ),

            ROCmGemmConfig(64, 128, 32, self.default_num_stages, 8, group_m=8),

            ROCmGemmConfig(64, 128, 64, self.default_num_stages, 8, group_m=4),

            ROCmGemmConfig(64, 128, 128, self.default_num_stages, 8, group_m=4),

            ROCmGemmConfig(128, 32, 32, self.default_num_stages, 4, group_m=8),

            ROCmGemmConfig(128, 32, 64, self.default_num_stages, 4, group_m=8),

            ROCmGemmConfig(

                128, 64, 32, self.default_num_stages, 4, group_m=8, waves_per_eu=2

            ),

            ROCmGemmConfig(128, 64, 64, self.default_num_stages, 4, group_m=16),

            ROCmGemmConfig(128, 64, 128, self.default_num_stages, 8, group_m=4),

            ROCmGemmConfig(

                128, 128, 32, self.default_num_stages, 4, group_m=16, waves_per_eu=2

            ),

            ROCmGemmConfig(128, 128, 32, self.default_num_stages, 8, group_m=16),

            ROCmGemmConfig(

                128, 128, 32, self.default_num_stages, 8, group_m=16, waves_per_eu=2

            ),

            ROCmGemmConfig(128, 128, 64, self.default_num_stages, 4, group_m=16),

            ROCmGemmConfig(128, 128, 64, self.default_num_stages, 8, group_m=8),

            ROCmGemmConfig(128, 128, 128, self.default_num_stages, 8, group_m=16),

            ROCmGemmConfig(

                128, 256, 32, self.default_num_stages, 4, group_m=16, waves_per_eu=2

            ),

            ROCmGemmConfig(128, 256, 64, self.default_num_stages, 8, group_m=4),

            ROCmGemmConfig(256, 64, 64, self.default_num_stages, 8, group_m=4),

            ROCmGemmConfig(

                256, 128, 32, self.default_num_stages, 4, group_m=4, waves_per_eu=2

            ),

            ROCmGemmConfig(256, 128, 32, self.default_num_stages, 8, group_m=16),

            ROCmGemmConfig(256, 128, 64, self.default_num_stages, 8, group_m=4),

            ROCmGemmConfig(256, 256, 64, self.default_num_stages, 8, group_m=4),

        ]



                                          

        self.exhaustive_configs: list[BaseConfig] = [

            ROCmGemmConfig(

                BLOCK_M,

                BLOCK_N,

                BLOCK_K,

                num_stages,

                num_warps,

                group_m,

                matrix_instr_nonkdim,

                waves_per_eu,

                kpack,

            )

            for BLOCK_M, BLOCK_N, BLOCK_K in itertools.product(

                [16, 32, 64, 128, 256], repeat=3

            )

            for num_stages in [1, self.default_num_stages]

            for num_warps in [4, 8]

            for group_m in [4, 8, 16]

            for matrix_instr_nonkdim in [0, 16]

            for waves_per_eu in [0, 2]

            for kpack in [2]

        ]



        self.default_flex_config = {

            (torch.float32, 64): ROCmFlexConfig(128, 32, 1, 4),

            (torch.float32, 128): ROCmFlexConfig(128, 32, 1, 4),

            (torch.float32, 256): ROCmFlexConfig(64, 16, 1, 4),

            (torch.bfloat16, 64): ROCmFlexConfig(128, 64, 1, 8),

            (torch.bfloat16, 128): ROCmFlexConfig(128, 64, 1, 8),

            (torch.bfloat16, 256): ROCmFlexConfig(32, 64, 1, 8),

            (torch.float16, 64): ROCmFlexConfig(128, 64, 1, 8),

            (torch.float16, 128): ROCmFlexConfig(128, 64, 1, 8),

            (torch.float16, 256): ROCmFlexConfig(32, 64, 1, 4),

        }



        self.flex_attn_fwd_autotune_configs: list[FlexConfig] = [

            ROCmFlexConfig(BLOCK1, BLOCK2, 1, w)

            for BLOCK1 in [16, 64, 128]

            for BLOCK2 in [16, 32, 64, 128]

            for w in [4, 8]

        ]



        self.flex_attn_bwd_autotune_configs: list[FlexConfig] = [

            ROCmFlexConfig(BLOCK1, BLOCK2, 1, w, mfma)

            for BLOCK1 in [16, 32, 64]

            for BLOCK2 in [32, 64, 128]

            for w in ([4, 8] if BLOCK1 >= 128 or BLOCK2 >= 128 else [4])

            for mfma in [0, 16]

            if BLOCK2 % BLOCK1 == 0

        ]



        self.flex_decode_autotune_configs: list[FlexDecodeConfig] = [

            ROCmFlexDecodeConfig(32, 1, 4),

            ROCmFlexDecodeConfig(64, 1, 4),

            ROCmFlexDecodeConfig(128, 1, 4),

            ROCmFlexDecodeConfig(32, 1, 8),

            ROCmFlexDecodeConfig(64, 1, 8),

            ROCmFlexDecodeConfig(128, 1, 8),

        ]



        self.exhaustive_flex_attn_fwd_configs: list[FlexConfig] = [

            ROCmFlexConfig(BLOCK_M, BLOCK_N, num_stages, num_warps, mfma, wpeu)

            for BLOCK_M in [16, 32, 64, 128]

            for BLOCK_N in [32, 64, 128]

            for num_stages in [1, 2]

            for num_warps in [2, 4, 8]

            for mfma in [0, 16]

            for wpeu in [0, int(8 // num_warps)]

        ]



        self.exhaustive_flex_attn_bwd_configs: list[FlexConfig] = [

            ROCmFlexConfig(BLOCK1, BLOCK2, num_stages, num_warps, mfma, wpeu)

            for BLOCK1 in [16, 32, 64, 128]

            for BLOCK2 in [16, 32, 64, 128]

            for num_stages in [1, 2]

            for num_warps in [2, 4, 8]

            for mfma in [0, 16]

            for wpeu in [0, int(8 // num_warps)]

            if BLOCK2 % BLOCK1 == 0

        ]



        self.exhaustive_flex_decode_configs: list[FlexDecodeConfig] = [

            ROCmFlexDecodeConfig(block_n, num_stages, num_warps, mfma, wpeu, kpack=2)

            for block_n in [16, 32, 64, 128]

            for num_stages in [1, 2]

            for num_warps in [2, 4, 8]

            for mfma in [0, 16]

            for wpeu in [0, int(8 // num_warps)]

        ]



    def _prune_exhaustive_configs(

        self,

        configs: list[BaseConfig],

        dtype_size: int,

    ) -> list[BaseConfig]:

        return configs



    def _filter_configs(self, configs: list[BaseConfig]) -> list[BaseConfig]:

        

        for c in configs:

            c.num_stages = self.default_num_stages

        return super()._filter_configs(configs)



    def _finalize_mm_configs(

        self,

        configs: list[BaseConfig],

    ) -> Generator[TritonConfig, None, None]:

        

        used: OrderedSet[tuple[int, ...]] = OrderedSet()



        max_mm_configs = config.test_configs.max_mm_configs



        for conf in configs:

                                                            

            conf.num_warps = min(conf.num_warps, conf.block_m * conf.block_n // 256)



                                                                  

            matrix_instr_nonkdim = getattr(conf, "matrix_instr_nonkdim", 16)

            waves_per_eu = getattr(conf, "waves_per_eu", 0)

            kpack = getattr(conf, "kpack", 2)



            if matrix_instr_nonkdim != 0 and (

                conf.block_m % matrix_instr_nonkdim != 0

                or conf.block_n % matrix_instr_nonkdim != 0

            ):

                                                                                 

                continue



                                                         

            key: tuple[int, ...] = (

                conf.block_m,

                conf.block_n,

                conf.block_k,

                conf.num_stages,

                conf.num_warps,

                waves_per_eu,

                matrix_instr_nonkdim,

                kpack,

            )



                                                                    

            group_m = getattr(conf, "group_m", None)

            if group_m is not None:

                key += (group_m,)



            if waves_per_eu != 0:

                waves_per_eu = int(8 // conf.num_warps)



            if key not in used and (

                max_mm_configs is None or len(used) < max_mm_configs

            ):

                used.add(key)

                kwargs = {

                    "BLOCK_M": conf.block_m,

                    "BLOCK_N": conf.block_n,

                    "BLOCK_K": conf.block_k,

                    "num_stages": conf.num_stages,

                    "num_warps": conf.num_warps,

                    "matrix_instr_nonkdim": matrix_instr_nonkdim,

                    "waves_per_eu": waves_per_eu,

                    "kpack": kpack,

                }

                if group_m is not None:

                    kwargs["GROUP_M"] = group_m

                yield self.triton_config(**kwargs)



    def get_flex_attn_fwd_configs(self, head_dim: int, dtype: Any) -> list[FlexConfig]:

        flex_attn_fwd_configs: list[FlexConfig] = []



        if config.max_autotune:

            if config.max_autotune_flex_search_space == "EXHAUSTIVE":

                return self.exhaustive_flex_attn_fwd_configs

            flex_attn_fwd_configs += self.flex_attn_fwd_autotune_configs



        if head_dim <= 256:

            if dtype == torch.float32:

                default_config = ROCmFlexConfig(64, 64, 1, 4)

            else:

                default_config = ROCmFlexConfig(128, 64, 1, 8)

            default_config = self.default_flex_config.get(

                (dtype, head_dim), default_config

            )

        else:

            if dtype == torch.float32:

                default_config = ROCmFlexConfig(32, 16, 1, 4)

            else:

                default_config = ROCmFlexConfig(64, 32, 1, 4)



        if default_config not in flex_attn_fwd_configs:

            flex_attn_fwd_configs.append(default_config)



        return flex_attn_fwd_configs



    def get_flex_attn_bwd_configs(self, head_dim: int, dtype: Any) -> list[FlexConfig]:

        flex_attn_bwd_configs: list[FlexConfig] = []



        if config.max_autotune:

            if config.max_autotune_flex_search_space == "EXHAUSTIVE":

                return self.exhaustive_flex_attn_bwd_configs

            flex_attn_bwd_configs += self.flex_attn_bwd_autotune_configs



        if dtype == torch.float32:

            default_config = ROCmFlexConfig(16, 16, 1, 4)

        elif head_dim <= 256:

            if head_dim == 64:

                default_config = ROCmFlexConfig(64, 64, 1, 4)

            elif head_dim == 128:

                default_config = ROCmFlexConfig(64, 128, 1, 8)

            else:

                default_config = ROCmFlexConfig(64, 64, 1, 4)

        else:

            default_config = ROCmFlexConfig(16, 16, 1, 4)



        if default_config not in flex_attn_bwd_configs:

            flex_attn_bwd_configs.append(default_config)



        return flex_attn_bwd_configs



    def get_flex_decode_configs(

        self, head_dim: int, dtype: Any

    ) -> list[FlexDecodeConfig]:

        flex_decode_configs: list[FlexDecodeConfig] = []



        if config.max_autotune:

            if config.max_autotune_flex_search_space == "EXHAUSTIVE":

                return self.exhaustive_flex_decode_configs

            flex_decode_configs += self.flex_decode_autotune_configs



        default_config = ROCmFlexDecodeConfig(64, 1, 4)



        if default_config not in flex_decode_configs:

            flex_decode_configs.append(default_config)



        return flex_decode_configs





class XPUConfigHeuristic(BaseConfigHeuristic):

    



    def __init__(self) -> None:

        super().__init__()



        self.xpu_default_flex_config = {

            (torch.float32, 64): FlexConfig(128, 32, 1, 16),

            (torch.float32, 128): FlexConfig(128, 32, 1, 16),

            (torch.float32, 256): FlexConfig(64, 16, 1, 8),

            (torch.bfloat16, 64): FlexConfig(128, 64, 1, 16),

            (torch.bfloat16, 128): FlexConfig(128, 64, 1, 16),

            (torch.bfloat16, 256): FlexConfig(32, 64, 1, 4),

            (torch.float16, 64): FlexConfig(128, 64, 1, 16),

            (torch.float16, 128): FlexConfig(128, 64, 1, 16),

            (torch.float16, 256): FlexConfig(32, 64, 1, 4),

        }

        self.flex_attn_fwd_autotune_configs: list[FlexConfig] = [

            FlexConfig(32, 16, 2, 4),

            FlexConfig(128, 64, 2, 16),

            FlexConfig(128, 64, 2, 8),

            FlexConfig(128, 32, 2, 16),

            FlexConfig(128, 32, 2, 8),

        ]

        self.flex_attn_bwd_autotune_configs: list[FlexConfig] = []

        self.flex_decode_autotune_configs: list[FlexDecodeConfig] = []



        if not bool(os.getenv("CI")):

            self.flex_attn_bwd_autotune_configs += [

                FlexConfig(BLOCK1, BLOCK2, s, w)

                for BLOCK1 in [32, 64]

                for BLOCK2 in [32, 64, 128]

                for s in [1, 3, 4, 5]              

                for w in ([4, 8] if BLOCK1 >= 128 or BLOCK2 >= 128 else [4])

                if BLOCK2 % BLOCK1 == 0

            ]

            self.flex_decode_autotune_configs += [

                FlexDecodeConfig(32, 1, 2),

                FlexDecodeConfig(32, 1, 1),

                FlexDecodeConfig(32, 2, 2),

                FlexDecodeConfig(32, 2, 1),

                FlexDecodeConfig(64, 1, 2),

                FlexDecodeConfig(64, 1, 1),

                FlexDecodeConfig(64, 2, 2),

                FlexDecodeConfig(64, 2, 1),

            ]



    def get_flex_attn_fwd_configs(self, head_dim: int, dtype: Any) -> list[FlexConfig]:

        flex_attn_fwd_configs: list[FlexConfig] = []



        if config.max_autotune:

            if config.max_autotune_flex_search_space == "EXHAUSTIVE":

                return self.exhaustive_flex_attn_fwd_configs

            flex_attn_fwd_configs += self.flex_attn_fwd_autotune_configs



        if head_dim <= 256:

            if dtype == torch.float32:

                default_config = FlexConfig(64, 64, 1, 8)

            else:

                default_config = FlexConfig(128, 64, 1, 16)

            default_config = self.xpu_default_flex_config.get(

                (dtype, head_dim), default_config

            )

        else:

            if dtype == torch.float32:

                default_config = FlexConfig(32, 16, 1, 4)

            else:

                default_config = FlexConfig(64, 32, 1, 8)



        if default_config not in flex_attn_fwd_configs:

            flex_attn_fwd_configs.append(default_config)



        return flex_attn_fwd_configs



    def get_flex_attn_bwd_configs(self, head_dim: int, dtype: Any) -> list[FlexConfig]:

        flex_attn_bwd_configs: list[FlexConfig] = []



        if config.max_autotune:

            if config.max_autotune_flex_search_space == "EXHAUSTIVE":

                return self.exhaustive_flex_attn_bwd_configs

            flex_attn_bwd_configs += self.flex_attn_bwd_autotune_configs



        if dtype == torch.float32:

            default_config = FlexConfig(16, 16, 1, 4)

        elif head_dim <= 256:

            if head_dim == 64:

                default_config = FlexConfig(64, 64, 1, 8)

            elif head_dim == 128:

                default_config = FlexConfig(64, 128, 1, 8)

            else:

                default_config = FlexConfig(64, 64, 1, 8)

        else:                                               

            default_config = FlexConfig(16, 16, 1, 4)



        if default_config not in flex_attn_bwd_configs:

            flex_attn_bwd_configs.append(default_config)



        return flex_attn_bwd_configs



    def get_flex_decode_configs(

        self, head_dim: int, dtype: Any

    ) -> list[FlexDecodeConfig]:

        flex_decode_configs: list[FlexDecodeConfig] = []



        if config.max_autotune:

            if config.max_autotune_flex_search_space == "EXHAUSTIVE":

                return self.exhaustive_flex_decode_configs

            flex_decode_configs += self.flex_decode_autotune_configs



        default_config = FlexDecodeConfig(64, 1, 2)



        if default_config not in flex_decode_configs:

            flex_decode_configs.append(default_config)



        return flex_decode_configs





class MTIAConfigHeuristic(BaseConfigHeuristic):

    





                                 

class MMTemplateConfigMixin(TemplateConfigHeuristics):

    



                                                                         

    get_mm_configs: Callable[[], partial[Generator[TritonConfig, None, None]]]

    get_exhaustive_mm_configs: Callable[

        [], partial[Generator[TritonConfig, None, None]]

    ]

    _filter_configs: Callable[[list[BaseConfig]], list[BaseConfig]]



    def _get_config_generator(

        self,

    ) -> partial[Generator[TritonConfig, None, None]]:

        

                                       

        if config.max_autotune_gemm_search_space == "EXHAUSTIVE":

            return self.get_exhaustive_mm_configs()

        else:

            return self.get_mm_configs()



    def get_template_configs(

        self,

        kernel_inputs: KernelInputs,

        layout: Any,

        op_name: str,

    ) -> Generator[dict[str, Any], None, None]:

        

        assert isinstance(kernel_inputs, MMKernelInputs), (

            f"{self.__class__.__name__} requires MMKernelInputs"

        )

        input_nodes = kernel_inputs.nodes()

        if len(input_nodes) < 2:

            raise ValueError(f"Need at least 2 input tensors, got {len(input_nodes)}")



                                            

        m, n, k = kernel_inputs.mnk_symbolic()



                                                          

        dtype = kernel_inputs.dtype()



                                              

        configs = self._get_config_generator()



                                      

        for c in configs(m, n, k, dtype_size=dtype.itemsize, op_name=op_name):

            template_kwargs = self._convert_config_to_template_kwargs(

                c, m, n, k, layout

            )

            yield template_kwargs



    def _convert_config_to_template_kwargs(

        self,

        triton_config: TritonConfig,

        m: sympy.Integer,

        n: sympy.Integer,

        k: sympy.Integer,

        layout: Any,

    ) -> dict[str, Any]:

        

                                   

        even_k_symbolic = (

                                             

            sympy.gcd(k, triton_config.kwargs["BLOCK_K"])

            == triton_config.kwargs["BLOCK_K"]

        )



                              

        allow_tf32 = torch.backends.cuda.matmul.allow_tf32 and (

            not inductor_config.force_same_precision

            or ((m % 16) == 0 and (n % 16) == 0 and (k % 8) == 0)

        )



                            

        options_dict = dict(

            EVEN_K=even_k_symbolic,

            ALLOW_TF32=allow_tf32,

            USE_FAST_ACCUM=False,                         

            ACC_TYPE=self._get_acc_type(layout.dtype),

            num_stages=triton_config.num_stages,

            num_warps=triton_config.num_warps,

            **triton_config.kwargs,

        )



                                                    

        if "GROUP_M" not in triton_config.kwargs:

            group_m = triton_config.kwargs.get("GROUP_M", 8)

            options_dict["GROUP_M"] = group_m



        return options_dict



    def _get_acc_type(self, dtype: torch.dtype) -> str:

        

        if dtype in (torch.float16, torch.bfloat16):

            return "tl.float32"

        return f"tl.{dtype}".replace("torch.", "")





                                         

class INT8MMTemplateConfigMixin(MMTemplateConfigMixin):

    



    def __init__(self) -> None:

        super().__init__()

        self.has_int8_tensor = True





                                                            

class MMPlusMMTemplateConfigMixin(MMTemplateConfigMixin):

    



                                                         

                                       

    def __init__(self) -> None:

        super().__init__()

        self.should_scale_configs = False





                                      

class TMAConfigMixin(MMTemplateConfigMixin):

    



    def _filter_configs(self, configs: list[BaseConfig]) -> list[BaseConfig]:

        

        configs = [c for c in configs if c.num_warps != 2]

        return super()._filter_configs(configs)



    def get_template_configs(

        self,

        kernel_inputs: KernelInputs,

        layout: Any,

        op_name: str,

    ) -> Generator[dict[str, Any], None, None]:

        

                                                   

        for template_kwargs in super().get_template_configs(

            kernel_inputs, layout, op_name

        ):

                                                                                   

            input_nodes = kernel_inputs.nodes()

            self._add_tma_options(template_kwargs, input_nodes)

            yield template_kwargs



    def _add_tma_options(

        self, template_kwargs: dict[str, Any], input_nodes: list[Any]

    ) -> None:

        

                                                              

        mat1 = input_nodes[-2]

        mat2 = input_nodes[-1]



        tma_opts = {

            "A_ROW_MAJOR": not mat1.layout.is_transposed(),

            "B_ROW_MAJOR": not mat2.layout.is_transposed(),

            "NUM_SMS": get_num_sms(),

            "TMA_SIZE": TMA_DESCRIPTOR_SIZE,

            "TMA_EXPERIMENTAL_API": not has_triton_stable_tma_api(),

        }

        template_kwargs.update(tma_opts)





                                                            

class ScaledMMConfigMixin(MMTemplateConfigMixin):

    



    def get_template_configs(

        self,

        kernel_inputs: KernelInputs,

        layout: Any,

        op_name: str,

    ) -> Generator[dict[str, Any], None, None]:

        

        input_nodes = kernel_inputs.nodes()



                                                            

        assert len(input_nodes) >= 4, (

            f"scaled_mm requires at least 4 inputs, got {len(input_nodes)}"

        )



                                                                                                     

        scale_a = input_nodes[2]

        scale_b = input_nodes[3]



                                                                        

        def are_compatible_scales(size_a: Any, size_b: Any) -> bool:

                                              

            if len(size_a) == len(size_b):

                return True



                                                       

            if len(size_a) <= 1 and len(size_b) <= 1:

                return True



            return False



        def is_scalar_like(sz: Any) -> bool:

            return (len(sz) == 0) or all(

                V.graph.sizevars.statically_known_equals(d, 1) for d in sz

            )



        size_a, size_b = scale_a.get_size(), scale_b.get_size()

        assert are_compatible_scales(size_a, size_b), (

            "Expect scale_a and scale_b to be either both scalars (including single-element tensors) "

            f"or 1-dimensional tensors with the same size. Got scale_a: {len(size_a)} and scale_b: {len(size_b)}."

        )



                                                   

        for template_kwargs in super().get_template_configs(

            kernel_inputs, layout, op_name

        ):

                                                                                     

                                                     

            template_kwargs["ACC_TYPE"] = "tl.float32"

                                                                        

            both_scalar_like = is_scalar_like(size_a) and is_scalar_like(size_b)

            template_kwargs["SCALING_ROWWISE"] = not both_scalar_like



            yield template_kwargs





                                                            

class ScaledTMAConfigMixin(ScaledMMConfigMixin):

    



    def _filter_configs(self, configs: list[BaseConfig]) -> list[BaseConfig]:

        

        configs = [c for c in configs if c.num_warps != 2]

        return super()._filter_configs(configs)



    def get_template_configs(

        self,

        kernel_inputs: KernelInputs,

        layout: Any,

        op_name: str,

    ) -> Generator[dict[str, Any], None, None]:

        

                                                             

        for template_kwargs in super().get_template_configs(

            kernel_inputs, layout, op_name

        ):

                                                               

            template_kwargs["TMA_SIZE"] = TMA_DESCRIPTOR_SIZE

            template_kwargs["NUM_SMS"] = get_num_sms()

            template_kwargs["TMA_EXPERIMENTAL_API"] = not has_triton_stable_tma_api()



            yield template_kwargs





                                                                





                                                                              

@register_template_heuristic("mm", "cuda", register=torch.version.hip is None)

                                                                              

@register_template_heuristic("bmm", "cuda", register=torch.version.hip is None)

class CUDAMMTemplateConfigHeuristic(MMTemplateConfigMixin, CUDAConfigHeuristic):

    





                                                                

                                                                              

@register_template_heuristic("mm-ah", "cuda", register=torch.version.hip is None)

class CUDAMMAHTemplateConfigHeuristic(MMTemplateConfigMixin, CUDAConfigHeuristic):

    



    def __init__(self) -> None:

        super().__init__()

                                                      

        self.mm_configs = self.extra_mm_configs

        self.exhaustive_configs = self.extra_mm_configs





                                                                              

@register_template_heuristic(

    "mm_persistent_tma", "cuda", register=torch.version.hip is None

)

class CUDAPersistentTMATemplateConfigHeuristic(TMAConfigMixin, CUDAConfigHeuristic):

    



    def __init__(self) -> None:

        super().__init__()

                                                          

        self.mm_configs = self.persistent_mm_configs





@register_template_heuristic(

    "mm_persistent_tma",

    "xpu",

)

class XPUPersistentTMATemplateConfigHeuristic(TMAConfigMixin, XPUConfigHeuristic):

    



    def __init__(self) -> None:

        super().__init__()

                                                          

        self.mm_configs = self.persistent_mm_configs





                                                                              

@register_template_heuristic(

    "mm", "cuda", register=torch.version.hip is None, op_name="scaled_mm"

)

class CUDAScaledMMTemplateConfigHeuristic(ScaledMMConfigMixin, CUDAConfigHeuristic):

    



    def __init__(self) -> None:

        super().__init__()

                                                      

        self.mm_configs = self.scaled_mm_configs

                                                                               

                                                             

                                                                                   

                       

        self.exhaustive_configs = self.scaled_mm_configs





                                                                              

@register_template_heuristic(

    "scaled_mm_device_tma", "cuda", register=torch.version.hip is None

)

class CUDAScaledTMATemplateConfigHeuristic(ScaledTMAConfigMixin, CUDAConfigHeuristic):

    



    def __init__(self) -> None:

        super().__init__()

                                                                         

        self.mm_configs = self.scaled_persistent_mm_configs

                                                                               

                                                             

                                                                                   

                       

        self.exhaustive_configs = self.scaled_persistent_mm_configs





                                                                              

@register_template_heuristic("mm_plus_mm", "cuda", register=torch.version.hip is None)

class CUDAMMPlusMMTemplateConfigHeuristic(

    MMPlusMMTemplateConfigMixin, CUDAConfigHeuristic

):

    



    def __init__(self) -> None:

        super().__init__()

                                                       

        self.mm_configs = self.mm_plus_mm_configs

                                                                               

                                                             

                                                                                   

                       

        self.exhaustive_configs = self.mm_plus_mm_configs





                                                                              

@register_template_heuristic(

    "mm", "cuda", register=torch.version.hip is None, op_name="int_mm"

)

class CUDAInt8MMTemplateConfigHeuristic(INT8MMTemplateConfigMixin, CUDAConfigHeuristic):

    



    def __init__(self) -> None:

        super().__init__()

                                                    

        self.mm_configs = self.int8_mm_configs

                                                                               

                                                             

                                                                                   

                       

        self.exhaustive_configs = self.int8_mm_configs





                                





                                                                              

@register_template_heuristic("mm", "cuda", register=torch.version.hip is not None)

                                                                              

@register_template_heuristic("bmm", "cuda", register=torch.version.hip is not None)

class ROCmMMTemplateConfigHeuristic(MMTemplateConfigMixin, ROCmConfigHeuristic):

    





                                                                

                                                                              

@register_template_heuristic("mm-ah", "cuda", register=torch.version.hip is not None)

class ROCmMMAHTemplateConfigHeuristic(MMTemplateConfigMixin, ROCmConfigHeuristic):

    



    def __init__(self) -> None:

        super().__init__()

                                                      

        self.mm_configs = self.extra_mm_configs

        self.exhaustive_configs = self.extra_mm_configs





                                                                              

@register_template_heuristic(

    "mm", "cuda", register=torch.version.hip is not None, op_name="scaled_mm"

)

class ROCmScaledMMTemplateConfigHeuristic(ScaledMMConfigMixin, ROCmConfigHeuristic):

    



    def __init__(self) -> None:

        super().__init__()

                                                      

        self.mm_configs = self.scaled_mm_configs

                                                                               

                                                             

                                                                                   

                       

        self.exhaustive_configs = self.scaled_mm_configs





                                                                              

@register_template_heuristic(

    "mm", "cuda", register=torch.version.hip is not None, op_name="int_mm"

)

class ROCmInt8MMTemplateConfigHeuristic(INT8MMTemplateConfigMixin, ROCmConfigHeuristic):

    



    def __init__(self) -> None:

        super().__init__()

                                                    

        self.mm_configs = self.int8_mm_configs

                                                                               

                                                             

                                                                                   

                       

        self.exhaustive_configs = self.int8_mm_configs





                                                                              

@register_template_heuristic(

    "mm_plus_mm", "cuda", register=torch.version.hip is not None

)

class ROCmMMPlusMMTemplateConfigHeuristic(

    MMPlusMMTemplateConfigMixin, ROCmConfigHeuristic

):

    



    def __init__(self) -> None:

        super().__init__()

                                                                                         

                                                                                            

        self.default_num_stages = 1

                                                       

        self.mm_configs = self.mm_plus_mm_configs

                                                                               

                                                             

                                                                                   

                       

        self.exhaustive_configs = self.mm_plus_mm_configs





                               





@register_template_heuristic("mm", "cpu")

@register_template_heuristic("bmm", "cpu")

class CPUMMTemplateConfigHeuristic(MMTemplateConfigMixin, CPUConfigHeuristic):

    





@register_template_heuristic("mm", "cpu", op_name="scaled_mm")

class CPUScaledMMTemplateConfigHeuristic(ScaledMMConfigMixin, CPUConfigHeuristic):

    



    def __init__(self) -> None:

        super().__init__()

                                                      

        self.mm_configs = self.scaled_mm_configs

                                                                               

                                                             

                                                                                   

                       

        self.exhaustive_configs = self.scaled_mm_configs





@register_template_heuristic("mm", "cpu", op_name="int_mm")

class CPUInt8MMTemplateConfigHeuristic(INT8MMTemplateConfigMixin, CPUConfigHeuristic):

    



    def __init__(self) -> None:

        super().__init__()

                                                    

        self.mm_configs = self.int8_mm_configs

                                                                               

                                                             

                                                                                   

                       

        self.exhaustive_configs = self.int8_mm_configs





@register_template_heuristic("mm_plus_mm", "cpu")

class CPUMMPlusMMTemplateConfigHeuristic(

    MMPlusMMTemplateConfigMixin, CPUConfigHeuristic

):

    



    def __init__(self) -> None:

        super().__init__()

                                                       

        self.mm_configs = self.mm_plus_mm_configs

                                                                               

                                                             

                                                                                   

                       

        self.exhaustive_configs = self.mm_plus_mm_configs





                               





@register_template_heuristic("mm", "xpu")

@register_template_heuristic("bmm", "xpu")

class XPUMMTemplateConfigHeuristic(MMTemplateConfigMixin, XPUConfigHeuristic):

    





@register_template_heuristic("mm", "xpu", op_name="scaled_mm")

class XPUScaledMMTemplateConfigHeuristic(ScaledMMConfigMixin, XPUConfigHeuristic):

    



    def __init__(self) -> None:

        super().__init__()

                                                      

        self.mm_configs = self.scaled_mm_configs

                                                                               

                                                             

                                                                                   

                       

        self.exhaustive_configs = self.scaled_mm_configs





@register_template_heuristic("mm", "xpu", op_name="int_mm")

class XPUInt8MMTemplateConfigHeuristic(INT8MMTemplateConfigMixin, XPUConfigHeuristic):

    



    def __init__(self) -> None:

        super().__init__()

                                                    

        self.mm_configs = self.int8_mm_configs

                                                                               

                                                             

                                                                                   

                       

        self.exhaustive_configs = self.int8_mm_configs





@register_template_heuristic("mm_plus_mm", "xpu")

class XPUMMPlusMMTemplateConfigHeuristic(

    MMPlusMMTemplateConfigMixin, XPUConfigHeuristic

):

    



    def __init__(self) -> None:

        super().__init__()

                                                       

        self.mm_configs = self.mm_plus_mm_configs

                                                                               

                                                             

                                                                                   

                       

        self.exhaustive_configs = self.mm_plus_mm_configs





                                





@register_template_heuristic("mm", "mtia")

@register_template_heuristic("bmm", "mtia")

class MTIAMMTemplateConfigHeuristic(MMTemplateConfigMixin, MTIAConfigHeuristic):

    





@register_template_heuristic("mm", "mtia", op_name="scaled_mm")

class MTIAScaledMMTemplateConfigHeuristic(ScaledMMConfigMixin, MTIAConfigHeuristic):

    



    def __init__(self) -> None:

        super().__init__()

                                                      

        self.mm_configs = self.scaled_mm_configs

                                                                               

                                                             

                                                                                   

                       

        self.exhaustive_configs = self.scaled_mm_configs





@register_template_heuristic("mm", "mtia", op_name="int_mm")

class MTIAInt8MMTemplateConfigHeuristic(INT8MMTemplateConfigMixin, MTIAConfigHeuristic):

    



    def __init__(self) -> None:

        super().__init__()

                                                    

        self.mm_configs = self.int8_mm_configs

                                                                               

                                                             

                                                                                   

                       

        self.exhaustive_configs = self.int8_mm_configs





@register_template_heuristic("mm_plus_mm", "mtia")

class MTIAMMPlusMMTemplateConfigHeuristic(

    MMPlusMMTemplateConfigMixin, MTIAConfigHeuristic

):

    



    def __init__(self) -> None:

        super().__init__()

                                                       

        self.mm_configs = self.mm_plus_mm_configs

                                                                               

                                                             

                                                                                   

                       

        self.exhaustive_configs = self.mm_plus_mm_configs

