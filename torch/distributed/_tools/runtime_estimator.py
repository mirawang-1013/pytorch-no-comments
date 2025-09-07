                               

import math

import os

from collections import defaultdict

from typing import Any, Callable

from typing_extensions import Self



import torch

import torch.utils._pytree as pytree

from torch._guards import active_fake_mode

from torch._inductor.utils import get_device_tflops, get_gpu_dram_gbps

from torch._subclasses.fake_tensor import FakeTensorMode

from torch.distributed._tools.mod_tracker import ModTracker

from torch.utils._mode_utils import no_dispatch

from torch.utils._python_dispatch import TorchDispatchMode

from torch.utils.flop_counter import flop_registry





aten = torch.ops.aten



                                

                                                                                                                         

_PYTORCH_MIN_ALLOCATE = (

    2**9 if int(os.environ.get("PYTORCH_NO_CUDA_MEMORY_CACHING", 0)) == 0 else 1

)



                                                

_VIEW_OPS = {

    aten.lift_fresh,

    aten.t,

    aten.transpose,

    aten.view,

    aten.detach,

    aten._unsafe_view,

    aten.split,

    aten.adjoint,

    aten.as_strided,

    aten.diagonal,

    aten.expand,

    aten.expand_as,

    aten.movedim,

    aten.permute,

    aten.select,

    aten.squeeze,

    aten.mT,

    aten.mH,

    aten.real,

    aten.imag,

    aten.view_as,

    aten.unflatten,

    aten.unfold,

    aten.unbind,

    aten.unsqueeze,

    aten.vsplit,

    aten.hsplit,

    aten.split_with_sizes,

    aten.swapaxes,

    aten.swapdims,

    aten.chunk,

}

                                              

_CREATE_OPS = {

    aten.randint,

    aten.randn,

    aten.rand,

    aten.randn_like,

    aten.rand_like,

    aten.randint_like,

    aten.arange,

    aten.ones_like,

    aten.zeros_like,

}



_IGNORE_OPS = _VIEW_OPS | _CREATE_OPS



__all__ = ["RuntimeEstimator"]





class RuntimeEstimator(TorchDispatchMode):

    



    _float_types: set[torch.dtype] = {

        torch.float16,

        torch.bfloat16,

        torch.float32,

        torch.float64,

    }

    _no_fallback_kernel: set[torch._ops._OpNamespace] = set()

    fake_mode: FakeTensorMode



    def __init__(self) -> None:

        super().__init__()

        self._estimate: Callable

        self._estimate_mode_type: str

        self._mod_tracker = ModTracker()

        self.mod_runtimes: dict[str, dict[str, float]] = defaultdict(

            lambda: defaultdict(lambda: 0.0)

        )

        self.mod_fw_pre_order: list[str] = []

        self.mod_bw_pre_order: list[str] = []

        self.mod_fw_post_order: list[str] = []

        self.mod_bw_post_order: list[str] = []

        self.total_runtime: float = 0.0



                                                                                                                                                                

                              

    @classmethod

    def _maybe_run_and_benchmark_fallback_kernel(                                

        cls,

        func,

        args,

        kwargs,

        orig_not_implemented_exception,

    ):

        

                                                        

                                                                    

                                                           

        if torch.Tag.inplace_view in func.tags:                              

            raise orig_not_implemented_exception



        inp_impls = {}

        flat_args, args_spec = pytree.tree_flatten((args, kwargs))

                                                                            

                                             

        with no_dispatch():



            def to_real_tensor(e):                                

                if cls.fake_mode.is_our_fake(e):

                    if e.dtype in cls._float_types:

                        out = torch.rand_like(e, device=e.fake_device)

                    else:

                        out = torch.ones_like(e, device=e.fake_device)

                    if e.is_sparse:

                        out._coalesced_(e.is_coalesced())

                    inp_impls[id(out)] = e

                    return out

                return e



            flat_args = [to_real_tensor(a) for a in flat_args]

            args, kwargs = pytree.tree_unflatten(flat_args, args_spec)

            r = func(*args, **kwargs)

            warmup_iters, actual_iters = 2, 3

            for _ in range(warmup_iters):

                func(*args, **kwargs)

            start_event = torch.cuda.Event(enable_timing=True)

            end_event = torch.cuda.Event(enable_timing=True)

            start_event.record(torch.cuda.current_stream())

            for _ in range(actual_iters):

                func(*args, **kwargs)

            end_event.record(torch.cuda.current_stream())

            torch.cuda.synchronize()

            cuda_time = start_event.elapsed_time(end_event)

            mean_op_time = cuda_time / actual_iters



        storages = set()



        for e in flat_args:

            if isinstance(e, torch.Tensor):

                if not e.is_sparse:

                    storages.add(e._typed_storage()._cdata)



                                                    

                                                                               

                                                                           

                    



        def map_out(e):                                

            if id(e) not in inp_impls and (

                isinstance(e, torch.Tensor)

                and not e.is_sparse

                and e._typed_storage()._cdata in storages

            ):

                raise orig_not_implemented_exception



            if isinstance(e, torch.Tensor):

                if id(e) in inp_impls:

                    return inp_impls[id(e)]

                else:

                    return cls.fake_mode.fake_tensor_converter.from_real_tensor(

                        cls.fake_mode, e

                    )

            else:

                return e



        return (pytree.tree_map(map_out, r), mean_op_time)



    @classmethod

    def _benchmark_estimate(cls, func, args, kwargs) -> tuple[Any, float]:                                

        

        assert isinstance(cls.fake_mode, FakeTensorMode), (

            "Initialize/Assign FakeTensorMode before using this function"

        )

        mean_op_time = 0.0

        if func._overloadpacket not in _VIEW_OPS:

            try:

                res, mean_op_time = cls._maybe_run_and_benchmark_fallback_kernel(

                    func,

                    args,

                    kwargs,

                    NotImplementedError,

                )

                return (res, mean_op_time)

            except NotImplementedError:

                cls._no_fallback_kernel.add(func._overloadpacket)

        res = func(*args, **kwargs or {})

        return (res, mean_op_time)



                                                                                                                                                           

    @classmethod

    def _roofline_estimate(cls, func, args, kwargs) -> tuple[Any, float]:                                

        

        assert torch.cuda.is_available(), (

            "Roofline estimation needs to access CUDA capabilities to make estimations"

        )



        def get_num_bytes(t: torch.Tensor) -> int:

            

            num_bytes = t.untyped_storage().nbytes()

            mem_consumed = (

                math.ceil(num_bytes / _PYTORCH_MIN_ALLOCATE) * _PYTORCH_MIN_ALLOCATE

            )

            return mem_consumed



        def get_compute_time(func_packet, args, kwargs, out, out_dtypes) -> float:                                

            

            if func_packet in flop_registry:

                assert len(out_dtypes) == 1, (

                    f"Only support single out dtype got {out_dtypes} for {func_packet}"

                )

                dtype = out_dtypes.pop()

                                                                                            

                peak_gpu_flops = get_device_tflops(dtype) * 1e15

                                                                        

                factor = 0.75

                peak_empirical_flops = factor * peak_gpu_flops

                flop_count_func = flop_registry[func_packet]

                                                                                      

                flop_count = flop_count_func(*args, **kwargs, out_val=out) / 2

                                                                    

                compute_time = (flop_count / peak_empirical_flops) * 1e9

                return compute_time

            return 0.0



        def get_transfer_time(flat_args_kwargs, flat_outs) -> float:                                

            

            gpu_memory_bandwidth = get_gpu_dram_gbps()

            read_bytes = sum(

                get_num_bytes(t)

                for t in flat_args_kwargs

                if isinstance(t, torch.Tensor)

            )

            write_bytes = sum(

                get_num_bytes(t) for t in flat_outs if isinstance(t, torch.Tensor)

            )

            counted_bytes = read_bytes + write_bytes

                                                                                        

            transfer_time = counted_bytes / gpu_memory_bandwidth

            return transfer_time



                                         



                                                                                      

                                                                                         



                    

                                                         

                                                                                   

                                                                 

                                                    

                                                                         



                            

                                                                    

                                                                             

                                                                                            

                                                                                              

                                                                                         



                              

                                        

                                           

                                                                



        kwargs = kwargs if kwargs else {}

        out = func(*args, **kwargs)

        op_time = 0.0

        func_packet = func._overloadpacket

        if func_packet not in _IGNORE_OPS:

            flat_args_kwargs, args_spec = pytree.tree_flatten((args, kwargs))

            flat_outs, out_spec = pytree.tree_flatten(out)

            transfer_time = get_transfer_time(flat_args_kwargs, flat_outs)



            out_dtypes = {

                t.dtype

                for t in flat_outs

                if isinstance(t, torch.Tensor) and t.dtype in cls._float_types

            }



            args, kwargs = pytree.tree_unflatten(flat_args_kwargs, args_spec)

            out = pytree.tree_unflatten(flat_outs, out_spec)



            compute_time = get_compute_time(func_packet, args, kwargs, out, out_dtypes)

                                                                           

                                                                  

            op_time = max(transfer_time, compute_time) / 1e6



        return (out, op_time)



    def display_modulewise_stats(self, depth: int = 2) -> None:

        

        print("Pre-Forward Execution Order: ")

        for mod_fqn in self.mod_fw_pre_order:

            mod_depth = mod_fqn.count(".") + 1

            if mod_depth > depth:

                continue

            print(mod_fqn)

        print("Pre-Backward Execution Order: ")

        for mod_fqn in self.mod_bw_pre_order:

            mod_depth = mod_fqn.count(".") + 1

            if mod_depth > depth:

                continue

            print(mod_fqn)

        for mod_fqn, runtimes in self.mod_runtimes.items():

            mod_depth = mod_fqn.count(".") + 1

            if mod_depth > depth:

                continue

            print(

                f"{mod_fqn} fw: {runtimes.get('fw', 0.0):.3f}ms bw: {runtimes.get('bw', 0.0):.3f}ms"

            )



    def __torch_dispatch__(self, func, types, args=..., kwargs=None):                                

                                                                                     

                                                                                

        res, op_time = self._estimate(func, args, kwargs)

        for par in self._mod_tracker.parents:

            if self._mod_tracker.is_bw:

                self.mod_runtimes[par]["bw"] += op_time

            else:

                self.mod_runtimes[par]["fw"] += op_time

        self.total_runtime += op_time

        return res



    def __call__(self, estimate_mode_type: str) -> Self:

        

        if estimate_mode_type == "operator-level-benchmark":

            self._estimate = RuntimeEstimator._benchmark_estimate

        elif estimate_mode_type == "operator-level-cost-model":

            self._estimate = RuntimeEstimator._roofline_estimate

        else:

            raise NotImplementedError(

                f"estimate_mode_type {estimate_mode_type} not supported"

            )

        self._estimate_mode_type = estimate_mode_type

        return self



    def __enter__(self) -> Self:

        fake_mode = active_fake_mode()

        assert isinstance(fake_mode, FakeTensorMode), (

            "No FakeTensorMode found, designed to used under FakeTensorMode"

        )

        RuntimeEstimator.fake_mode = fake_mode

        self.total_runtime = 0.0

        self.mod_runtimes = defaultdict(lambda: defaultdict(lambda: 0.0))

        self.mod_fw_pre_order.clear()

        self.mod_bw_pre_order.clear()

        self.mod_fw_post_order.clear()

        self.mod_bw_post_order.clear()

        self._mod_tracker.register_user_hooks(

            pre_fw_hook=lambda mod, inp: self.mod_fw_pre_order.append(

                self._mod_tracker.get_known_fqn(mod)

            ),

            pre_bw_hook=lambda mod, g_out: self.mod_bw_pre_order.append(

                self._mod_tracker.get_known_fqn(mod)

            ),

            post_fw_hook=lambda mod, inp, out: self.mod_fw_post_order.append(

                self._mod_tracker.get_known_fqn(mod)

            ),

            post_bw_hook=lambda mod, g_inp: self.mod_bw_post_order.append(

                self._mod_tracker.get_known_fqn(mod)

            ),

        )

        self._mod_tracker.__enter__()

        super().__enter__()

        return self



    def __exit__(self, *args: Any) -> None:

        print(

            f"Estimated ({self._estimate_mode_type})"

            f"total_time: {self.total_runtime:.3f} ms"

        )

        if len(self._no_fallback_kernel) > 0:

            print("no_fallback_kernel: ", list(self._no_fallback_kernel))

        super().__exit__(*args)

        self._mod_tracker.clear_user_hooks()

        self._mod_tracker.__exit__()

