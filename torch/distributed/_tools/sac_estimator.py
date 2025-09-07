import math

import os

import sys

from collections import OrderedDict

from dataclasses import astuple, dataclass

from typing import Any, NamedTuple, Optional

from typing_extensions import Self



import torch

from torch import nan, nn, UntypedStorage

from torch._guards import active_fake_mode

from torch._subclasses.fake_tensor import FakeTensorMode

from torch.distributed._tools.common_utils import get_untyped_storages

from torch.distributed._tools.mod_tracker import ModTracker

from torch.distributed._tools.runtime_estimator import RuntimeEstimator

from torch.testing._internal.composite_compliance import (

    is_inplace,

    is_inplace_view_fn,

    is_view_fn,

)

from torch.utils._python_dispatch import TorchDispatchMode

from torch.utils._pytree import tree_flatten

from torch.utils.checkpoint import SAC_IGNORED_OPS





__all__ = ["SACEstimator", "SACStats", "MSPS", "SACTradeOffStats", "SACGreedyOrderMeta"]

aten = torch.ops.aten



_ADDITIONAL_IGNORED_OPS = {

    aten.lift_fresh.default,                              

    torch.ops.profiler._record_function_exit._RecordFunction,                              

    aten.clone.default,                                                               

}

OPS_TO_ALWAYS_SKIP = SAC_IGNORED_OPS | _ADDITIONAL_IGNORED_OPS

                                

                                                                                                                         

_PYTORCH_MIN_ALLOCATE = (

    2**9 if int(os.environ.get("PYTORCH_NO_CUDA_MEMORY_CACHING", 0)) == 0 else 1

)





def _display_stats_tabular(headers: list[str], table_data: list[list[Any]]) -> None:

    try:

        from tabulate import tabulate

    except ImportError as err:

        raise ImportError("Please install tabulate.") from err



                                     

    print(tabulate(table_data, headers=headers, tablefmt="rst"))





           

                                                                                   

@dataclass

class _SACMetadata:

    



    func: Any

    time_taken: float

    memory_used: float

    curr_idx: int

    output_ids: tuple[int, ...]

    inplace_info: tuple[int, ...]

    is_view_like: bool

    is_rand_op: bool





@dataclass

class _SACModMetadata:

    



    start_idx: int

    force_store_random: bool

    sac_metadata: list[_SACMetadata]





@dataclass

class SACStats:

    



    func_names: list[str]

    runtimes: list[float]

    memory: list[int]

    view_like_ops: list[int]

    rand_ops: list[int]

    saved_autograd_ops: list[int]

    inplace_ops: list[tuple[int, int]]

    force_store_random: bool





class MSPS(NamedTuple):

    



    func_names: set[str]

    op_idx: int

    memory: int

    runtime: float

    msps: float





@dataclass

class SACTradeOffStats:

    



    n_segments: int

    slopes: list[float]

    intercepts: list[float]

    fit_breaks: list[float]

    tradeoff_curve: OrderedDict[float, float]

    sac_memory: int

    sac_runtime: float





@dataclass

class SACGreedyOrderMeta:

    



    recomputed_ops: set[int]

    stored_ops: set[int]

    inplace_op_groups: dict[int, set[int]]

    random_ops_group: dict[int, set[int]]

    msps_meta: list[MSPS]





class SACEstimator(TorchDispatchMode):

    



    def __init__(self) -> None:

        self.sac_mod_stats: dict[str, SACStats] = {}

        self.sac_mod_tradeoff_stats: dict[str, SACTradeOffStats] = {}

        self.sac_mod_greedy_order_meta: dict[str, SACGreedyOrderMeta] = {}

        self._mod_tracker = ModTracker()

        self._sac_metadata: list[_SACMetadata] = []

        self._sac_mod_metadata: dict[str, _SACModMetadata] = {}

        self._leaf_modules: set[str] = set()

        self._saved_tensor_hook_ctx = torch.autograd.graph.saved_tensors_hooks(

            self._pack_hook, lambda x: x

        )

        self._saved_tensor_ids: set[int] = set()

        self._estimate_runtime = RuntimeEstimator._roofline_estimate



    def _pack_hook(self, x: torch.Tensor) -> torch.Tensor:

                                                                  

                                                                                 

                                                                           

        untyped_storages = get_untyped_storages(x)

        storage_ids = (hash(st) for st in untyped_storages)

        self._saved_tensor_ids.update(storage_ids)

        return x



    def _pre_fw_hook(self, mod: nn.Module, inputs: Any) -> None:

                                                              

                                                                            

                                                                       

        mod_fqn = self._mod_tracker.get_known_fqn(mod)

        assert mod_fqn is not None

        num_children = sum(1 for _ in mod.children())

        if num_children > 0:

            force_store_random = self._get_force_store_random(inputs)

            self._sac_mod_metadata[mod_fqn] = _SACModMetadata(

                start_idx=len(self._sac_metadata),

                force_store_random=force_store_random,

                sac_metadata=[],

            )

        else:

            self._leaf_modules.add(mod_fqn)



    def _post_fw_hook(self, mod: nn.Module, inputs: Any, outputs: Any) -> None:

                                                                        

                                            

                                                                                   

                                                                       

        mod_fqn = self._mod_tracker.get_known_fqn(mod)

        assert mod_fqn is not None

        if mod_fqn in self._leaf_modules:

            return

        else:

            self.sac_mod_stats[mod_fqn] = self._get_sac_stats(

                data=self._sac_mod_metadata[mod_fqn].sac_metadata,

                force_store_random=self._sac_mod_metadata[mod_fqn].force_store_random,

            )

            self.sac_mod_greedy_order_meta[mod_fqn] = self._get_greedy_order_meta(

                self.sac_mod_stats[mod_fqn]

            )



    def _get_force_store_random(self, inputs: Any) -> bool:

        flat_inputs, _ = tree_flatten(inputs)

        return all(not isinstance(x, torch.Tensor) for x in flat_inputs)



    def _get_sac_stats(

        self, data: list[_SACMetadata], force_store_random: bool

    ) -> SACStats:

                                                                                                             

                                                                           

        filtered_data = [x for x in data if x.func not in OPS_TO_ALWAYS_SKIP]



        (

            ops,

            runtimes_,

            memory_,

            new_ids,

            output_ids,

            inplace_ops_,

            view_like_ops_,

            rand_ops_,

        ) = zip(*[astuple(x) for x in filtered_data], strict=True)



                                             

        runtimes = list(runtimes_)

        memory = list(memory_)

        func_names = [op._overloadpacket.__name__ for op in ops]

        view_like_ops = [i for i, x in enumerate(view_like_ops_) if x]

        rand_ops = [i for i, x in enumerate(rand_ops_) if x]

        saved_autograd_ops = [

            i

            for i, out_ids in enumerate(output_ids)

            if set(out_ids).issubset(self._saved_tensor_ids)

        ]



                                                                            

                                                                                   

                                                                    

        try:

            inplace_ops = [tuple(map(new_ids.index, x)) for x in inplace_ops_ if x]

        except ValueError as err:

            raise ValueError(

                f"The remapping of inplace ops failed since one of the inplace op parents"

                f" must have been present in {OPS_TO_ALWAYS_SKIP}"

            ) from err



                                                                                

                                                                          

                                                                             

                                                 

                                                                                             

                                                                            

        last_op = len(ops) - 1

        skip_ops_ = set(view_like_ops) | set({x[0] for x in inplace_ops})

        reversed_skip_ops = sorted(skip_ops_, reverse=True)

        for op in reversed_skip_ops:

            if op == last_op:

                last_op -= 1



        memory[last_op] = 0



                                                                                          

        return SACStats(

            func_names=func_names,

            runtimes=runtimes,

            memory=memory,

            view_like_ops=view_like_ops,

            rand_ops=rand_ops,

            saved_autograd_ops=saved_autograd_ops,

            inplace_ops=inplace_ops,                          

            force_store_random=force_store_random,

        )



    def _get_inplace_metadata(

        self, func: Any, out_storages: set[UntypedStorage]

    ) -> tuple[int, tuple[int, ...], dict[str, tuple[int, ...]]]:

                                                                  

        curr_idx = len(self._sac_metadata)

                                                            

        active_mod_fqns: set[str] = {

            par for par in self._mod_tracker.parents if par not in self._leaf_modules

        }

                                                                                              

        output_ids = tuple(hash(st) for st in out_storages)

                                                   

        if not is_inplace(func):

            return curr_idx, output_ids, dict.fromkeys(active_mod_fqns, ())



        op_idx = curr_idx

                                                                                          

        mod_op_parent_idxs: dict[str, int] = dict.fromkeys(active_mod_fqns, -1)

        for i, d in enumerate(self._sac_metadata):

                                                                                        

                                                           

            past_output_ids = d.output_ids

            if set(output_ids).issubset(set(past_output_ids)):

                for mod_fqn, op_parent_idx in mod_op_parent_idxs.items():

                    if op_parent_idx == -1:

                        if acm_stats := self._sac_mod_metadata.get(mod_fqn, None):

                            if i >= acm_stats.start_idx:

                                mod_op_parent_idxs[mod_fqn] = i

                        else:

                            assert mod_fqn == "Global"

                            mod_op_parent_idxs[mod_fqn] = i

                                                                                            

                                                                

        for mod_fqn, op_parent_idx in mod_op_parent_idxs.items():

            if op_parent_idx < 0:

                mod_op_parent_idxs[mod_fqn] = op_idx

        mod_inplace_info = {

            mod_fqn: (op_idx, mod_op_parent_idxs[mod_fqn])

            for mod_fqn in active_mod_fqns

        }

        return curr_idx, output_ids, mod_inplace_info                              



    def __torch_dispatch__(                                

        self, func, types, args=..., kwargs=None

    ):

                                     

        out, op_time = self._estimate_runtime(func, args, kwargs)

        flat_outs, _ = tree_flatten(out)

        out_storages_cuda: set[UntypedStorage] = set()

        out_storages_cpu: set[UntypedStorage] = set()

        cuda_devices: set[torch.device] = set()

        for o in flat_outs:

            if isinstance(o, torch.Tensor):

                if o.device.type == "cuda":

                    out_storages_cuda.update(get_untyped_storages(o))

                    cuda_devices.add(o.device)

                else:

                    out_storages_cpu.update(get_untyped_storages(o))



                                                  

        assert len(cuda_devices) <= 1, (

            f"{func.__name__}'s output has more than 1 CUDA devices {cuda_devices}"

        )



                                              

        nbytes_cuda = sum(

            math.ceil(st.nbytes() / _PYTORCH_MIN_ALLOCATE) * _PYTORCH_MIN_ALLOCATE

            for st in out_storages_cuda

        )

        nbytes_cpu = sum(st.nbytes() for st in out_storages_cpu)

        nbytes = nbytes_cuda + nbytes_cpu

                                                                                            

        out_storages = out_storages_cuda | out_storages_cpu

        curr_idx, output_ids, mod_inplace_info = self._get_inplace_metadata(

            func, out_storages

        )

                                                                            

        is_view_like = is_view_fn(func) or is_inplace_view_fn(func)

        is_rand_op = torch.Tag.nondeterministic_seeded in func.tags

        if is_view_like:

            nbytes = 0

                                                                     

                                  

        if func.overloadpacket.__name__ == "_scaled_dot_product_flash_attention":

            is_rand_op = kwargs.get("dropout_p", 0) != 0

                                                                   

        for mod_fqn in self._mod_tracker.parents:

            if mod_fqn in self._leaf_modules:

                continue

            acm = _SACMetadata(

                func=func,

                time_taken=op_time,

                memory_used=nbytes,

                curr_idx=curr_idx,

                output_ids=output_ids,

                inplace_info=mod_inplace_info[mod_fqn],

                is_view_like=is_view_like,

                is_rand_op=is_rand_op,

            )

            if acm_stats := self._sac_mod_metadata.get(mod_fqn, None):

                acm_stats.sac_metadata.append(acm)

            else:

                assert mod_fqn == "Global", (

                    f"Module {mod_fqn} not found in AC Mod Stats"

                )

                self._sac_metadata.append(acm)



        return out



    def _get_greedy_order_meta(self, sac_stats: SACStats) -> SACGreedyOrderMeta:

                                                                                                         

                                                                                                                    

                                                                                   

                                                                                                                  

        inplace_op_groups: dict[int, set[int]] = {}

        inplace_op_to_group_head: dict[int, int] = dict(sac_stats.inplace_ops)



                                                                     

        for op_idx, group_head_idx in inplace_op_to_group_head.items():

            op_group = inplace_op_groups.setdefault(group_head_idx, {group_head_idx})

            op_group.add(op_idx)



                                                                                                                 

                                                                                                               

                                                                                                                     

                                                

        random_ops_group: dict[int, set[int]] = {}

        random_group_head_idx = min(sac_stats.rand_ops, default=-1)

        has_rand_ops = bool(sac_stats.rand_ops)

        if has_rand_ops:

            random_ops_group[random_group_head_idx] = set(sac_stats.rand_ops)



                                                               

                                                    

                                   

                                                                                                  

                                                                                                                

                                                                                                           

                                                                              

        stored_ops: set[int] = set()

        recomputed_ops: set[int] = set()

                 

        if has_rand_ops and sac_stats.force_store_random:

            stored_ops.add(random_group_head_idx)

                 

        recomputed_ops.update(set(sac_stats.view_like_ops))



        for group_head_idx, op_group in inplace_op_groups.items():

                      

            if group_head_idx in inplace_op_to_group_head:

                stored_ops.add(group_head_idx)

                      

            if (

                sac_stats.force_store_random & len(op_group & set(sac_stats.rand_ops))

                > 0

            ):

                stored_ops.add(group_head_idx)



                                                              

        recompute_candidates: set[int] = set()

                                                      

        if has_rand_ops and random_group_head_idx not in stored_ops:

            recompute_candidates.add(random_group_head_idx)

                                                            

        recompute_candidates.update(set(inplace_op_groups.keys()) - stored_ops)

                                                                                                 

        recompute_candidates.update(

            set(range(len(sac_stats.memory)))

            - recomputed_ops

            - stored_ops

            - set(inplace_op_to_group_head.keys())

            - set(sac_stats.rand_ops)

        )



                                                                                                            

        msps_meta: list[MSPS] = []

        for cand_idx in recompute_candidates:

            op_indices = {cand_idx}

            if cand_idx in inplace_op_groups:

                op_indices.update(inplace_op_groups[cand_idx])

            if has_rand_ops and cand_idx == random_group_head_idx:

                op_indices.update(sac_stats.rand_ops)



            mem = sum(sac_stats.memory[op_idx] for op_idx in op_indices)

            runtime = sum(sac_stats.runtimes[op_idx] for op_idx in op_indices)

            func_names = {sac_stats.func_names[op_idx] for op_idx in op_indices}

            msps = (mem / runtime) if runtime > 0 else sys.float_info.max

            msps_meta.append(MSPS(func_names, cand_idx, mem, runtime, msps))

                                                                        

        msps_meta.sort(key=lambda x: x.msps, reverse=True)

        return SACGreedyOrderMeta(

            recomputed_ops, stored_ops, inplace_op_groups, random_ops_group, msps_meta

        )



    def _get_sac_tradeoff_pwlf_stats(

        self,

        sac_stats: SACStats,

        greedy_order_meta: SACGreedyOrderMeta,

        n_segments: int = 2,

        save_tradeoff_graph: bool = False,

        filename: str = "ac_tradeoff",

    ) -> SACTradeOffStats:

        try:

            import numpy as np                                  

            import pwlf                                                  

        except ImportError as err:

            raise ImportError("Please install pwlf and numpy package.") from err



        stored_ops, recomputed_ops, inplace_op_groups, random_ops_group, msps_meta = (

            greedy_order_meta.stored_ops,

            greedy_order_meta.recomputed_ops,

            greedy_order_meta.inplace_op_groups,

            greedy_order_meta.random_ops_group,

            greedy_order_meta.msps_meta,

        )

                                                                                                              

        recomp_indices: set[int] = set()

        for r_idx in recomputed_ops:

            recomp_indices.add(r_idx)

            if r_idx in inplace_op_groups:

                recomp_indices.update(inplace_op_groups[r_idx])

            if r_idx in random_ops_group:

                recomp_indices.update(random_ops_group[r_idx])



        discarded_mem = sum(sac_stats.memory[op_idx] for op_idx in recomp_indices)

        recomp_runtime = sum(sac_stats.runtimes[op_idx] for op_idx in recomp_indices)

                                                                                 

        sac_runtime = sum(sac_stats.runtimes)

        sac_memory = sum(sac_stats.memory)

                                                                                           

                                                       

        delta = 1e-2

        tradeoff_curve = OrderedDict()

                                                                                              

        tradeoff_curve[(discarded_mem / sac_memory) + delta] = (

            recomp_runtime / sac_runtime

        )

                                                                                              

                                         

        for cand in msps_meta:

            discarded_mem += cand.memory

            recomp_runtime += cand.runtime

            tradeoff_curve[(discarded_mem / sac_memory) + delta] = (

                recomp_runtime / sac_runtime

            )

                                                                                        

        stored_indices: set[int] = set()

        for s_idx in stored_ops:

            stored_indices.add(s_idx)

            if s_idx in inplace_op_groups:

                stored_indices.update(inplace_op_groups[s_idx])

            if s_idx in random_ops_group:

                stored_indices.update(random_ops_group[s_idx])

        discarded_mem += sum(sac_stats.memory[op_idx] for op_idx in stored_indices)

        recomp_runtime += sum(sac_stats.runtimes[op_idx] for op_idx in stored_indices)

        tradeoff_curve[(discarded_mem / sac_memory) + delta] = (

            recomp_runtime / sac_runtime

        )

        x_ = list(tradeoff_curve.keys())

        y_ = list(tradeoff_curve.values())

                                                                                                     

                                                                    

        x = x_[: len(x_) - 1]

        y = y_[1:]

        tradeoff_pwlf = pwlf.PiecewiseLinFit(x, y)

                                                                                                          

        n_segments = max(min(len(x) - 2, n_segments), 1)

        tradeoff_pwlf.fit(n_segments=n_segments)



                               

        def save_prediction_graph(

            pwlf_: pwlf.PiecewiseLinFit, x: list[float], y: list[float], filename: str

        ) -> None:

            try:

                import matplotlib.pyplot as plt                                  

                import numpy as np                                  

            except ImportError as err:

                raise ImportError(

                    "Install matplotlib and numpy using pip: pip install matplotlib numpy"

                ) from err

                                               

            xHat = np.linspace(min(x), max(x), num=10000)

            yHat = pwlf_.predict(xHat)



                              

            plt.figure()

            plt.plot(x, y, "o", label="Shifted")

            plt.plot(xHat, yHat, "-", label="Predicted")

            plt.plot(x_, y_, "x", label="Original")

            plt.ylabel("Recomp time / Total recomp time")

            plt.xlabel("Memory discarded / Total memory")

            plt.legend()

            plt.title(f"{filename}")

            plt.suptitle(

                f"Total Memory = {sac_memory} B Total Runtime = {sac_runtime:.4f} ms",

                fontsize=10,

            )

            folder_name = "tradeoff_graphs"

            if not os.path.exists(folder_name):

                os.makedirs(folder_name)

                                          

            plt.savefig(os.path.join(folder_name, f"{filename}.png"))



        if save_tradeoff_graph:

            save_prediction_graph(tradeoff_pwlf, x, y, filename)

                                                                                                   

        slopes = tradeoff_pwlf.calc_slopes().tolist()

        assert isinstance(tradeoff_pwlf.intercepts, np.ndarray) and isinstance(

            tradeoff_pwlf.fit_breaks, np.ndarray

        )

        intercepts = tradeoff_pwlf.intercepts.tolist()

        fit_breaks = tradeoff_pwlf.fit_breaks.tolist()

        return SACTradeOffStats(

            n_segments=n_segments,

            slopes=slopes,

            intercepts=intercepts,                          

            fit_breaks=fit_breaks,                          

            tradeoff_curve=tradeoff_curve,

            sac_memory=sac_memory,

            sac_runtime=sac_runtime,

        )



    def display_sac_stats(

        self, sac_stats: SACStats, print_tabular: bool = False

    ) -> None:

        

        print(

            f"Total Memory: {sum(sac_stats.memory)} B Total Runtime: {sum(sac_stats.runtimes)} ms"

            f" Store Random: {sac_stats.force_store_random}"

        )

        table_data = []

        op_parent = dict(sac_stats.inplace_ops)

        for i, fn_name in enumerate(sac_stats.func_names):

            row = [

                str(i),

                fn_name,

                f"{sac_stats.runtimes[i]:.4f}",

                str(sac_stats.memory[i]),

                str(i in sac_stats.view_like_ops),

                str(i in sac_stats.rand_ops),

                str(i in sac_stats.saved_autograd_ops),

                str(op_parent.get(i, None)),

            ]

            table_data.append(row)

                        

        headers = [

            "Op Idx",

            "Op Name",

            "Runtimes(ms)",

            "Memory (B)",

            "View-like",

            "Random",

            "Saved Autograd",

            "In-place",

        ]

        if print_tabular:

            _display_stats_tabular(headers, table_data)

        else:

            max_widths = [0 for _ in range(len(headers))]

            table_data.insert(0, headers)

            for row in table_data:

                for i, elem in enumerate(row):

                    max_widths[i] = max(max_widths[i], len(elem))

            for row in table_data:

                print(

                    "\t".join(

                        [f"{elem:<{max_widths[i]}}" for i, elem in enumerate(row)]

                    )

                )



    def display_sac_tradeoff_stats(

        self,

        greedy_order_meta: SACGreedyOrderMeta,

        sac_stats: SACStats,

        print_tabular: bool = False,

    ) -> None:

        

        table_data = []

        total_memory, total_runtime = sum(sac_stats.memory), sum(sac_stats.runtimes)

        discarded_mem: int = 0

        recomp_runtime: float = 0.0



        def append_row(

            op_indices: set[int],

            func_names: set[str],

            msps: Optional[float] = None,

            stored: Optional[bool] = False,

            recomputed: Optional[bool] = False,

        ) -> None:

            row = [

                str(op_indices),

                str(func_names),

                f"{discarded_mem / total_memory:.4f}",

                str(discarded_mem),

                f"{recomp_runtime / total_runtime:.4f}",

                str(recomp_runtime),

                f"{msps:.2e}" if msps is not None else str(nan),

                str(stored),

                str(recomputed),

            ]

            table_data.append(row)



        stored_ops, recomputed_ops, inplace_op_groups, random_ops_group, msps_meta = (

            greedy_order_meta.stored_ops,

            greedy_order_meta.recomputed_ops,

            greedy_order_meta.inplace_op_groups,

            greedy_order_meta.random_ops_group,

            greedy_order_meta.msps_meta,

        )



        for op_idx in recomputed_ops:

            op_indices: set[int] = {op_idx}

            if op_idx in inplace_op_groups:

                op_indices.update(inplace_op_groups[op_idx])

            if op_idx in random_ops_group:

                op_indices.update(random_ops_group[op_idx])

            discarded_mem += sum(sac_stats.memory[i] for i in op_indices)

            recomp_runtime += sum(sac_stats.runtimes[i] for i in op_indices)

            func_names = {sac_stats.func_names[i] for i in op_indices}

            append_row(op_indices, func_names, recomputed=True)



        for cand in msps_meta:

            discarded_mem += cand.memory

            recomp_runtime += cand.runtime

            op_indices = {cand.op_idx}

            if cand.op_idx in inplace_op_groups:

                op_indices.update(inplace_op_groups[cand.op_idx])

            if cand.op_idx in random_ops_group:

                op_indices.update(random_ops_group[cand.op_idx])

            append_row(op_indices, cand.func_names, msps=cand.msps)



        for op_idx in stored_ops:

            op_indices = {op_idx}

            if op_idx in inplace_op_groups:

                op_indices.update(inplace_op_groups[op_idx])

            if op_idx in random_ops_group:

                op_indices.update(random_ops_group[op_idx])

            discarded_mem += sum(sac_stats.memory[i] for i in op_indices)

            recomp_runtime += sum(sac_stats.runtimes[i] for i in op_indices)

            func_names = {sac_stats.func_names[i] for i in op_indices}

            append_row(op_indices, func_names, stored=True)



        headers = [

            "Op Id(s)",

            "Op Name(s)",

            "Discarded Mem (%)",

            "Discarded Mem (B)",

            "Recomp time (%)",

            "Recomp time (ms)",

            "MSPS",

            "Always Stored",

            "Always Recomputed",

        ]

        if print_tabular:

            _display_stats_tabular(headers, table_data)

        else:

            max_widths = [0 for _ in range(len(headers))]

            table_data.insert(0, headers)

            for row in table_data:

                for i, elem in enumerate(row):

                    max_widths[i] = max(max_widths[i], len(elem))

            for row in table_data:

                print(

                    "\t".join(

                        [f"{elem:<{max_widths[i]}}" for i, elem in enumerate(row)]

                    )

                )



    def pwlf_sac_tradeoff_curve(

        self,

        n_segments: int = 2,

        save_tradeoff_graphs: bool = False,

    ) -> None:

        

        for mod_fqn, sac_stats in self.sac_mod_stats.items():

            self.sac_mod_tradeoff_stats[mod_fqn] = self._get_sac_tradeoff_pwlf_stats(

                sac_stats=sac_stats,

                greedy_order_meta=self.sac_mod_greedy_order_meta[mod_fqn],

                n_segments=n_segments,

                save_tradeoff_graph=save_tradeoff_graphs,

                filename=mod_fqn,

            )



    def display_modulewise_sac_stats(

        self, depth: int = 2, print_tabular: bool = False

    ) -> None:

        

        for mod_fqn, sac_stats in self.sac_mod_stats.items():

            mod_depth = mod_fqn.count(".") + 1

            if mod_depth > depth:

                continue

            print(f"Module: {mod_fqn}")

            self.display_sac_stats(sac_stats, print_tabular)

            print(f"AC Trade-off for Module: {mod_fqn} MSPS = Memory/Runtime")

            self.display_sac_tradeoff_stats(

                self.sac_mod_greedy_order_meta[mod_fqn], sac_stats, print_tabular

            )



    def __call__(self, estimate_mode_type: str) -> Self:

        

        if estimate_mode_type == "operator-level-benchmark":

            self._estimate_runtime = RuntimeEstimator._benchmark_estimate

        elif estimate_mode_type == "operator-level-cost-model":

            self._estimate_runtime = RuntimeEstimator._roofline_estimate

        else:

            raise NotImplementedError(

                f"estimate_mode_type {estimate_mode_type} not supported"

            )

        return self



    def __enter__(self) -> Self:                                

        fake_mode = active_fake_mode()

        assert isinstance(fake_mode, FakeTensorMode), (

            "SAC Estimator should be called in FakeTensorMode"

        )

        RuntimeEstimator.fake_mode = fake_mode

        self._mod_tracker.register_user_hooks(

            pre_fw_hook=self._pre_fw_hook,

            post_fw_hook=self._post_fw_hook,

        )

        self._mod_tracker.__enter__()

        self._saved_tensor_hook_ctx.__enter__()

        return super().__enter__()



    def __exit__(self, *args: Any) -> None:                                

        self._saved_tensor_hook_ctx.__exit__()

        self._mod_tracker.__exit__(*args)

        super().__exit__(*args)

