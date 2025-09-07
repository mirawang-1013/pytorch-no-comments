from __future__ import annotations



import collections

import dataclasses

import heapq

import logging

from typing import Callable, Optional, TYPE_CHECKING, TypedDict, Union



from torch._environment import is_fbcode

from torch._utils_internal import signpost_event

from torch.utils._ordered_set import OrderedSet



from .ir import MultiOutputLayout, NoneLayout

from .utils import get_dtype_size

from .virtualized import V





if TYPE_CHECKING:

    from .dependencies import Dep

    from .scheduler import BaseSchedulerNode, SchedulerBuffer





torch_log = logging.getLogger(__name__)





@dataclasses.dataclass

class PeakMemoryResult:

    order: list[BaseSchedulerNode]

    peak_memory: int

    method: str





@dataclasses.dataclass

class MemoryPlanningInfoForBuffer:

    size_alloc: int = 0

    size_free: int = 0

    succ_nodes: OrderedSet[BaseSchedulerNode] = dataclasses.field(

        default_factory=OrderedSet

    )





@dataclasses.dataclass

class MemoryPlanningInfoForNode:

    index: int = 0

    size: int = 0

    pred_buffers: OrderedSet[Union[SchedulerBuffer, FreeableInputBuffer]] = (

        dataclasses.field(default_factory=OrderedSet)

    )

    pred_nodes: OrderedSet[BaseSchedulerNode] = dataclasses.field(

        default_factory=OrderedSet

    )

    succ_nodes: OrderedSet[BaseSchedulerNode] = dataclasses.field(

        default_factory=OrderedSet

    )





@dataclasses.dataclass

class FreeableInputBuffer:

    name: str

    mpi_buffer: MemoryPlanningInfoForBuffer = dataclasses.field(

        default_factory=MemoryPlanningInfoForBuffer

    )



    def get_name(self) -> str:

        return self.name



    def __hash__(self) -> int:

        return hash(self.name)





def get_freeable_input_buf(

    nodes: list[BaseSchedulerNode],

    graph_inputs: OrderedSet[str],

) -> dict[str, FreeableInputBuffer]:

    



    def _dep_size_hint(dep: Dep) -> int:

        return V.graph.get_dep_size_hint(dep)



                                                                 

                                                                             

    dep_name_to_succ_nodes: dict[str, OrderedSet[BaseSchedulerNode]] = (

        collections.defaultdict(OrderedSet)

    )

    dep_name_to_size: dict[str, int] = dict()



    for node in nodes:

        for dep in node.read_writes.reads:

            if dep.name in graph_inputs:

                dep_name = dep.name

                                                                          

                                                    

                if V.graph.name:

                    dep_name = dep_name.removeprefix(V.graph.name + "_")

                if not dep_name.startswith(

                    ("primals_", "arg", "fwd_rng_state", "bwd_rng_state")

                ):

                    dep_name_to_succ_nodes[dep.name].add(node)

                    dep_name_to_size[dep.name] = _dep_size_hint(dep)



                                                                                

    name_to_freeable_input_buf: dict[str, FreeableInputBuffer] = dict()

    for dep_name, succ_nodes in dep_name_to_succ_nodes.items():

        name_to_freeable_input_buf[dep_name] = FreeableInputBuffer(

            dep_name,

            MemoryPlanningInfoForBuffer(

                size_free=dep_name_to_size[dep_name], succ_nodes=succ_nodes

            ),

        )

    return name_to_freeable_input_buf





def compute_size_for_scheduler_buffer(

    name_to_buf: dict[str, SchedulerBuffer],

) -> dict[str, tuple[int, int]]:

    

    from .ir import MultiOutput

    from .scheduler import OutputNode



    sched_buf_to_size: dict[str, tuple[int, int]] = dict()



    def _compute_and_update_buf_size(

        sched_buf: SchedulerBuffer, user_of_MultiOutputLayout: bool = False

    ) -> int:

        if sched_buf.get_name() in V.graph.scheduler.mutation_real_name:

            sched_buf_to_size[sched_buf.get_name()] = (0, 0)

            return 0

        elif isinstance(sched_buf.node.layout, NoneLayout):

            sched_buf_to_size[sched_buf.get_name()] = (0, 0)

            return 0

        elif isinstance(sched_buf.node.layout, MultiOutputLayout):

            size_alloc = 0

            for user in sched_buf.users:

                if isinstance(user.node, OutputNode):

                    continue

                for buf in user.node.get_outputs():

                    if isinstance(buf.node, MultiOutput):

                        size_alloc += _compute_and_update_buf_size(buf, True)

            sched_buf_to_size[sched_buf.get_name()] = (

                0 if user_of_MultiOutputLayout else size_alloc,

                0,

            )

            return size_alloc

        else:

            buf_size = V.graph.sizevars.size_hint(

                sched_buf.node.get_numel(), fallback=0

            ) * get_dtype_size(sched_buf.node.get_dtype())

            sched_buf_to_size[sched_buf.get_name()] = (

                0 if user_of_MultiOutputLayout else buf_size,

                buf_size,

            )

            return buf_size



    for sched_buf in name_to_buf.values():

                                                                                      

                                                       

        if sched_buf.get_name() not in sched_buf_to_size:

            _compute_and_update_buf_size(sched_buf)



    return sched_buf_to_size





def assign_memory_planning_info_for_scheduler_buffers(

    nodes: list[BaseSchedulerNode],

    name_to_buf: dict[str, SchedulerBuffer],

) -> None:

    

                      

    sched_buf_to_size = compute_size_for_scheduler_buffer(name_to_buf)



                                  

                                                                             

    dep_name_to_succ_nodes: dict[str, OrderedSet[BaseSchedulerNode]] = (

        collections.defaultdict(OrderedSet)

    )

    for node in nodes:

        for dep in node.unmet_dependencies:

            dep_name_to_succ_nodes[dep.name].add(node)



                                                                     

    for mutating_buf_name, real_buf_name in reversed(

        V.graph.scheduler.mutation_real_name.items()

    ):

        dep_name_to_succ_nodes[real_buf_name] |= dep_name_to_succ_nodes[

            mutating_buf_name

        ]



                                                                                 

                                                                                           

    for buf_name in name_to_buf.keys():

        name_to_buf[buf_name].mpi_buffer = MemoryPlanningInfoForBuffer(

            size_alloc=sched_buf_to_size[buf_name][0],

            size_free=sched_buf_to_size[buf_name][1],

            succ_nodes=dep_name_to_succ_nodes[buf_name],

        )





def assign_memory_planning_info_for_scheduler_nodes(

    nodes: list[BaseSchedulerNode],

    name_to_fused_node: dict[str, BaseSchedulerNode],

    name_to_buf: dict[str, SchedulerBuffer],

    name_to_freeable_input_buf: dict[str, FreeableInputBuffer],

) -> None:

    



    node_to_pred_nodes: dict[BaseSchedulerNode, OrderedSet[BaseSchedulerNode]] = (

        collections.defaultdict(OrderedSet)

    )

    node_to_succ_nodes: dict[BaseSchedulerNode, OrderedSet[BaseSchedulerNode]] = {}

    node_to_pred_buffers: dict[

        BaseSchedulerNode, OrderedSet[SchedulerBuffer | FreeableInputBuffer]

    ] = collections.defaultdict(OrderedSet)



                                                                

    for node in nodes:

        succ_nodes = OrderedSet(

            succ_node

            for buffer in node.get_outputs()

            for succ_node in buffer.mpi_buffer.succ_nodes

        )

        node_to_succ_nodes[node] = succ_nodes



                                                                 

        for succ_node in succ_nodes:

            node_to_pred_nodes[succ_node].add(node)



                                                                              

                                         

        for buffer in node.get_outputs():

            for succ_node in buffer.mpi_buffer.succ_nodes:

                node_to_pred_buffers[succ_node].add(buffer)



    for freeable_buffer in name_to_freeable_input_buf.values():

        for succ_node in freeable_buffer.mpi_buffer.succ_nodes:

            node_to_pred_buffers[succ_node].add(freeable_buffer)



                                                                                   

    for index, node in enumerate(nodes):

        size_alloc = sum(buffer.mpi_buffer.size_alloc for buffer in node.get_outputs())

        succ_nodes = node_to_succ_nodes[node]

        pred_nodes = node_to_pred_nodes[node]



                                                                            

        succ_nodes.discard(node)

        pred_nodes.discard(node)



        node.mpi_node = MemoryPlanningInfoForNode(

            index=index,

            size=size_alloc,

            pred_buffers=node_to_pred_buffers[node],

            pred_nodes=node_to_pred_nodes[node],

            succ_nodes=succ_nodes,

        )





                                                                 

@dataclasses.dataclass

class BufferInfo:

    buffer: Union[SchedulerBuffer, FreeableInputBuffer]

    size_alloc: int

    size_free: int

    start_step: int

    end_step: int





def compute_memory_timeline(

    nodes: list[BaseSchedulerNode],

    name_to_freeable_input_buf: dict[str, FreeableInputBuffer],

    graph_outputs: OrderedSet[str],

) -> tuple[

    list[BufferInfo],

    dict[BaseSchedulerNode, int],

    dict[Union[FreeableInputBuffer, SchedulerBuffer], BaseSchedulerNode],

]:

    



                                                                         

                             

    node_to_step: dict[BaseSchedulerNode, int] = {

        node: step for step, node in enumerate(nodes)

    }



                                                  

    buf_info_list: list[BufferInfo] = []

    buf_to_snode_last_use: dict[

        Union[FreeableInputBuffer, SchedulerBuffer], BaseSchedulerNode

    ] = {}



    def _get_end_step_and_snode(

        buf: Union[FreeableInputBuffer, SchedulerBuffer],

    ) -> tuple[int, Optional[BaseSchedulerNode]]:

        max_step: int = -1

        max_step_snode: Optional[BaseSchedulerNode] = None

        succ_nodes = buf.mpi_buffer.succ_nodes

        if succ_nodes:

            for succ_node in succ_nodes:

                step = node_to_step[succ_node]

                if step > max_step:

                    max_step = step

                    max_step_snode = succ_node

            assert max_step_snode is not None

        return max_step, max_step_snode



                                   

    for buf_name, input_buf in name_to_freeable_input_buf.items():

        end_step = -1

        if buf_name not in graph_outputs:

            end_step, end_step_snode = _get_end_step_and_snode(input_buf)

            assert end_step_snode is not None

            buf_to_snode_last_use[input_buf] = end_step_snode



        buf_info_list.append(

            BufferInfo(

                input_buf,

                input_buf.mpi_buffer.size_free,

                input_buf.mpi_buffer.size_free,

                0,

                end_step,

            )

        )



                              

    for step, node in enumerate(nodes):

        for sched_buf in node.get_outputs():

                                                                                             

                                                                                           

                                                                                          

            buf_name = sched_buf.get_name()

            end_step = -1

            if buf_name not in graph_outputs:

                end_step, end_step_snode = _get_end_step_and_snode(sched_buf)

                if end_step == -1:

                    end_step = step

                    buf_to_snode_last_use[sched_buf] = node

                else:

                    assert end_step_snode is not None

                    buf_to_snode_last_use[sched_buf] = end_step_snode



            buf_info_list.append(

                BufferInfo(

                    sched_buf,

                    sched_buf.mpi_buffer.size_alloc,

                    sched_buf.mpi_buffer.size_free,

                    step,

                    end_step,

                )

            )



    return buf_info_list, node_to_step, buf_to_snode_last_use





def estimate_peak_memory(

    nodes: list[BaseSchedulerNode],

    name_to_freeable_input_buf: dict[str, FreeableInputBuffer],

    graph_outputs: OrderedSet[str],

) -> tuple[int, list[int]]:

    



    buf_info_list, _, _ = compute_memory_timeline(

        nodes, name_to_freeable_input_buf, graph_outputs

    )



                                             

    memory = [0 for _ in range(len(nodes) + 1)]



                                                                

    for buf_info in buf_info_list:

        memory[buf_info.start_step] += buf_info.size_alloc

        memory[buf_info.end_step + 1] -= buf_info.size_free



                                                        

    max_memory = 0

    cur_memory = 0

    memories_at_nodes = []

    for t in range(len(nodes) + 1):

        cur_memory += memory[t]

        memories_at_nodes.append(cur_memory)

        max_memory = max(max_memory, cur_memory)



    return (max_memory, memories_at_nodes)





@dataclasses.dataclass

class SNodeMemory:

    size_alloc: int

    size_free: int





def estimate_peak_memory_allocfree(

    nodes: list[BaseSchedulerNode],

    name_to_freeable_input_buf: dict[str, FreeableInputBuffer],

    graph_outputs: OrderedSet[str],

) -> tuple[

    int,

    list[tuple[int, int]],

    dict[BaseSchedulerNode, SNodeMemory],

    dict[Union[FreeableInputBuffer, SchedulerBuffer], BaseSchedulerNode],

]:

    



    buf_info_list, _, buf_to_snode_last_use = compute_memory_timeline(

        nodes, name_to_freeable_input_buf, graph_outputs

    )



                                             

    step_idx_allocfree = [SNodeMemory(0, 0) for _ in range(len(nodes))]



                                                                

    for buf_info in buf_info_list:

        step_idx_allocfree[buf_info.start_step].size_alloc += buf_info.size_alloc

        if buf_info.end_step != -1:

            step_idx_allocfree[buf_info.end_step].size_free += buf_info.size_free



    snodes_allocfree = {}

    for i, node in enumerate(nodes):

        snodes_allocfree[node] = step_idx_allocfree[i]



    max_memory = 0

    cur_memory = 0

    snodes_curr_memory = []

    for t in range(len(nodes)):

        alloc = step_idx_allocfree[t].size_alloc

        free = step_idx_allocfree[t].size_free

        cur_memory += alloc

        post_alloc = cur_memory

        max_memory = max(max_memory, cur_memory)

        cur_memory -= free

        post_free = cur_memory

        snodes_curr_memory.append((post_alloc, post_free))



    return (

        max_memory,

        snodes_curr_memory,

        snodes_allocfree,

        buf_to_snode_last_use,

    )





def topological_sort_lpmf(

    nodes: list[BaseSchedulerNode],

    name_to_freeable_input_buf: dict[str, FreeableInputBuffer],

    name_to_buf: dict[str, SchedulerBuffer],

    graph_outputs: OrderedSet[str],

) -> list[BaseSchedulerNode]:

    



    class NodeInfo(TypedDict):

        indegree: int

        memory_to_free: int



    class BufferInfo(TypedDict):

        outdegree: int



    node_info: dict[BaseSchedulerNode, NodeInfo] = dict()

    buf_info: dict[Union[SchedulerBuffer, FreeableInputBuffer], BufferInfo] = dict()



                                                                      

                                                        

    nodes_to_schedule: OrderedSet[BaseSchedulerNode] = OrderedSet()

    for node in nodes:

        node_info[node] = {

            "indegree": len(node.mpi_node.pred_nodes),

            "memory_to_free": 0,

        }

        if node_info[node]["indegree"] == 0:

            nodes_to_schedule.add(node)



                                                                               

    for buf in list(name_to_buf.values()) + list(name_to_freeable_input_buf.values()):

        buf_info[buf] = {

            "outdegree": len(buf.mpi_buffer.succ_nodes)

            + (1 if buf.get_name() in graph_outputs else 0)

        }



                                   

    live_memory = sum(

        input_buf.mpi_buffer.size_free

        for input_buf in name_to_freeable_input_buf.values()

    )



                                                                             

                                                                

    output_memory = 0

    for buf_name in graph_outputs:

        if buf_name in name_to_buf:

            output_memory += name_to_buf[buf_name].mpi_buffer.size_free

        elif buf_name in name_to_freeable_input_buf:

            output_memory += name_to_freeable_input_buf[buf_name].mpi_buffer.size_free

    max_memory = max(live_memory, output_memory)



                                                                             

                                                                         

    for node in nodes:

                                                                    

        for buf in node.mpi_node.pred_buffers:

            if buf_info[buf]["outdegree"] == 1:

                node_info[node]["memory_to_free"] += buf.mpi_buffer.size_free

                                                                                   

        for buf in node.get_outputs():

            if buf_info[buf]["outdegree"] == 0:

                node_info[node]["memory_to_free"] += buf.mpi_buffer.size_free



                                  

    schedule: list[BaseSchedulerNode] = []

    num_iters: int = 0

    while num_iters < len(nodes) and nodes_to_schedule:

                                    

        selected_node = min(

            nodes_to_schedule,

            key=lambda node: (

                max(live_memory + node.mpi_node.size, max_memory),

                node.mpi_node.size - node_info[node]["memory_to_free"],

                node.mpi_node.index,

            ),

        )

        nodes_to_schedule.remove(selected_node)

        schedule.append(selected_node)

        num_iters += 1



                             

        live_memory += selected_node.mpi_node.size

        max_memory = max(max_memory, live_memory)

        live_memory -= node_info[selected_node]["memory_to_free"]



                                                      

        for succ_node in selected_node.mpi_node.succ_nodes:

            assert node_info[succ_node]["indegree"] > 0

            node_info[succ_node]["indegree"] -= 1

            if node_info[succ_node]["indegree"] == 0:

                nodes_to_schedule.add(succ_node)



                                  

        for buf in selected_node.mpi_node.pred_buffers:

            assert buf_info[buf]["outdegree"] > 0

            buf_info[buf]["outdegree"] -= 1

            if buf_info[buf]["outdegree"] == 1:

                for succ_node in buf.mpi_buffer.succ_nodes:

                    node_info[succ_node]["memory_to_free"] += buf.mpi_buffer.size_free



    if num_iters > len(nodes):

        raise RuntimeError("Failed to schedule, while loop ran too long for lpmf")



    return schedule





def topological_sort_bfs(nodes: list[BaseSchedulerNode]) -> list[BaseSchedulerNode]:

    



    class NodeInfo(TypedDict):

        indegree: int

        order: int



    node_info: dict[BaseSchedulerNode, NodeInfo] = dict()



    @dataclasses.dataclass

    class NodeWithPriority:

        priority: list[int]

        node: BaseSchedulerNode



        def __lt__(self, other: NodeWithPriority) -> bool:

            if self.priority == other.priority:

                return self.node.mpi_node.index < other.node.mpi_node.index

            return self.priority < other.priority



    def _node_priority(node: BaseSchedulerNode) -> list[int]:

                                                                       

        assert node_info[node]["indegree"] == 0

        exec_orders = sorted(

            OrderedSet(

                node_info[pred_node]["order"] for pred_node in node.mpi_node.pred_nodes

            )

        )

        return exec_orders



                                                                      

                                                        

    nodes_to_schedule: list[NodeWithPriority] = []

    for node in nodes:

        node_info[node] = {"indegree": len(node.mpi_node.pred_nodes), "order": -1}

        if node_info[node]["indegree"] == 0:

            heapq.heappush(

                nodes_to_schedule, NodeWithPriority(_node_priority(node), node)

            )



                                  

    schedule: list[BaseSchedulerNode] = []

    num_iters: int = 0

    while num_iters < len(nodes) and nodes_to_schedule:

                                   

        selected_node = heapq.heappop(nodes_to_schedule).node

        node_info[selected_node]["order"] = len(schedule)

        schedule.append(selected_node)

        num_iters += 1



                                                      

        for succ_node in selected_node.mpi_node.succ_nodes:

            assert node_info[succ_node]["indegree"] > 0

            node_info[succ_node]["indegree"] -= 1

            if node_info[succ_node]["indegree"] == 0:

                heapq.heappush(

                    nodes_to_schedule,

                    NodeWithPriority(_node_priority(succ_node), succ_node),

                )



    if num_iters > len(nodes):

        raise RuntimeError("Failed to schedule, while loop ran too long for bfs")



    return schedule





def topological_sort_dfs(nodes: list[BaseSchedulerNode]) -> list[BaseSchedulerNode]:

    

    seen: OrderedSet[BaseSchedulerNode] = OrderedSet()

    name_to_node: dict[str, BaseSchedulerNode] = dict()

    result: list[BaseSchedulerNode] = []

    size_with_reads: dict[BaseSchedulerNode, int] = dict()



    def visit(n: BaseSchedulerNode) -> None:

        if n not in seen:

            seen.add(n)

            dep_nodes = [

                name_to_node[dep.name]

                for dep in n.unmet_dependencies

                if dep.name in name_to_node

            ]

            for node in sorted(

                dep_nodes, key=lambda n: (size_with_reads[n], n.mpi_node.index)

            ):

                visit(node)

            result.append(n)



    for node in nodes:

        for name in node.get_buffer_names():

            name_to_node[name] = node



    for node in nodes:

        size_with_reads[node] = node.mpi_node.size + sum(

            pred_buf.mpi_buffer.size_free for pred_buf in node.mpi_node.pred_buffers

        )

    for node in sorted(nodes, key=lambda n: (size_with_reads[n], n.mpi_node.index)):

        visit(node)



    return result





def validate_graph_acyclic(nodes: list[BaseSchedulerNode]) -> None:

    

                                              

                                              

                                                                          

                                                                                             

                                                                                        

    WHITE, GRAY, BLACK = 0, 1, 2

    color = dict.fromkeys(nodes, WHITE)

    path: list[BaseSchedulerNode] = []                          



    def dfs_visit(node: BaseSchedulerNode) -> None:

        if color[node] == BLACK:

            return



        if color[node] == GRAY:

            path.append(node)

            path_info = " -> ".join([node.get_name() for node in path])



            raise RuntimeError(

                f"Cycle detected in memory planning graph"

                f"Path containing cycle (i -> j: j is a dependency of i): {path_info} "

                f"This indicates invalid dependency relationships in the scheduler graph"

            )



        color[node] = GRAY

        path.append(node)



        for pred_node in node.mpi_node.pred_nodes:

            assert pred_node != node

            dfs_visit(pred_node)



        path.pop()

        color[node] = BLACK



                                        

    for node in nodes:

        if color[node] == WHITE:

            dfs_visit(node)





def validate_unique_buffer_names(

    nodes: list[BaseSchedulerNode],

    name_to_buf: dict[str, SchedulerBuffer],

    name_to_freeable_input_buf: dict[str, FreeableInputBuffer],

) -> None:

    

    for node in nodes:

        for buf in node.get_outputs():

            buf_name = buf.get_name()



                                                        

            if buf_name not in name_to_buf:

                raise RuntimeError(

                    f"{buf_name} from {node.get_name()} is not found in name_to_buf mapping."

                    f" This indicates a missing buffer mapping."

                )



                                                                      

            if name_to_buf[buf_name] != buf:

                raise RuntimeError(

                    f"Buffer name mapping is incorrect for '{buf_name}'."

                    f"Expected name_to_buf['{buf_name}'] to be {buf.debug_str()}"

                    f"but got {name_to_buf[buf_name].debug_str()}"

                    f"This indicates some buffers share the same name"

                )



                                                                             

            if buf_name in name_to_freeable_input_buf:

                raise RuntimeError(

                    f"Buffer name conflict detected: '{buf_name}' from node {node.get_name()} "

                    f"is also used as a freeable input buffer name. "

                )





def prepare_planning_info(

    nodes: list[BaseSchedulerNode],

    name_to_buf: dict[str, SchedulerBuffer],

    name_to_fused_node: dict[str, BaseSchedulerNode],

    graph_inputs: OrderedSet[str],

    graph_outputs: OrderedSet[str],

) -> tuple[int, dict[str, FreeableInputBuffer]]:

    

    name_to_freeable_input_buf = get_freeable_input_buf(nodes, graph_inputs)

    assign_memory_planning_info_for_scheduler_buffers(nodes, name_to_buf)

    assign_memory_planning_info_for_scheduler_nodes(

        nodes, name_to_fused_node, name_to_buf, name_to_freeable_input_buf

    )



                 

    estimated_peak_memory, _ = estimate_peak_memory(

        nodes, name_to_freeable_input_buf, graph_outputs

    )



    return estimated_peak_memory, name_to_freeable_input_buf





def reorder_for_peak_memory(

    nodes: list[BaseSchedulerNode],

    name_to_buf: dict[str, SchedulerBuffer],

    name_to_fused_node: dict[str, BaseSchedulerNode],

    graph_inputs: OrderedSet[str],

    graph_outputs: OrderedSet[str],

    methods: list[Callable[..., list[BaseSchedulerNode]]] = [              

        topological_sort_lpmf,

        topological_sort_bfs,

        topological_sort_dfs,

    ],

) -> list[BaseSchedulerNode]:

    



    torch_log.info("Reordering for peak memory -- %d nodes", len(nodes))



    estimated_peak_memory, name_to_freeable_input_buf = prepare_planning_info(

        nodes,

        name_to_buf,

        name_to_fused_node,

        graph_inputs,

        graph_outputs,

    )



                                                              

    try:

        validate_graph_acyclic(nodes)

        validate_unique_buffer_names(nodes, name_to_buf, name_to_freeable_input_buf)

    except RuntimeError as e:

        torch_log.error("Memory planning validation failed: %s", e)

        if not is_fbcode():                                                

            raise



                                                                  

    peak_memory_diff_methods: list[PeakMemoryResult] = []

    peak_memory_diff_methods.append(

        PeakMemoryResult(nodes, estimated_peak_memory, "baseline")

    )

    torch_log.info("Baseline peak memory: %d", estimated_peak_memory)



                   

    for method in methods:

        try:

            if method == topological_sort_lpmf:

                order = method(

                    nodes, name_to_freeable_input_buf, name_to_buf, graph_outputs

                )

            else:

                order = method(nodes)

            assert len(order) == len(nodes)

            peak_memory, _ = estimate_peak_memory(

                order, name_to_freeable_input_buf, graph_outputs

            )

            peak_memory_diff_methods.append(

                PeakMemoryResult(order, peak_memory, method.__name__)

            )

            torch_log.info("%s peak memory: %d", method.__name__, peak_memory)

        except Exception as e:

            torch_log.error("Failed to reorder for %s: %s", method.__name__, e)

            if not is_fbcode():                                                

                raise



    signpost_event(

        category="inductor",

        name="memory",

        parameters={

            "orm": {elem.method: elem.peak_memory for elem in peak_memory_diff_methods},

        },

    )



                         

    best_result = min(peak_memory_diff_methods, key=lambda x: x.peak_memory)



    return best_result.order

