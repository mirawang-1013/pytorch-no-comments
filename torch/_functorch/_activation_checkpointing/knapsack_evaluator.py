import operator

from collections import deque

from typing import Callable



import networkx as nx



from torch._functorch._activation_checkpointing.graph_info_provider import (

    GraphInfoProvider,

)





class KnapsackEvaluator:

    



    def __init__(

        self,

        graph_info_provider: GraphInfoProvider,

    ) -> None:

        self._graph_info_provider = graph_info_provider



    def _get_backward_memory_from_topologically_sorted_graph(

        self,

        node_graph: nx.DiGraph,

        node_memories: dict[str, float],

        saved_nodes_set: set[str],

        peak_memory_after_forward_pass: float,

    ) -> list[tuple[float, str]]:

        

        current_memory = [

            (peak_memory_after_forward_pass, "Initial Peak/Current Memory")

        ]

        already_computed = set()

        sorted_nodes = list(reversed(list(nx.topological_sort(node_graph))))

        dependencies_computed = set()



        for node in sorted_nodes:

            if node in saved_nodes_set or node in already_computed:

                current_memory.append(

                    (

                        current_memory[-1][0] - node_memories[node],

                        f"Dropping Node(already saved): {node}",

                    )

                )

                continue



            already_computed.add(node)

            current_memory.append(

                (

                    current_memory[-1][0] + node_memories[node],

                    f"Recomputing Node: {node}",

                )

            )

                                                                       

            predecessor_queue = deque(

                [

                    dependency

                    for dependency, v in node_graph.in_edges(node)

                    if dependency not in already_computed

                ]

            )

            while predecessor_queue:

                dep = predecessor_queue.popleft()

                already_computed.add(dep)

                dependencies_computed.add(dep)

                current_memory.append(

                    (

                        current_memory[-1][0] + node_memories[dep],

                        f"Recomputing Predecessor of {node}: {dep}",

                    )

                )

                                                                                                      

                for dependency_of_dependency, _ in node_graph.in_edges(dep):

                    if (

                        dependency_of_dependency in already_computed

                        or dependency_of_dependency in saved_nodes_set

                        or dependency_of_dependency in predecessor_queue

                    ):

                        continue

                    predecessor_queue.append(dependency_of_dependency)

            dependencies_computed.clear()

            current_memory.append(

                (current_memory[-1][0] - node_memories[node], f"Dropping Node: {node}")

            )

        return current_memory



    def _validate_all_indexes_accounted_for_in_provided_output(

        self, saved_nodes_idxs: list[int], recomputable_node_idxs: list[int]

    ) -> None:

        

        recomputable_node_idxs_set = set(recomputable_node_idxs)

        saved_nodes_idxs_set = set(saved_nodes_idxs)

        all_candidate_nodes_idxs = set(

            range(len(self._graph_info_provider.all_recomputable_banned_nodes))

        )

                                                                                     

        assert (

            len(recomputable_node_idxs_set.intersection(saved_nodes_idxs_set)) == 0

        ), "Saved nodes and recomputable nodes cannot have any overlaps"

                                                          

        assert (

            recomputable_node_idxs_set.union(saved_nodes_idxs_set)

            == all_candidate_nodes_idxs

        ), "All candidate nodes must be accounted for in the provided output"



    def evaluate_knapsack_output(

        self,

        saved_nodes_idxs: list[int],

        recomputable_node_idxs: list[int],

        account_for_backward_pass: bool = False,

    ) -> dict[str, float]:

        

        self._validate_all_indexes_accounted_for_in_provided_output(

            saved_nodes_idxs, recomputable_node_idxs

        )

        recomputation_runtime = sum(

            self._graph_info_provider.all_node_runtimes[

                self._graph_info_provider.all_recomputable_banned_nodes[node]

            ]

            for node in recomputable_node_idxs

        )

        if account_for_backward_pass:

            memory_list = self._get_backward_memory_from_topologically_sorted_graph(

                node_graph=self._graph_info_provider.recomputable_node_only_graph_with_larger_graph_context,

                saved_nodes_set={

                    self._graph_info_provider.all_recomputable_banned_nodes[i]

                    for i in saved_nodes_idxs

                },

                node_memories=self._graph_info_provider.all_node_memories,

                peak_memory_after_forward_pass=sum(

                    self._graph_info_provider.all_node_memories[

                        self._graph_info_provider.all_recomputable_banned_nodes[i]

                    ]

                    for i in saved_nodes_idxs

                ),

            )

            peak_memory = max(memory_list, key=operator.itemgetter(0))[0]

        else:

            peak_memory = sum(

                self._graph_info_provider.all_node_memories[

                    self._graph_info_provider.all_recomputable_banned_nodes[node]

                ]

                for node in saved_nodes_idxs

            )

        return {

            "peak_memory": peak_memory,

            "recomputation_runtime": recomputation_runtime,

            "non_ac_peak_memory": self._graph_info_provider.get_non_ac_peak_memory(),

            "theoretical_max_runtime": self._graph_info_provider.get_theoretical_max_runtime(),

            "percentage_of_theoretical_peak_memory": peak_memory

            / self._graph_info_provider.get_non_ac_peak_memory(),

            "percentage_of_theoretical_peak_runtime": recomputation_runtime

            / self._graph_info_provider.get_theoretical_max_runtime(),

        }



    def evaluate_distribution_of_results_for_knapsack_algo(

        self,

        knapsack_algo: Callable[

            [list[float], list[float], float], tuple[float, list[int], list[int]]

        ],

        memory_budget_values: list[float],

    ) -> list[dict[str, float]]:

        

        results = list()

        for memory_budget in memory_budget_values:

            _, saved_nodes, recomputed_nodes = knapsack_algo(

                self._graph_info_provider.get_knapsack_memory_input(),

                self._graph_info_provider.get_knapsack_runtime_input(),

                memory_budget,

            )

            result = self.evaluate_knapsack_output(

                saved_nodes_idxs=saved_nodes,

                recomputable_node_idxs=recomputed_nodes,

            )

            result["memory_budget"] = memory_budget

            results.append(result)

        return results



    def get_knee_point_memory_budget(

        self,

        knapsack_algo: Callable[

            [list[float], list[float], float], tuple[float, list[int], list[int]]

        ],

        max_mem_budget: float = 0.1,

        min_mem_budget: float = 0.001,

        iterations: int = 100,

    ) -> float:

        

        results = self.evaluate_distribution_of_results_for_knapsack_algo(

            knapsack_algo=knapsack_algo,

            memory_budget_values=[

                min_mem_budget

                + i * (max_mem_budget - min_mem_budget) / (iterations - 1)

                for i in range(iterations)

            ],

        )

        runtime_values = [

            result["percentage_of_theoretical_peak_runtime"] for result in results

        ]

        memory_values = [

            result["percentage_of_theoretical_peak_memory"] for result in results

        ]

        runtime_range = max(runtime_values) - min(runtime_values)

        memory_range = max(memory_values) - min(memory_values)

        if runtime_range == 0 or memory_range == 0:

            return max_mem_budget



                          

        runtime_min = min(runtime_values)

        memory_min = min(memory_values)

        runtime_norm = [

            (value - runtime_min) / runtime_range for value in runtime_values

        ]

        memory_norm = [(value - memory_min) / memory_range for value in memory_values]

                                      

        distances = [

            (runtime_norm[i] ** 2 + memory_norm[i] ** 2) ** 0.5

            for i in range(len(runtime_norm))

        ]

                                                                

        knee_index = distances.index(min(distances))

        return results[knee_index]["memory_budget"]

