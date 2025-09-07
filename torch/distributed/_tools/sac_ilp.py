import logging

import math

from enum import IntEnum

from typing import Optional



from torch.distributed._tools.ilp_utils import Graph, is_submodule

from torch.distributed._tools.sac_estimator import SACStats





try:

    from pulp import (                                                 

        lpDot,

        LpInteger,

        LpMaximize,

        LpMinimize,

        LpProblem,

        LpStatus,

        lpSum,

        LpVariable,

        PULP_CBC_CMD,

        value,

    )

except ImportError as err:

    raise ImportError(

        "Please install pulp package. See: https://github.com/coin-or/pulp."

    ) from err



                        

logger = logging.getLogger(__name__)



                               

logger.setLevel(logging.INFO)





def sac_milp(

    graph: Graph,

    memory_budget: float,

    world_size: int = 1,

    ac_units: Optional[list[str]] = None,

    fsdp_units: Optional[list[str]] = None,

) -> tuple[dict[str, float], float, int]:

    

    num_nodes = len(graph.nodes)

    M = 10**2                                                   

    MEM_MULTIPLIER = 2**30



                           

    prob = LpProblem("SAC", LpMinimize)



                               

                                             

    y = LpVariable.matrix("y", list(range(num_nodes)), 0, 1, LpInteger)

                                                    

    r = LpVariable.matrix("r", list(range(num_nodes)), 0, 1)

                                                   

    d = LpVariable.matrix("d", list(range(num_nodes)), 0)

                                              

    a = LpVariable.matrix("a", list(range(num_nodes)), 0)

                                                                               

    m = LpVariable.matrix("m", list(range(num_nodes)), 0)

                                             

    rcp = LpVariable.matrix("rcp", list(range(num_nodes)), 0)

                                                    

    rct = LpVariable.matrix("rct", list(range(num_nodes)), 0)

                        

    max_m = LpVariable("max_m", 0)



                     

                                          

    if ac_units:

        ac_units_set = set(ac_units)

        for i in range(num_nodes):

            if graph.nodes[i]["fqn"] not in ac_units_set:

                prob += y[i] == 0



                                                                             

    if fsdp_units:

        for i in range(num_nodes):

            if any(

                is_submodule(fsdp_unit, graph.nodes[i]["fqn"])

                for fsdp_unit in fsdp_units

            ):

                prob += y[i] == 0



                                     

    for i in range(num_nodes):

        for j in range(i + 1, num_nodes):

            if graph.ad_matrix[i][j] == 1:

                prob += y[i] + y[j] <= 1



                                         

    for i in range(num_nodes):

        if graph.nodes[i]["is_leaf"]:

            prob += y[i] == 0



                                                                

    for i in range(num_nodes):

                                                                  

                                                                

                                                                

                                                           

                         

        if (not graph.nodes[i]["is_leaf"]) and graph.nodes[i][

            "sac_memory"

        ] < graph.nodes[i]["act_fw_per_module"]:

            logger.warning("For module {%s}: ", graph.nodes[i]["fqn"])

            logger.warning(

                "activation memory from memory tracker is {%d},",

                graph.nodes[i]["act_fw_per_module"],

            )

            logger.warning(

                "activation memory from SAC estimator is {%d}.",

                graph.nodes[i]["sac_memory"],

            )

            logger.warning("Something is wrong. Please check!")

            logger.warning("Overriding the latter with the former.")

            graph.nodes[i]["sac_memory"] = graph.nodes[i]["act_fw_per_module"]

        ACM_i = graph.nodes[i]["sac_memory"] / MEM_MULTIPLIER

        IA_i = graph.nodes[i]["act_fw_per_module"] / MEM_MULTIPLIER

        prob += d[i] == ACM_i * r[i] - (ACM_i - IA_i) * y[i]



                                            

                                            

                                                                    

                                                                     

                                                            

    for i in range(num_nodes):

        prob += y[i] >= r[i]

        if graph.nodes[i]["is_leaf"]:

            continue

        ACM_i = graph.nodes[i]["sac_memory"] / MEM_MULTIPLIER

        IA_i = graph.nodes[i]["act_fw_per_module"] / MEM_MULTIPLIER

        prob += r[i] >= (ACM_i - IA_i) / ACM_i * y[i]



                                                                       

    for i in range(num_nodes):

        AG_i = graph.nodes[i]["act_grad_per_module"] / MEM_MULTIPLIER

        TA_i = graph.nodes[i]["act_total"] / MEM_MULTIPLIER

                                               

        pos = graph.nodes[i]["pos_fw_post_order"]

        coeff = [0] * num_nodes

        for p in range(pos):

            j = graph.name2node[graph.fw_post_order[p]]["index"]

            coeff[j] = 1

        prob += a[i] == TA_i + AG_i - lpDot(coeff, d)



                                                                    

                                                                        

    P_1 = graph.nodes[0]["param_per_module"] / MEM_MULTIPLIER

    for i in range(num_nodes):

        TG_i = graph.nodes[i]["grad_total"] / MEM_MULTIPLIER

        prob += m[i] == a[i] + (P_1 + TG_i) / world_size



                                      

    for i in range(num_nodes):

        prob += max_m >= m[i]



                                                           

    for i in range(num_nodes):

        for s in range(graph.nodes[i]["n_segments"]):

            slope = graph.nodes[i]["slopes"][s]

            intercept = graph.nodes[i]["intercepts"][s]

            prob += rcp[i] >= slope * r[i] + intercept



                                             

                                                

    for i in range(num_nodes):

        ACT_i = graph.nodes[i]["sac_runtime"]

        prob += rct[i] <= M * y[i]

        prob += rct[i] <= ACT_i * rcp[i]

        prob += rct[i] >= ACT_i * rcp[i] - M * (1 - y[i])



                                                     

    prob += max_m <= memory_budget



                    

    prob += lpSum(rct)



           

    solver = PULP_CBC_CMD(gapRel=0.05, timeLimit=180, msg=0)

    status = prob.solve(solver)



                                                             

    if status != 1:

        logger.error("Solver failed to find a solution: %s", LpStatus[status])

        return {}, 0, -1



                                                             

    ac_decisions = {}

    for i in range(num_nodes):

        if round(y[i].varValue) == 1:

            ac_decisions[graph.nodes[i]["fqn"]] = round(r[i].varValue, 4)

    recomputation_time = round(value(prob.objective), 2)

    peak_mem = round(max_m.varValue * MEM_MULTIPLIER)



    return ac_decisions, recomputation_time, peak_mem





class SACDecision(IntEnum):

    RECOMPUTE = 0

    SAVE = 1





def get_optimal_checkpointing_policy_per_module(

    sac_stats: SACStats, memory_budget: float

) -> list[int]:

    

    if not (0 <= memory_budget <= 1):

        raise ValueError(

            f"`memory_budget` must be a float between 0 and 1. Got {memory_budget}."

        )

    num_ops = len(sac_stats.func_names)



                           

    prob = LpProblem("SAC-per-module", LpMaximize)



                               

                                                                                         

    x = LpVariable.matrix("x", list(range(num_ops)), 0, 1, LpInteger)



                     

                                                                               

                                                                        

    if sac_stats.force_store_random:

        for i in sac_stats.rand_ops:

            prob += x[i] == SACDecision.SAVE.value

    else:

        for i1, i2 in zip(sac_stats.rand_ops[:-1], sac_stats.rand_ops[1:]):

            prob += x[i1] == x[i2]



                                                            

    for i in sac_stats.view_like_ops:

        prob += x[i] == SACDecision.RECOMPUTE.value



                                                                                      

    for op, op_parent in sac_stats.inplace_ops:

        if op != op_parent:

            prob += x[op] == x[op_parent]

        else:

            prob += x[op] == SACDecision.SAVE.value



                                                                     

    max_memory = math.ceil(memory_budget * sum(sac_stats.memory))

    prob += lpDot(x, sac_stats.memory) <= max_memory



                                                                                     

                                                                                      

                                                                    

    prob += lpDot(x, sac_stats.runtimes)



           

    solver = PULP_CBC_CMD(gapRel=0.05, timeLimit=10, msg=0)

    status = prob.solve(solver)



                                                             

    if status != 1:

        logger.error("Solver failed to find a solution: %s", LpStatus[status])

        return []



                                                             

    return [round(x[i].varValue) for i in range(num_ops)]

