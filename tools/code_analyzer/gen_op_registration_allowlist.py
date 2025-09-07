



from __future__ import annotations



import argparse

from collections import defaultdict



import yaml





DepGraph = dict[str, set[str]]





def canonical_name(opname: str) -> str:

                                                                             

    return opname.split(".", 1)[0]





def load_op_dep_graph(fname: str) -> DepGraph:

    with open(fname) as stream:

        result = defaultdict(set)

        for op in yaml.safe_load(stream):

            op_name = canonical_name(op["name"])

            for dep in op.get("depends", []):

                dep_name = canonical_name(dep["name"])

                result[op_name].add(dep_name)

        return dict(result)





def load_root_ops(fname: str) -> list[str]:

    result = []

    with open(fname) as stream:

        for op in yaml.safe_load(stream):

            result.append(canonical_name(op))

    return result





def gen_transitive_closure(

    dep_graph: DepGraph,

    root_ops: list[str],

    train: bool = False,

) -> list[str]:

    result = set(root_ops)

    queue = root_ops.copy()



                                                                              

                                                                        

    queue.append("__BASE__")



                                                                              

                                                                               

                                                                               

                                                                

                                                                        

                                                                                

    if train:

        queue.append("__ROOT__")



    while queue:

        cur = queue.pop()

        for dep in dep_graph.get(cur, []):

            if dep not in result:

                result.add(dep)

                queue.append(dep)



    return sorted(result)





def gen_transitive_closure_str(dep_graph: DepGraph, root_ops: list[str]) -> str:

    return " ".join(gen_transitive_closure(dep_graph, root_ops))





if __name__ == "__main__":

    parser = argparse.ArgumentParser(

        description="Util to produce transitive dependencies for custom build"

    )

    parser.add_argument(

        "--op-dependency",

        help="input yaml file of op dependency graph "

        "- can be omitted for custom build with static dispatch",

    )

    parser.add_argument(

        "--root-ops",

        required=True,

        help="input yaml file of root (directly used) operators",

    )

    args = parser.parse_args()



    deps = load_op_dep_graph(args.op_dependency) if args.op_dependency else {}

    root_ops = load_root_ops(args.root_ops)

    print(gen_transitive_closure_str(deps, root_ops))

