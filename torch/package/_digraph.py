                          

from collections import deque





class DiGraph:

    



    def __init__(self):

                                                      

        self._node = {}

                                                           

                                      

        self._succ = {}

                                                             

        self._pred = {}



                                                             

                    

        self._node_order = {}

        self._insertion_idx = 0



    def add_node(self, n, **kwargs):

        

        if n not in self._node:

            self._node[n] = kwargs

            self._succ[n] = {}

            self._pred[n] = {}

            self._node_order[n] = self._insertion_idx

            self._insertion_idx += 1

        else:

            self._node[n].update(kwargs)



    def add_edge(self, u, v):

        

                   

        self.add_node(u)

        self.add_node(v)



                      

        self._succ[u][v] = True

        self._pred[v][u] = True



    def successors(self, n):

        

        try:

            return iter(self._succ[n])

        except KeyError as e:

            raise ValueError(f"The node {n} is not in the digraph.") from e



    def predecessors(self, n):

        

        try:

            return iter(self._pred[n])

        except KeyError as e:

            raise ValueError(f"The node {n} is not in the digraph.") from e



    @property

    def edges(self):

        

        for n, successors in self._succ.items():

            for succ in successors:

                yield n, succ



    @property

    def nodes(self):

        

        return self._node



    def __iter__(self):

        

        return iter(self._node)



    def __contains__(self, n):

        

        try:

            return n in self._node

        except TypeError:

            return False



    def forward_transitive_closure(self, src: str) -> set[str]:

        



        result = set(src)

        working_set = deque(src)

        while len(working_set) > 0:

            cur = working_set.popleft()

            for n in self.successors(cur):

                if n not in result:

                    result.add(n)

                    working_set.append(n)

        return result



    def backward_transitive_closure(self, src: str) -> set[str]:

        



        result = set(src)

        working_set = deque(src)

        while len(working_set) > 0:

            cur = working_set.popleft()

            for n in self.predecessors(cur):

                if n not in result:

                    result.add(n)

                    working_set.append(n)

        return result



    def all_paths(self, src: str, dst: str):

        



        result_graph = DiGraph()

                                                                                          

        forward_reachable_from_src = self.forward_transitive_closure(src)



        if dst not in forward_reachable_from_src:

            return result_graph



                                                                          

                                                                                

                                                                             

        working_set = deque(dst)

        while len(working_set) > 0:

            cur = working_set.popleft()

            for n in self.predecessors(cur):

                if n in forward_reachable_from_src:

                    result_graph.add_edge(n, cur)

                                                                    

                    working_set.append(n)



        return result_graph.to_dot()



    def first_path(self, dst: str) -> list[str]:

        

        path = []



        while dst:

            path.append(dst)

            candidates = self._pred[dst].keys()

            dst, min_idx = "", None

            for candidate in candidates:

                idx = self._node_order.get(candidate, None)

                if idx is None:

                    break

                if min_idx is None or idx < min_idx:

                    min_idx = idx

                    dst = candidate



        return list(reversed(path))



    def to_dot(self) -> str:

        

        edges = "\n".join(f'"{f}" -> "{t}";' for f, t in self.edges)

        return f"""\
digraph G { 
rankdir = LR;
node [shape=box];
{edges}
} 
"""

