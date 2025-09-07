from typing import Callable, Generic, Optional, TypeVar





T = TypeVar("T")





def _value_or(opt: Optional[T], default: T) -> T:

    return opt if opt is not None else default





class SegmentedTree(Generic[T]):

    def __init__(

        self,

        values: list[T],

        update_op: Callable[[T, T], T],

        summary_op: Callable[[T, T], T],

        identity_element: T,

    ):

        

        if not values:

            raise ValueError("Cannot create a segment tree with empty values list")



        self.n = len(values)

        self.update_op = update_op

        self.summary_op = summary_op

        self.identity = identity_element



                                                          

                                                       

                                                       

                            

        self.size = 1

        while self.size < self.n:

            self.size *= 2

        self.size *= 2



                                         

        self.tree = [identity_element] * self.size

                                                           

                                                           

                                                      

                                                           

                                                         

                                                         

              

        self.lazy: list[Optional[T]] = [None] * self.size



                        

        self._build(values, 1, 0, self.n - 1)



    def _build(self, values: list[T], node: int, start: int, end: int) -> None:

        

        if start == end:

                       

            if start < len(values):

                self.tree[node] = values[start]

            return



        mid = (start + end) // 2

        left_child = 2 * node

        right_child = 2 * node + 1



                                                   

        self._build(values, left_child, start, mid)

        self._build(values, right_child, mid + 1, end)



                                                      

        self.tree[node] = self.summary_op(self.tree[left_child], self.tree[right_child])



    def _children(self, node: int) -> list[int]:

        return [2 * node, 2 * node + 1]



    def _push_lazy(self, node: int, start: int, end: int) -> None:

        

        lazy_node = self.lazy[node]

        if lazy_node is None:

            return



                                           

        self.tree[node] = self.update_op(self.tree[node], lazy_node)



        if start != end:                   

                                   

            for child in self._children(node):

                self.lazy[child] = self.update_op(

                    _value_or(self.lazy[child], self.identity), lazy_node

                )



                              

        self.lazy[node] = None



    def _update_range_helper(

        self, node: int, start: int, end: int, left: int, right: int, value: T

    ) -> None:

        

                                                       

        self._push_lazy(node, start, end)



                    

        if start > right or end < left:

            return



                          

        if start >= left and end <= right:

                                          

            self.lazy[node] = value

            self._push_lazy(node, start, end)

            return



                                              

        mid = (start + end) // 2

        left_child = 2 * node

        right_child = 2 * node + 1



        self._update_range_helper(left_child, start, mid, left, right, value)

        self._update_range_helper(right_child, mid + 1, end, left, right, value)



                                               

        self.tree[node] = self.summary_op(self.tree[left_child], self.tree[right_child])



    def _query_range_helper(

        self, node: int, start: int, end: int, left: int, right: int

    ) -> T:

        

                    

        if start > right or end < left:

            return self.identity



                                                       

        self._push_lazy(node, start, end)



                          

        if start >= left and end <= right:

            return self.tree[node]



                                              

        mid = (start + end) // 2

        left_child = 2 * node

        right_child = 2 * node + 1



        left_result = self._query_range_helper(left_child, start, mid, left, right)

        right_result = self._query_range_helper(right_child, mid + 1, end, left, right)



                                       

        return self.summary_op(left_result, right_result)



    def update_range(self, start: int, end: int, value: T) -> None:

        

        if start > end:

            raise ValueError("Start index must be less than or equal to end index")



        if start < 0 or start >= self.n:

            raise ValueError(f"Start index {start} out of bounds [0, {self.n - 1}]")



        if end < 0 or end >= self.n:

            raise ValueError(f"End index {end} out of bounds [0, {self.n - 1}]")



        self._update_range_helper(1, 0, self.n - 1, start, end, value)



    def summarize_range(self, start: int, end: int) -> T:

        

        if start > end:

            raise ValueError("Start index must be less than or equal to end index")



        if start < 0 or start >= self.n:

            raise ValueError(f"Start index {start} out of bounds [0, {self.n - 1}]")



        if end < 0 or end >= self.n:

            raise ValueError(f"End index {end} out of bounds [0, {self.n - 1}]")



        return self._query_range_helper(1, 0, self.n - 1, start, end)

