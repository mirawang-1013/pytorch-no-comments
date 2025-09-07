                          

import functools

import itertools as it

from typing import Any, Callable, Optional, Union



import torch





__all__ = [

    "Fuzzer",

    "FuzzedParameter", "ParameterAlias",

    "FuzzedTensor",

]





_DISTRIBUTIONS = (

    "loguniform",

    "uniform",

)





class FuzzedParameter:

    

    def __init__(

        self,

        name: str,

        minval: Optional[Union[int, float]] = None,

        maxval: Optional[Union[int, float]] = None,

        distribution: Optional[Union[str, dict[Any, float]]] = None,

        strict: bool = False,

    ):

        

        self._name = name

        self._minval = minval

        self._maxval = maxval

        self._distribution = self._check_distribution(distribution)

        self.strict = strict



    @property

    def name(self):

        return self._name



    def sample(self, state):

        if self._distribution == "loguniform":

            return self._loguniform(state)



        if self._distribution == "uniform":

            return self._uniform(state)



        if isinstance(self._distribution, dict):

            return self._custom_distribution(state)



    def _check_distribution(self, distribution):

        if not isinstance(distribution, dict):

            assert distribution in _DISTRIBUTIONS

        else:

            assert not any(i < 0 for i in distribution.values()), "Probabilities cannot be negative"

            assert abs(sum(distribution.values()) - 1) <= 1e-5, "Distribution is not normalized"

            assert self._minval is None

            assert self._maxval is None



        return distribution



    def _loguniform(self, state):

        import numpy as np

        output = int(2 ** state.uniform(

            low=np.log2(self._minval) if self._minval is not None else None,

            high=np.log2(self._maxval) if self._maxval is not None else None,

        ))

        if self._minval is not None and output < self._minval:

            return self._minval

        if self._maxval is not None and output > self._maxval:

            return self._maxval

        return output



    def _uniform(self, state):

        if isinstance(self._minval, int) and isinstance(self._maxval, int):

            return int(state.randint(low=self._minval, high=self._maxval + 1))

        return state.uniform(low=self._minval, high=self._maxval)



    def _custom_distribution(self, state):

        import numpy as np

                                                                      

                               

        index = state.choice(

            np.arange(len(self._distribution)),

            p=tuple(self._distribution.values()))

        return list(self._distribution.keys())[index]





class ParameterAlias:

    

    def __init__(self, alias_to):

        self.alias_to = alias_to



    def __repr__(self):

        return f"ParameterAlias[alias_to: {self.alias_to}]"





def dtype_size(dtype):

    if dtype == torch.bool:

        return 1

    if dtype.is_floating_point or dtype.is_complex:

        return int(torch.finfo(dtype).bits / 8)

    return int(torch.iinfo(dtype).bits / 8)





def prod(values, base=1):

    

    return functools.reduce(lambda x, y: int(x) * int(y), values, base)





class FuzzedTensor:

    def __init__(

        self,

        name: str,

        size: tuple[Union[str, int], ...],

        steps: Optional[tuple[Union[str, int], ...]] = None,

        probability_contiguous: float = 0.5,

        min_elements: Optional[int] = None,

        max_elements: Optional[int] = None,

        max_allocation_bytes: Optional[int] = None,

        dim_parameter: Optional[str] = None,

        roll_parameter: Optional[str] = None,

        dtype=torch.float32,

        cuda=False,

        tensor_constructor: Optional[Callable] = None

    ):

        

        self._name = name

        self._size = size

        self._steps = steps

        self._probability_contiguous = probability_contiguous

        self._min_elements = min_elements

        self._max_elements = max_elements

        self._max_allocation_bytes = max_allocation_bytes

        self._dim_parameter = dim_parameter

        self._dtype = dtype

        self._cuda = cuda

        self._tensor_constructor = tensor_constructor



    @property

    def name(self):

        return self._name



    @staticmethod

    def default_tensor_constructor(size, dtype, **kwargs):

        if dtype.is_floating_point or dtype.is_complex:

            return torch.rand(size=size, dtype=dtype, device="cpu")

        else:

            return torch.randint(1, 127, size=size, dtype=dtype, device="cpu")



    def _make_tensor(self, params, state):

        import numpy as np

        size, steps, allocation_size = self._get_size_and_steps(params)

        constructor = (

            self._tensor_constructor or

            self.default_tensor_constructor

        )



        raw_tensor = constructor(size=allocation_size, dtype=self._dtype, **params)

        if self._cuda:

            raw_tensor = raw_tensor.cuda()



                                                                                   

                                                                        

        dim = len(size)

        order = np.arange(dim)

        if state.rand() > self._probability_contiguous:

            while dim > 1 and np.all(order == np.arange(dim)):

                order = state.permutation(raw_tensor.dim())



            raw_tensor = raw_tensor.permute(tuple(order)).contiguous()

            raw_tensor = raw_tensor.permute(tuple(np.argsort(order)))



        slices = [slice(0, size * step, step) for size, step in zip(size, steps)]

        tensor = raw_tensor[tuple(slices)]



        properties = {

            "numel": int(tensor.numel()),

            "order": order,

            "steps": steps,

            "is_contiguous": tensor.is_contiguous(),

            "dtype": str(self._dtype),

        }



        return tensor, properties



    def _get_size_and_steps(self, params):

        dim = (

            params[self._dim_parameter]

            if self._dim_parameter is not None

            else len(self._size)

        )



        def resolve(values, dim):

            

            values = tuple(params.get(i, i) for i in values)

            if len(values) > dim:

                values = values[:dim]

            if len(values) < dim:

                values = values + tuple(1 for _ in range(dim - len(values)))

            return values



        size = resolve(self._size, dim)

        steps = resolve(self._steps or (), dim)

        allocation_size = tuple(size_i * step_i for size_i, step_i in zip(size, steps))

        return size, steps, allocation_size



    def satisfies_constraints(self, params):

        size, _, allocation_size = self._get_size_and_steps(params)

                                                                  

        num_elements = prod(size)

        assert num_elements >= 0



        allocation_bytes = prod(allocation_size, base=dtype_size(self._dtype))



        def nullable_greater(left, right):

            if left is None or right is None:

                return False

            return left > right



        return not any((

            nullable_greater(num_elements, self._max_elements),

            nullable_greater(self._min_elements, num_elements),

            nullable_greater(allocation_bytes, self._max_allocation_bytes),

        ))





class Fuzzer:

    def __init__(

        self,

        parameters: list[Union[FuzzedParameter, list[FuzzedParameter]]],

        tensors: list[Union[FuzzedTensor, list[FuzzedTensor]]],

        constraints: Optional[list[Callable]] = None,

        seed: Optional[int] = None

    ):

        

        import numpy as np

        if seed is None:

            seed = int(np.random.RandomState().randint(0, 2 ** 32 - 1, dtype=np.int64))

        self._seed = seed

        self._parameters = Fuzzer._unpack(parameters, FuzzedParameter)

        self._tensors = Fuzzer._unpack(tensors, FuzzedTensor)

        self._constraints = constraints or ()



        p_names = {p.name for p in self._parameters}

        t_names = {t.name for t in self._tensors}

        name_overlap = p_names.intersection(t_names)

        if name_overlap:

            raise ValueError(f"Duplicate names in parameters and tensors: {name_overlap}")



        self._rejections = 0

        self._total_generated = 0



    @staticmethod

    def _unpack(values, cls):

        return tuple(it.chain.from_iterable(

            [[i] if isinstance(i, cls) else i for i in values]

        ))



    def take(self, n):

        import numpy as np

        state = np.random.RandomState(self._seed)

        torch.manual_seed(state.randint(low=0, high=2 ** 63, dtype=np.int64))

        for _ in range(n):

            params = self._generate(state)

            tensors = {}

            tensor_properties = {}

            for t in self._tensors:

                tensor, properties = t._make_tensor(params, state)

                tensors[t.name] = tensor

                tensor_properties[t.name] = properties

            yield tensors, tensor_properties, params



    @property

    def rejection_rate(self):

        if not self._total_generated:

            return 0.

        return self._rejections / self._total_generated



    def _generate(self, state):

        strict_params: dict[str, Union[float, int, ParameterAlias]] = {}

        for _ in range(1000):

            candidate_params: dict[str, Union[float, int, ParameterAlias]] = {}

            for p in self._parameters:

                if p.strict:

                    if p.name in strict_params:

                        candidate_params[p.name] = strict_params[p.name]

                    else:

                        candidate_params[p.name] = p.sample(state)

                        strict_params[p.name] = candidate_params[p.name]

                else:

                    candidate_params[p.name] = p.sample(state)



            candidate_params = self._resolve_aliases(candidate_params)



            self._total_generated += 1

            if not all(f(candidate_params) for f in self._constraints):

                self._rejections += 1

                continue



            if not all(t.satisfies_constraints(candidate_params) for t in self._tensors):

                self._rejections += 1

                continue



            return candidate_params

        raise ValueError("Failed to generate a set of valid parameters.")



    @staticmethod

    def _resolve_aliases(params):

        params = dict(params)

        alias_count = sum(isinstance(v, ParameterAlias) for v in params.values())



        keys = list(params.keys())

        while alias_count:

            for k in keys:

                v = params[k]

                if isinstance(v, ParameterAlias):

                    params[k] = params[v.alias_to]

            alias_count_new = sum(isinstance(v, ParameterAlias) for v in params.values())

            if alias_count == alias_count_new:

                raise ValueError(f"ParameterAlias cycle detected\n{params}")



            alias_count = alias_count_new



        return params

