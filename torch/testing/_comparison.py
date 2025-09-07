                          

import abc

import cmath

import collections.abc

import contextlib

from collections.abc import Collection, Sequence

from typing import Any, Callable, NoReturn, Optional, Union

from typing_extensions import deprecated



import torch





try:

    import numpy as np



    HAS_NUMPY = True

except ModuleNotFoundError:

    HAS_NUMPY = False

    np = None                            





class ErrorMeta(Exception):

    



    def __init__(

        self, type: type[Exception], msg: str, *, id: tuple[Any, ...] = ()

    ) -> None:

        super().__init__(

            "If you are a user and see this message during normal operation "

            "please file an issue at https://github.com/pytorch/pytorch/issues. "

            "If you are a developer and working on the comparison functions, please `raise ErrorMeta.to_error()` "

            "for user facing errors."

        )

        self.type = type

        self.msg = msg

        self.id = id



    def to_error(

        self, msg: Optional[Union[str, Callable[[str], str]]] = None

    ) -> Exception:

        if not isinstance(msg, str):

            generated_msg = self.msg

            if self.id:

                generated_msg += f"\n\nThe failure occurred for item {''.join(str([item]) for item in self.id)}"



            msg = msg(generated_msg) if callable(msg) else generated_msg



        return self.type(msg)





                                                                                

                                                

                       

_DTYPE_PRECISIONS = {

    torch.float16: (0.001, 1e-5),

    torch.bfloat16: (0.016, 1e-5),

    torch.float32: (1.3e-6, 1e-5),

    torch.float64: (1e-7, 1e-7),

    torch.complex32: (0.001, 1e-5),

    torch.complex64: (1.3e-6, 1e-5),

    torch.complex128: (1e-7, 1e-7),

}

                                                                                                                  

                                                                                                                      

_DTYPE_PRECISIONS.update(

    dict.fromkeys(

        (torch.quint8, torch.quint2x4, torch.quint4x2, torch.qint8, torch.qint32),

        _DTYPE_PRECISIONS[torch.float32],

    )

)





def default_tolerances(

    *inputs: Union[torch.Tensor, torch.dtype],

    dtype_precisions: Optional[dict[torch.dtype, tuple[float, float]]] = None,

) -> tuple[float, float]:

    

    dtypes = []

    for input in inputs:

        if isinstance(input, torch.Tensor):

            dtypes.append(input.dtype)

        elif isinstance(input, torch.dtype):

            dtypes.append(input)

        else:

            raise TypeError(

                f"Expected a torch.Tensor or a torch.dtype, but got {type(input)} instead."

            )

    dtype_precisions = dtype_precisions or _DTYPE_PRECISIONS

    rtols, atols = zip(*[dtype_precisions.get(dtype, (0.0, 0.0)) for dtype in dtypes])

    return max(rtols), max(atols)





def get_tolerances(

    *inputs: Union[torch.Tensor, torch.dtype],

    rtol: Optional[float],

    atol: Optional[float],

    id: tuple[Any, ...] = (),

) -> tuple[float, float]:

    

    if (rtol is None) ^ (atol is None):

                                                                                                                    

                                                                                         

        raise ErrorMeta(

            ValueError,

            f"Both 'rtol' and 'atol' must be either specified or omitted, "

            f"but got no {'rtol' if rtol is None else 'atol'}.",

            id=id,

        )

    elif rtol is not None and atol is not None:

        return rtol, atol

    else:

        return default_tolerances(*inputs)





def _make_bitwise_mismatch_msg(

    *,

    default_identifier: str,

    identifier: Optional[Union[str, Callable[[str], str]]] = None,

    extra: Optional[str] = None,

    first_mismatch_idx: Optional[tuple[int]] = None,

):

    

    if identifier is None:

        identifier = default_identifier

    elif callable(identifier):

        identifier = identifier(default_identifier)



    msg = f"{identifier} are not 'equal'!\n\n"



    if extra:

        msg += f"{extra.strip()}\n"

    if first_mismatch_idx is not None:

        msg += f"The first mismatched element is at index {first_mismatch_idx}.\n"

    return msg.strip()





def _make_mismatch_msg(

    *,

    default_identifier: str,

    identifier: Optional[Union[str, Callable[[str], str]]] = None,

    extra: Optional[str] = None,

    abs_diff: float,

    abs_diff_idx: Optional[Union[int, tuple[int, ...]]] = None,

    atol: float,

    rel_diff: float,

    rel_diff_idx: Optional[Union[int, tuple[int, ...]]] = None,

    rtol: float,

) -> str:

    

    equality = rtol == 0 and atol == 0



    def make_diff_msg(

        *,

        type: str,

        diff: float,

        idx: Optional[Union[int, tuple[int, ...]]],

        tol: float,

    ) -> str:

        if idx is None:

            msg = f"{type.title()} difference: {diff}"

        else:

            msg = f"Greatest {type} difference: {diff} at index {idx}"

        if not equality:

            msg += f" (up to {tol} allowed)"

        return msg + "\n"



    if identifier is None:

        identifier = default_identifier

    elif callable(identifier):

        identifier = identifier(default_identifier)



    msg = f"{identifier} are not {'equal' if equality else 'close'}!\n\n"



    if extra:

        msg += f"{extra.strip()}\n"



    msg += make_diff_msg(type="absolute", diff=abs_diff, idx=abs_diff_idx, tol=atol)

    msg += make_diff_msg(type="relative", diff=rel_diff, idx=rel_diff_idx, tol=rtol)



    return msg.strip()





def make_scalar_mismatch_msg(

    actual: Union[bool, int, float, complex],

    expected: Union[bool, int, float, complex],

    *,

    rtol: float,

    atol: float,

    identifier: Optional[Union[str, Callable[[str], str]]] = None,

) -> str:

    

    abs_diff = abs(actual - expected)

    rel_diff = float("inf") if expected == 0 else abs_diff / abs(expected)

    return _make_mismatch_msg(

        default_identifier="Scalars",

        identifier=identifier,

        extra=f"Expected {expected} but got {actual}.",

        abs_diff=abs_diff,

        atol=atol,

        rel_diff=rel_diff,

        rtol=rtol,

    )





def make_tensor_mismatch_msg(

    actual: torch.Tensor,

    expected: torch.Tensor,

    matches: torch.Tensor,

    *,

    rtol: float,

    atol: float,

    identifier: Optional[Union[str, Callable[[str], str]]] = None,

):

    



    def unravel_flat_index(flat_index: int) -> tuple[int, ...]:

        if not matches.shape:

            return ()



        inverse_index = []

        for size in matches.shape[::-1]:

            div, mod = divmod(flat_index, size)

            flat_index = div

            inverse_index.append(mod)



        return tuple(inverse_index[::-1])



    number_of_elements = matches.numel()

    total_mismatches = number_of_elements - int(torch.sum(matches))

    extra = (

        f"Mismatched elements: {total_mismatches} / {number_of_elements} "

        f"({total_mismatches / number_of_elements:.1%})"

    )

    if actual.dtype.is_floating_point and actual.dtype.itemsize == 1:

                                                                                

        first_mismatch_idx = tuple(torch.nonzero(~matches, as_tuple=False)[0].tolist())

        return _make_bitwise_mismatch_msg(

            default_identifier="Tensor-likes",

            identifier=identifier,

            extra=extra,

            first_mismatch_idx=first_mismatch_idx,

        )



    actual_flat = actual.flatten()

    expected_flat = expected.flatten()

    matches_flat = matches.flatten()



    if not actual.dtype.is_floating_point and not actual.dtype.is_complex:

                                                                                                                      

                   

        actual_flat = actual_flat.to(torch.int64)

        expected_flat = expected_flat.to(torch.int64)



    abs_diff = torch.abs(actual_flat - expected_flat)

                                                                           

    abs_diff[matches_flat] = 0

    max_abs_diff, max_abs_diff_flat_idx = torch.max(abs_diff, 0)



    rel_diff = abs_diff / torch.abs(expected_flat)

                                                                           

    rel_diff[matches_flat] = 0

    max_rel_diff, max_rel_diff_flat_idx = torch.max(rel_diff, 0)

    return _make_mismatch_msg(

        default_identifier="Tensor-likes",

        identifier=identifier,

        extra=extra,

        abs_diff=max_abs_diff.item(),

        abs_diff_idx=unravel_flat_index(int(max_abs_diff_flat_idx)),

        atol=atol,

        rel_diff=max_rel_diff.item(),

        rel_diff_idx=unravel_flat_index(int(max_rel_diff_flat_idx)),

        rtol=rtol,

    )





class UnsupportedInputs(Exception):              

    





class Pair(abc.ABC):

    



    def __init__(

        self,

        actual: Any,

        expected: Any,

        *,

        id: tuple[Any, ...] = (),

        **unknown_parameters: Any,

    ) -> None:

        self.actual = actual

        self.expected = expected

        self.id = id

        self._unknown_parameters = unknown_parameters



    @staticmethod

    def _inputs_not_supported() -> NoReturn:

        raise UnsupportedInputs



    @staticmethod

    def _check_inputs_isinstance(*inputs: Any, cls: Union[type, tuple[type, ...]]):

        

        if not all(isinstance(input, cls) for input in inputs):

            Pair._inputs_not_supported()



    def _fail(

        self, type: type[Exception], msg: str, *, id: tuple[Any, ...] = ()

    ) -> NoReturn:

        

        raise ErrorMeta(type, msg, id=self.id if not id and hasattr(self, "id") else id)



    @abc.abstractmethod

    def compare(self) -> None:

        



    def extra_repr(self) -> Sequence[Union[str, tuple[str, Any]]]:

        

        return []



    def __repr__(self) -> str:

        head = f"{type(self).__name__}("

        tail = ")"

        body = [

            f"    {name}={value!s},"

            for name, value in [

                ("id", self.id),

                ("actual", self.actual),

                ("expected", self.expected),

                *[

                    (extra, getattr(self, extra)) if isinstance(extra, str) else extra

                    for extra in self.extra_repr()

                ],

            ]

        ]

        return "\n".join((head, *body, *tail))





class ObjectPair(Pair):

    



    def compare(self) -> None:

        try:

            equal = self.actual == self.expected

        except Exception as error:

                                                                                                 

            raise ErrorMeta(

                ValueError,

                f"{self.actual} == {self.expected} failed with:\n{error}.",

                id=self.id,

            ) from error



        if not equal:

            self._fail(AssertionError, f"{self.actual} != {self.expected}")





class NonePair(Pair):

    



    def __init__(self, actual: Any, expected: Any, **other_parameters: Any) -> None:

        if not (actual is None or expected is None):

            self._inputs_not_supported()



        super().__init__(actual, expected, **other_parameters)



    def compare(self) -> None:

        if not (self.actual is None and self.expected is None):

            self._fail(

                AssertionError, f"None mismatch: {self.actual} is not {self.expected}"

            )





class BooleanPair(Pair):

    



    def __init__(

        self,

        actual: Any,

        expected: Any,

        *,

        id: tuple[Any, ...],

        **other_parameters: Any,

    ) -> None:

        actual, expected = self._process_inputs(actual, expected, id=id)

        super().__init__(actual, expected, **other_parameters)



    @property

    def _supported_types(self) -> tuple[type, ...]:

        cls: list[type] = [bool]

        if HAS_NUMPY:

            cls.append(np.bool_)

        return tuple(cls)



    def _process_inputs(

        self, actual: Any, expected: Any, *, id: tuple[Any, ...]

    ) -> tuple[bool, bool]:

        self._check_inputs_isinstance(actual, expected, cls=self._supported_types)

        actual, expected = (

            self._to_bool(bool_like, id=id) for bool_like in (actual, expected)

        )

        return actual, expected



    def _to_bool(self, bool_like: Any, *, id: tuple[Any, ...]) -> bool:

        if isinstance(bool_like, bool):

            return bool_like

        elif isinstance(bool_like, np.bool_):

            return bool_like.item()

        else:

            raise ErrorMeta(

                TypeError, f"Unknown boolean type {type(bool_like)}.", id=id

            )



    def compare(self) -> None:

        if self.actual is not self.expected:

            self._fail(

                AssertionError,

                f"Booleans mismatch: {self.actual} is not {self.expected}",

            )





class NumberPair(Pair):

    



    _TYPE_TO_DTYPE = {

        int: torch.int64,

        float: torch.float64,

        complex: torch.complex128,

    }

    _NUMBER_TYPES = tuple(_TYPE_TO_DTYPE.keys())



    def __init__(

        self,

        actual: Any,

        expected: Any,

        *,

        id: tuple[Any, ...] = (),

        rtol: Optional[float] = None,

        atol: Optional[float] = None,

        equal_nan: bool = False,

        check_dtype: bool = False,

        **other_parameters: Any,

    ) -> None:

        actual, expected = self._process_inputs(actual, expected, id=id)

        super().__init__(actual, expected, id=id, **other_parameters)



        self.rtol, self.atol = get_tolerances(

            *[self._TYPE_TO_DTYPE[type(input)] for input in (actual, expected)],

            rtol=rtol,

            atol=atol,

            id=id,

        )

        self.equal_nan = equal_nan

        self.check_dtype = check_dtype



    @property

    def _supported_types(self) -> tuple[type, ...]:

        cls = list(self._NUMBER_TYPES)

        if HAS_NUMPY:

            cls.append(np.number)

        return tuple(cls)



    def _process_inputs(

        self, actual: Any, expected: Any, *, id: tuple[Any, ...]

    ) -> tuple[Union[int, float, complex], Union[int, float, complex]]:

        self._check_inputs_isinstance(actual, expected, cls=self._supported_types)

        actual, expected = (

            self._to_number(number_like, id=id) for number_like in (actual, expected)

        )

        return actual, expected



    def _to_number(

        self, number_like: Any, *, id: tuple[Any, ...]

    ) -> Union[int, float, complex]:

        if HAS_NUMPY and isinstance(number_like, np.number):

            return number_like.item()

        elif isinstance(number_like, self._NUMBER_TYPES):

            return number_like                              

        else:

            raise ErrorMeta(

                TypeError, f"Unknown number type {type(number_like)}.", id=id

            )



    def compare(self) -> None:

        if self.check_dtype and type(self.actual) is not type(self.expected):

            self._fail(

                AssertionError,

                f"The (d)types do not match: {type(self.actual)} != {type(self.expected)}.",

            )



        if self.actual == self.expected:

            return



        if self.equal_nan and cmath.isnan(self.actual) and cmath.isnan(self.expected):

            return



        abs_diff = abs(self.actual - self.expected)

        tolerance = self.atol + self.rtol * abs(self.expected)



        if cmath.isfinite(abs_diff) and abs_diff <= tolerance:

            return



        self._fail(

            AssertionError,

            make_scalar_mismatch_msg(

                self.actual, self.expected, rtol=self.rtol, atol=self.atol

            ),

        )



    def extra_repr(self) -> Sequence[str]:

        return (

            "rtol",

            "atol",

            "equal_nan",

            "check_dtype",

        )





class TensorLikePair(Pair):

    



    def __init__(

        self,

        actual: Any,

        expected: Any,

        *,

        id: tuple[Any, ...] = (),

        allow_subclasses: bool = True,

        rtol: Optional[float] = None,

        atol: Optional[float] = None,

        equal_nan: bool = False,

        check_device: bool = True,

        check_dtype: bool = True,

        check_layout: bool = True,

        check_stride: bool = False,

        **other_parameters: Any,

    ):

        actual, expected = self._process_inputs(

            actual, expected, id=id, allow_subclasses=allow_subclasses

        )

        super().__init__(actual, expected, id=id, **other_parameters)



        self.rtol, self.atol = get_tolerances(

            actual, expected, rtol=rtol, atol=atol, id=self.id

        )

        self.equal_nan = equal_nan

        self.check_device = check_device

        self.check_dtype = check_dtype

        self.check_layout = check_layout

        self.check_stride = check_stride



    def _process_inputs(

        self, actual: Any, expected: Any, *, id: tuple[Any, ...], allow_subclasses: bool

    ) -> tuple[torch.Tensor, torch.Tensor]:

        directly_related = isinstance(actual, type(expected)) or isinstance(

            expected, type(actual)

        )

        if not directly_related:

            self._inputs_not_supported()



        if not allow_subclasses and type(actual) is not type(expected):

            self._inputs_not_supported()



        actual, expected = (self._to_tensor(input) for input in (actual, expected))

        for tensor in (actual, expected):

            self._check_supported(tensor, id=id)

        return actual, expected



    def _to_tensor(self, tensor_like: Any) -> torch.Tensor:

        if isinstance(tensor_like, torch.Tensor):

            return tensor_like



        try:

            return torch.as_tensor(tensor_like)

        except Exception:

            self._inputs_not_supported()



    def _check_supported(self, tensor: torch.Tensor, *, id: tuple[Any, ...]) -> None:

        if tensor.layout not in {

            torch.strided,

            torch.jagged,

            torch.sparse_coo,

            torch.sparse_csr,

            torch.sparse_csc,

            torch.sparse_bsr,

            torch.sparse_bsc,

        }:

            raise ErrorMeta(

                ValueError, f"Unsupported tensor layout {tensor.layout}", id=id

            )



    def compare(self) -> None:

        actual, expected = self.actual, self.expected



        self._compare_attributes(actual, expected)

        if any(input.device.type == "meta" for input in (actual, expected)):

            return



        actual, expected = self._equalize_attributes(actual, expected)

        self._compare_values(actual, expected)



    def _compare_attributes(

        self,

        actual: torch.Tensor,

        expected: torch.Tensor,

    ) -> None:

        



        def raise_mismatch_error(

            attribute_name: str, actual_value: Any, expected_value: Any

        ) -> NoReturn:

            self._fail(

                AssertionError,

                f"The values for attribute '{attribute_name}' do not match: {actual_value} != {expected_value}.",

            )



        if actual.shape != expected.shape:

            raise_mismatch_error("shape", actual.shape, expected.shape)



        if actual.is_quantized != expected.is_quantized:

            raise_mismatch_error(

                "is_quantized", actual.is_quantized, expected.is_quantized

            )

        elif actual.is_quantized and actual.qscheme() != expected.qscheme():

            raise_mismatch_error("qscheme()", actual.qscheme(), expected.qscheme())



        if actual.layout != expected.layout:

            if self.check_layout:

                raise_mismatch_error("layout", actual.layout, expected.layout)

        elif (

            actual.layout == torch.strided

            and self.check_stride

            and actual.stride() != expected.stride()

        ):

            raise_mismatch_error("stride()", actual.stride(), expected.stride())



        if self.check_device and actual.device != expected.device:

            raise_mismatch_error("device", actual.device, expected.device)



        if self.check_dtype and actual.dtype != expected.dtype:

            raise_mismatch_error("dtype", actual.dtype, expected.dtype)



    def _equalize_attributes(

        self, actual: torch.Tensor, expected: torch.Tensor

    ) -> tuple[torch.Tensor, torch.Tensor]:

        

                                                                                          

                                                                           

                                                                                                          

        if actual.is_mps or expected.is_mps:                              

            actual = actual.cpu()

            expected = expected.cpu()



        if actual.device != expected.device:

            actual = actual.cpu()

            expected = expected.cpu()



        if actual.dtype != expected.dtype:

            actual_dtype = actual.dtype

            expected_dtype = expected.dtype

                                                                                          

                                                                            

                                                             

            if actual_dtype in [torch.uint64, torch.uint32, torch.uint16]:

                actual_dtype = torch.int64

            if expected_dtype in [torch.uint64, torch.uint32, torch.uint16]:

                expected_dtype = torch.int64

            dtype = torch.promote_types(actual_dtype, expected_dtype)

            actual = actual.to(dtype)

            expected = expected.to(dtype)



        if actual.layout != expected.layout:

                                                                                                        

            actual = actual.to_dense() if actual.layout != torch.strided else actual

            expected = (

                expected.to_dense() if expected.layout != torch.strided else expected

            )



        return actual, expected



    def _compare_values(self, actual: torch.Tensor, expected: torch.Tensor) -> None:

        if actual.is_quantized:

            compare_fn = self._compare_quantized_values

        elif actual.is_sparse:

            compare_fn = self._compare_sparse_coo_values

        elif actual.layout in {

            torch.sparse_csr,

            torch.sparse_csc,

            torch.sparse_bsr,

            torch.sparse_bsc,

        }:

            compare_fn = self._compare_sparse_compressed_values

        elif actual.layout == torch.jagged:

            actual, expected = actual.values(), expected.values()

            compare_fn = self._compare_regular_values_close

        elif actual.dtype.is_floating_point and actual.dtype.itemsize == 1:



            def bitwise_comp(

                actual: torch.Tensor,

                expected: torch.Tensor,

                *,

                rtol: float,

                atol: float,

                equal_nan: bool,

                identifier: Optional[Union[str, Callable[[str], str]]] = None,

            ) -> None:

                if rtol != 0.0 or atol != 0.0:

                    raise ErrorMeta(

                        AssertionError,

                        f"Rtol={rtol} and atol={atol} are not supported for bitwise comparison of low"

                        " dimensional floats. Please use rtol=0.0 and atol=0.0.",

                    )



                return self._compare_regular_values_close(

                    actual,

                    expected,

                    rtol=rtol,

                    atol=atol,

                    equal_nan=equal_nan,

                    identifier=identifier,

                )



            compare_fn = bitwise_comp

        else:

            compare_fn = self._compare_regular_values_close



        compare_fn(

            actual, expected, rtol=self.rtol, atol=self.atol, equal_nan=self.equal_nan

        )



    def _compare_quantized_values(

        self,

        actual: torch.Tensor,

        expected: torch.Tensor,

        *,

        rtol: float,

        atol: float,

        equal_nan: bool,

    ) -> None:

        

        return self._compare_regular_values_close(

            actual.dequantize(),

            expected.dequantize(),

            rtol=rtol,

            atol=atol,

            equal_nan=equal_nan,

            identifier=lambda default_identifier: f"Quantized {default_identifier.lower()}",

        )



    def _compare_sparse_coo_values(

        self,

        actual: torch.Tensor,

        expected: torch.Tensor,

        *,

        rtol: float,

        atol: float,

        equal_nan: bool,

    ) -> None:

        

        if actual.sparse_dim() != expected.sparse_dim():

            self._fail(

                AssertionError,

                (

                    f"The number of sparse dimensions in sparse COO tensors does not match: "

                    f"{actual.sparse_dim()} != {expected.sparse_dim()}"

                ),

            )



        if actual._nnz() != expected._nnz():

            self._fail(

                AssertionError,

                (

                    f"The number of specified values in sparse COO tensors does not match: "

                    f"{actual._nnz()} != {expected._nnz()}"

                ),

            )



        self._compare_regular_values_equal(

            actual._indices(),

            expected._indices(),

            identifier="Sparse COO indices",

        )

        self._compare_regular_values_close(

            actual._values(),

            expected._values(),

            rtol=rtol,

            atol=atol,

            equal_nan=equal_nan,

            identifier="Sparse COO values",

        )



    def _compare_sparse_compressed_values(

        self,

        actual: torch.Tensor,

        expected: torch.Tensor,

        *,

        rtol: float,

        atol: float,

        equal_nan: bool,

    ) -> None:

        

        format_name, compressed_indices_method, plain_indices_method = {

            torch.sparse_csr: (

                "CSR",

                torch.Tensor.crow_indices,

                torch.Tensor.col_indices,

            ),

            torch.sparse_csc: (

                "CSC",

                torch.Tensor.ccol_indices,

                torch.Tensor.row_indices,

            ),

            torch.sparse_bsr: (

                "BSR",

                torch.Tensor.crow_indices,

                torch.Tensor.col_indices,

            ),

            torch.sparse_bsc: (

                "BSC",

                torch.Tensor.ccol_indices,

                torch.Tensor.row_indices,

            ),

        }[actual.layout]



        if actual._nnz() != expected._nnz():

            self._fail(

                AssertionError,

                (

                    f"The number of specified values in sparse {format_name} tensors does not match: "

                    f"{actual._nnz()} != {expected._nnz()}"

                ),

            )



                                                                                                            

                                                                                                                     

                                                                                                                       

               

        actual_compressed_indices = compressed_indices_method(actual)

        expected_compressed_indices = compressed_indices_method(expected)

        indices_dtype = torch.promote_types(

            actual_compressed_indices.dtype, expected_compressed_indices.dtype

        )



        self._compare_regular_values_equal(

            actual_compressed_indices.to(indices_dtype),

            expected_compressed_indices.to(indices_dtype),

            identifier=f"Sparse {format_name} {compressed_indices_method.__name__}",

        )

        self._compare_regular_values_equal(

            plain_indices_method(actual).to(indices_dtype),

            plain_indices_method(expected).to(indices_dtype),

            identifier=f"Sparse {format_name} {plain_indices_method.__name__}",

        )

        self._compare_regular_values_close(

            actual.values(),

            expected.values(),

            rtol=rtol,

            atol=atol,

            equal_nan=equal_nan,

            identifier=f"Sparse {format_name} values",

        )



    def _compare_regular_values_equal(

        self,

        actual: torch.Tensor,

        expected: torch.Tensor,

        *,

        equal_nan: bool = False,

        identifier: Optional[Union[str, Callable[[str], str]]] = None,

    ) -> None:

        

        self._compare_regular_values_close(

            actual, expected, rtol=0, atol=0, equal_nan=equal_nan, identifier=identifier

        )



    def _compare_regular_values_close(

        self,

        actual: torch.Tensor,

        expected: torch.Tensor,

        *,

        rtol: float,

        atol: float,

        equal_nan: bool,

        identifier: Optional[Union[str, Callable[[str], str]]] = None,

    ) -> None:

        

        matches = torch.isclose(

            actual, expected, rtol=rtol, atol=atol, equal_nan=equal_nan

        )

        if torch.all(matches):

            return



        if actual.shape == torch.Size([]):

            msg = make_scalar_mismatch_msg(

                actual.item(),

                expected.item(),

                rtol=rtol,

                atol=atol,

                identifier=identifier,

            )

        else:

            msg = make_tensor_mismatch_msg(

                actual, expected, matches, rtol=rtol, atol=atol, identifier=identifier

            )

        self._fail(AssertionError, msg)



    def extra_repr(self) -> Sequence[str]:

        return (

            "rtol",

            "atol",

            "equal_nan",

            "check_device",

            "check_dtype",

            "check_layout",

            "check_stride",

        )





def originate_pairs(

    actual: Any,

    expected: Any,

    *,

    pair_types: Sequence[type[Pair]],

    sequence_types: tuple[type, ...] = (collections.abc.Sequence,),

    mapping_types: tuple[type, ...] = (collections.abc.Mapping,),

    id: tuple[Any, ...] = (),

    **options: Any,

) -> list[Pair]:

    

                                                                                                                  

                         

    if (

        isinstance(actual, sequence_types)

        and not isinstance(actual, str)

        and isinstance(expected, sequence_types)

        and not isinstance(expected, str)

    ):

        actual_len = len(actual)                          

        expected_len = len(expected)                          

        if actual_len != expected_len:

            raise ErrorMeta(

                AssertionError,

                f"The length of the sequences mismatch: {actual_len} != {expected_len}",

                id=id,

            )



        pairs = []

        for idx in range(actual_len):

            pairs.extend(

                originate_pairs(

                    actual[idx],                       

                    expected[idx],                       

                    pair_types=pair_types,

                    sequence_types=sequence_types,

                    mapping_types=mapping_types,

                    id=(*id, idx),

                    **options,

                )

            )

        return pairs



    elif isinstance(actual, mapping_types) and isinstance(expected, mapping_types):

        actual_keys = set(actual.keys())                              

        expected_keys = set(expected.keys())                              

        if actual_keys != expected_keys:

            missing_keys = expected_keys - actual_keys

            additional_keys = actual_keys - expected_keys

            raise ErrorMeta(

                AssertionError,

                (

                    f"The keys of the mappings do not match:\n"

                    f"Missing keys in the actual mapping: {sorted(missing_keys)}\n"

                    f"Additional keys in the actual mapping: {sorted(additional_keys)}"

                ),

                id=id,

            )



        keys: Collection = actual_keys

                                                                                          

        with contextlib.suppress(Exception):

            keys = sorted(keys)



        pairs = []

        for key in keys:

            pairs.extend(

                originate_pairs(

                    actual[key],                       

                    expected[key],                       

                    pair_types=pair_types,

                    sequence_types=sequence_types,

                    mapping_types=mapping_types,

                    id=(*id, key),

                    **options,

                )

            )

        return pairs



    else:

        for pair_type in pair_types:

            try:

                return [pair_type(actual, expected, id=id, **options)]

                                                                                                                      

                                                      

            except UnsupportedInputs:

                continue

                                                                                                                      

                                                                                       

            except ErrorMeta:

                raise

                                                                                                                     

                                                                                           

            except Exception as error:

                raise RuntimeError(

                    f"Originating a {pair_type.__name__}() at item {''.join(str([item]) for item in id)} with\n\n"

                    f"{type(actual).__name__}(): {actual}\n\n"

                    f"and\n\n"

                    f"{type(expected).__name__}(): {expected}\n\n"

                    f"resulted in the unexpected exception above. "

                    f"If you are a user and see this message during normal operation "

                    "please file an issue at https://github.com/pytorch/pytorch/issues. "

                    "If you are a developer and working on the comparison functions, "

                    "please except the previous error and raise an expressive `ErrorMeta` instead."

                ) from error

        else:

            raise ErrorMeta(

                TypeError,

                f"No comparison pair was able to handle inputs of type {type(actual)} and {type(expected)}.",

                id=id,

            )





def not_close_error_metas(

    actual: Any,

    expected: Any,

    *,

    pair_types: Sequence[type[Pair]] = (ObjectPair,),

    sequence_types: tuple[type, ...] = (collections.abc.Sequence,),

    mapping_types: tuple[type, ...] = (collections.abc.Mapping,),

    **options: Any,

) -> list[ErrorMeta]:

    

                                                  

    __tracebackhide__ = True



    try:

        pairs = originate_pairs(

            actual,

            expected,

            pair_types=pair_types,

            sequence_types=sequence_types,

            mapping_types=mapping_types,

            **options,

        )

    except ErrorMeta as error_meta:

                                                                     

        raise error_meta.to_error() from None                



    error_metas: list[ErrorMeta] = []

    for pair in pairs:

        try:

            pair.compare()

        except ErrorMeta as error_meta:

            error_metas.append(error_meta)

                                                                                                                      

                                                                                             

        except Exception as error:

            raise RuntimeError(

                f"Comparing\n\n"

                f"{pair}\n\n"

                f"resulted in the unexpected exception above. "

                f"If you are a user and see this message during normal operation "

                "please file an issue at https://github.com/pytorch/pytorch/issues. "

                "If you are a developer and working on the comparison functions, "

                "please except the previous error and raise an expressive `ErrorMeta` instead."

            ) from error



                        

                                            

                                                          

                                                               

                                                                  

                                                                               

                                                                            

                                    

    error_metas = [error_metas]

    return error_metas.pop()





def assert_close(

    actual: Any,

    expected: Any,

    *,

    allow_subclasses: bool = True,

    rtol: Optional[float] = None,

    atol: Optional[float] = None,

    equal_nan: bool = False,

    check_device: bool = True,

    check_dtype: bool = True,

    check_layout: bool = True,

    check_stride: bool = False,

    msg: Optional[Union[str, Callable[[str], str]]] = None,

):

    

                                                  

    __tracebackhide__ = True



    error_metas = not_close_error_metas(

        actual,

        expected,

        pair_types=(

            NonePair,

            BooleanPair,

            NumberPair,

            TensorLikePair,

        ),

        allow_subclasses=allow_subclasses,

        rtol=rtol,

        atol=atol,

        equal_nan=equal_nan,

        check_device=check_device,

        check_dtype=check_dtype,

        check_layout=check_layout,

        check_stride=check_stride,

        msg=msg,

    )



    if error_metas:

                                                         

        raise error_metas[0].to_error(msg)





@deprecated(

    "`torch.testing.assert_allclose()` is deprecated since 1.12 and will be removed in a future release. "

    "Please use `torch.testing.assert_close()` instead. "

    "You can find detailed upgrade instructions in https://github.com/pytorch/pytorch/issues/61844.",

    category=FutureWarning,

)

def assert_allclose(

    actual: Any,

    expected: Any,

    rtol: Optional[float] = None,

    atol: Optional[float] = None,

    equal_nan: bool = True,

    msg: str = "",

) -> None:

    

    if not isinstance(actual, torch.Tensor):

        actual = torch.tensor(actual)

    if not isinstance(expected, torch.Tensor):

        expected = torch.tensor(expected, dtype=actual.dtype)



    if rtol is None and atol is None:

        rtol, atol = default_tolerances(

            actual,

            expected,

            dtype_precisions={

                torch.float16: (1e-3, 1e-3),

                torch.float32: (1e-4, 1e-5),

                torch.float64: (1e-5, 1e-8),

            },

        )



    torch.testing.assert_close(

        actual,

        expected,

        rtol=rtol,

        atol=atol,

        equal_nan=equal_nan,

        check_device=True,

        check_dtype=False,

        check_stride=False,

        msg=msg or None,

    )

