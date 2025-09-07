                                          



import sys

import torch

import numpy as np

import inspect

import functools

import pprint

import pickle

import collections

import unittest

import os



from torch.testing._internal.common_utils import TestCase, run_tests, TEST_WITH_CROSSREF

from torch.overrides import (

    handle_torch_function,

    has_torch_function,

    get_ignored_functions,

    get_overridable_functions,

    get_testing_overrides,

    resolve_name,

    is_tensor_method_or_property,

    TorchFunctionMode,

    _get_current_function_mode,

    _get_current_function_mode_stack,

    BaseTorchFunctionMode

)

from torch.utils._mode_utils import all_same_mode

from torch.utils._pytree import tree_map



Tensor = torch.Tensor



if os.getenv("ATEN_CPU_CAPABILITY") in ("default", "avx2"):

                                       

    print(

        "Skipping due to failing when cuda build runs on non cuda machine, "

        + "see https://github.com/pytorch/pytorch/pull/150059 for example"

    )

    sys.exit()



                                                                     

                                                                       

                                                                  

                                                                      

                                                                      

                                                             



def foo(a, b, c=None):

    

    if has_torch_function((a, b, c)):

        return handle_torch_function(foo, (a, b, c), a, b, c=c)

    if c:

        return a + b + c

    return a + b



def bar(a):

    

    if has_torch_function((a,)):

        return handle_torch_function(bar, (a,), a)

    return a



def baz(a, b):

    

    if has_torch_function((a, b)):

        return handle_torch_function(baz, (a, b), a, b)

    return a + b



def quux(a):

    

    if has_torch_function((a,)):

        return handle_torch_function(quux, (a,), a)

    return a



                                                     

                                                                    

                                                                   

                                                                   

                                                        

                                                                

                                                                         

                                       

HANDLED_FUNCTIONS_DIAGONAL = {}



def implements_diagonal(torch_function):

    

    @functools.wraps(torch_function)

    def decorator(func):

        HANDLED_FUNCTIONS_DIAGONAL[torch_function] = func

        return func

    return decorator



class DiagonalTensor:

    

                                                                    

                                                                      

                                        

    handled_functions = HANDLED_FUNCTIONS_DIAGONAL



    def __init__(self, N, value):

        self._N = N

        self._i = value



    def __repr__(self):

        return f"DiagonalTensor(N={self._N}, value={self._i})"



    def __array__(self):

        return self._i * np.eye(self._N)



    def tensor(self):

        return self._i * torch.eye(self._N)



    @classmethod

    def __torch_function__(cls, func, types, args=(), kwargs=None):

        if kwargs is None:

            kwargs = {}

        if func not in cls.handled_functions:

            return NotImplemented

        return cls.handled_functions[func](*args, **kwargs)



    def __eq__(self, other):

        return type(other) is type(self) and self._N == other._N and self._i == other._i



@implements_diagonal(torch.mean)

def mean(mat):

    return float(mat._i) / mat._N



@implements_diagonal(torch.mm)

def diagonal_mm(mat1, mat2):

    return 0



@implements_diagonal(torch.div)

def diagonal_div(input, other, out=None):

    return -1



@implements_diagonal(torch.add)

def add(mat1, mat2):

    raise ValueError



@implements_diagonal(foo)

def diagonal_foo(a, b, c=None):

    return -1



@implements_diagonal(bar)

def diagonal_bar(a):

    return -1



@implements_diagonal(quux)

def diagonal_quux(a):

    raise ValueError



                                                                       

HANDLED_FUNCTIONS_SUB = {}



def implements_sub(torch_function):

    

    @functools.wraps(torch_function)

    def decorator(func):

        HANDLED_FUNCTIONS_SUB[torch_function] = func

        return func

    return decorator



class SubTensor(torch.Tensor):

    

    @classmethod

    def __torch_function__(cls, func, types, args=(), kwargs=None):

        if kwargs is None:

            kwargs = {}



        if func not in HANDLED_FUNCTIONS_SUB:

            return NotImplemented

        return HANDLED_FUNCTIONS_SUB[func](*args, **kwargs)



class SubTensor2(torch.Tensor):

    pass



class SubSubTensor2(SubTensor2):

    pass



class SubTensor3(torch.Tensor):

    pass



@implements_sub(torch.mean)

def sub_mean(mat):

    return 0



@implements_sub(torch.mm)

def sub_mm(mat1, mat2):

    return -1



@implements_sub(bar)

def sub_bar(mat):

    return 1



@implements_sub(torch.div)

def sub_div(input, other, out=None):

    return NotImplemented



                                                                               

HANDLED_FUNCTIONS_SUB_DIAGONAL = {}



def implements_sub_diagonal(torch_function):

    

    @functools.wraps(torch_function)

    def decorator(func):

        HANDLED_FUNCTIONS_SUB_DIAGONAL[torch_function] = func

        return func

    return decorator



class SubDiagonalTensor(DiagonalTensor):

    

    handled_functions = HANDLED_FUNCTIONS_SUB_DIAGONAL



    def __repr__(self):

        return f"SubDiagonalTensor(N={self._N}, value={self._i})"





@implements_sub_diagonal(torch.mean)

def sub_diagonal_mean(mat):

    return 10 * float(mat._i) / mat._N



@implements_sub_diagonal(bar)

def sub_diagonal_bar(mat):

    return 0



@implements_sub_diagonal(torch.mm)

def sub_diagonal_mm(mat1, mat2):

    return 1



@implements_sub_diagonal(torch.div)

def sub_diagonal_div(input, other, out=None):

    return NotImplemented



@implements_sub_diagonal(foo)

def sub_diagonal_foo(a, b, c=None):

    return NotImplemented



                                                                               

HANDLED_FUNCTIONS_TENSOR_LIKE = {}





                          

                                                                             

                                                                          

                           

WRAPPED_TRIGGERED_IMPLS = {}





def triggered_wrapper(f):

    @functools.wraps(f)

    def wrapped(*args, **kwargs):

        wrapped._triggered = True

        return f(*args, **kwargs)



    wrapped._triggered = False

    return wrapped



def implements_tensor_like(torch_function):

    

    @functools.wraps(torch_function)

    def decorator(func):

        HANDLED_FUNCTIONS_TENSOR_LIKE[torch_function] = func

        return func

    return decorator



def generate_tensor_like_torch_implementations():

    untested_funcs = []

    testing_overrides = get_testing_overrides()

                                                                      

                                                                         

                                                                         

                                                                       

                                                                           

                                                                

    testing_ignore = {"sample_functional", "autocast"}

    for namespace, funcs in get_overridable_functions().items():

        for func in funcs:

            if func not in testing_overrides and func.__name__ not in testing_ignore:

                untested_funcs.append(f"{namespace}.{func.__name__}")

    msg = (

        "The following functions are not tested for __torch_function__ "

        "support, please ensure there is an entry in the dict returned by "

        "torch.overrides.get_testing_overrides for this function or if a "

        "__torch_function__ override does not make sense, add an entry to "

        "the tuple returned by torch._overrides.get_ignored_functions.\n\n{}"

    )

    assert len(untested_funcs) == 0, msg.format(pprint.pformat(untested_funcs))

    for func, override in testing_overrides.items():

                                                                          

                             

        wrapped = triggered_wrapper(override)

                                        

        WRAPPED_TRIGGERED_IMPLS[func] = wrapped

        if is_tensor_method_or_property(func):

            implements_sub(func)(wrapped)

        else:

            implements_tensor_like(func)(wrapped)



generate_tensor_like_torch_implementations()



class TensorLike:

    

    @classmethod

    def __torch_function__(cls, func, types, args=(), kwargs=None):

        if kwargs is None:

            kwargs = {}



        if func not in HANDLED_FUNCTIONS_TENSOR_LIKE:

            return NotImplemented

                                                                          

        return HANDLED_FUNCTIONS_TENSOR_LIKE[func](*args, **kwargs)



class TestTorchFunctionOverride(TestCase):

    def test_dtype_override(self):

        class MyDtype:

            def __torch_function__(self, *args, **kwargs):

                return 4



        self.assertEqual(torch.empty(4).view(MyDtype()), 4)



    def test_mean_semantics(self):

        

        t1 = DiagonalTensor(5, 2)

        t2 = SubTensor([[1, 2], [1, 2]])

        t3 = SubDiagonalTensor(5, 2)

        self.assertEqual(torch.mean(t1), 0.4)

        self.assertEqual(bar(t1), -1)

        self.assertEqual(torch.mean(t2), 0)

        self.assertEqual(bar(t2), 1)

        self.assertEqual(torch.mean(t3), 4.0)

        self.assertEqual(bar(t3), 0)



    def test_has_torch_function_non_sequence(self):

        with self.assertRaisesRegex(TypeError, "expected a sequence"):

            has_torch_function(object())



    def test_mm_semantics(self):

        

        t1 = DiagonalTensor(5, 2)

        t2 = torch.eye(5) * 2

        t3 = SubTensor([[1, 2], [1, 2]])

        t4 = SubDiagonalTensor(5, 2)

                                                                        

        self.assertEqual(torch.mm(t1, t1), 0)

                                                                        

        self.assertEqual(torch.mm(t1, t2), 0)

        self.assertEqual(torch.mm(t2, t1), 0)

                                                              

        self.assertEqual(torch.mm(t3, t3), -1)

                                                                    

        self.assertEqual(torch.mm(t3, t2), -1)

        self.assertEqual(torch.mm(t2, t3), -1)

                                                                          

                                                 

        self.assertEqual(torch.mm(t3, t1), -1)

        self.assertEqual(torch.mm(t1, t3), 0)

                                                                      

                                                                

        self.assertEqual(torch.mm(t4, t4), 1)

        self.assertEqual(torch.mm(t4, t1), 1)

        self.assertEqual(torch.mm(t1, t4), 1)

        self.assertEqual(torch.mm(t4, t2), 1)

        self.assertEqual(torch.mm(t2, t4), 1)

        self.assertEqual(torch.mm(t3, t4), -1)

        self.assertEqual(torch.mm(t4, t3), 1)



    def test_precedence_semantics(self):

        

                                                                    

                                                                    

                                                     

        t1 = DiagonalTensor(5, 2)

        t2 = SubDiagonalTensor(5, 2)

        self.assertEqual(torch.div(t1, t2), -1)

        self.assertEqual(torch.div(t2, t1), -1)

        self.assertEqual(foo(t1, t2), -1)

        self.assertEqual(foo(t2, t1), -1)



                                                                        

                                                                        

                    

        t3 = SubTensor([[1, 2], [1, 2]])

        self.assertEqual(torch.div(t1, t3), -1)

        self.assertEqual(torch.div(t3, t1), -1)

        self.assertEqual(foo(t1, t3), -1)

        self.assertEqual(foo(t3, t1), -1)



                                                                  

                                                          

                                           

        with self.assertRaises(TypeError):

            torch.div(t2, t3)

        with self.assertRaises(TypeError):

            torch.div(t3, t2)

        with self.assertRaises(TypeError):

            foo(t2, t3)

        with self.assertRaises(TypeError):

            foo(t3, t2)



                                                                        

                                                                       

        with self.assertRaises(TypeError):

            torch.mul(t1, t1)

        with self.assertRaises(TypeError):

            torch.mul(t1, t2)

        with self.assertRaises(TypeError):

            torch.mul(t1, t3)

        with self.assertRaises(TypeError):

            torch.mul(t2, t1)

        with self.assertRaises(TypeError):

            torch.mul(t2, t2)

        with self.assertRaises(TypeError):

            torch.mul(t2, t3)

        with self.assertRaises(TypeError):

            torch.mul(t3, t1)

        with self.assertRaises(TypeError):

            torch.mul(t3, t2)

        with self.assertRaises(TypeError):

            torch.mul(t3, t3)

        with self.assertRaises(TypeError):

            baz(t1, t1)

        with self.assertRaises(TypeError):

            baz(t1, t2)

        with self.assertRaises(TypeError):

            baz(t1, t3)

        with self.assertRaises(TypeError):

            baz(t2, t1)

        with self.assertRaises(TypeError):

            baz(t2, t2)

        with self.assertRaises(TypeError):

            baz(t2, t3)

        with self.assertRaises(TypeError):

            baz(t3, t1)

        with self.assertRaises(TypeError):

            baz(t3, t2)

        with self.assertRaises(TypeError):

            baz(t3, t3)



    def test_user_implementation_raises(self):

        

        t1 = DiagonalTensor(5, 2)

        t2 = DiagonalTensor(5, 2)

        with self.assertRaises(ValueError):

            torch.add(t1, t2)

        with self.assertRaises(ValueError):

            quux(t1)



    def test_tensor_subclass_propagation(self):

        

        t1 = torch.tensor([5])

        t2 = torch.tensor([6])



        s1 = SubTensor2([5])

        s2 = SubTensor2([6])



        ss1 = SubSubTensor2([5])

        ss2 = SubSubTensor2([6])



        sn1 = SubTensor3([5])

        sn2 = SubTensor3([6])



                                                              

        self.assertTrue(isinstance(s1 + t2, SubTensor2))

        self.assertTrue(isinstance(t1 + s2, SubTensor2))

        self.assertTrue(isinstance(s1 + s2, SubTensor2))



                                         

        self.assertTrue(isinstance(s1[0], SubTensor2))



                                              

        self.assertTrue(isinstance(ss1 + ss2, SubSubTensor2))

        self.assertTrue(isinstance(ss1 + s2, SubSubTensor2))

        self.assertTrue(isinstance(s1 + ss2, SubSubTensor2))

        self.assertTrue(isinstance(ss1 + ss2, SubSubTensor2))

        self.assertTrue(isinstance(ss1 + t2, SubSubTensor2))

        self.assertTrue(isinstance(t1 + ss2, SubSubTensor2))

        self.assertTrue(isinstance(ss1[0], SubSubTensor2))



                                                         

        with self.assertRaises(TypeError):

            s1 + sn2

        with self.assertRaises(TypeError):

            sn1 + s2



    def test_base(self):

                                                            

        class DummyTensor(torch.Tensor):

            pass



        a = torch.ones(1)

        c = DummyTensor(a)

        self.assertTrue(c._is_view())

        self.assertTrue(c._base is a)



    def test_grad(self):

                                                                           

                                                                        

                                                                       

                      

         

                                                                         

                                                                     

                                                                              



        class Dummy:

            @classmethod

            def __torch_function__(cls, func, types, args=(), kwargs=None):

                inputs, outputs = args

                self.assertEqual(inputs, (x,))

                self.assertEqual(outputs, (x,))

                return -1



        x = Dummy()

        self.assertEqual(torch.autograd.grad(x, x), -1)



    def test_pow_rpow(self):

        class NothingImplemented(torch.Tensor):

            @classmethod

            def __torch_function__(cls, func, types, args=(), kwargs=None):

                return NotImplemented



        class RPowOnly(torch.Tensor):

            @classmethod

            def __torch_function__(cls, func, types, args=(), kwargs=None):

                if func is torch.Tensor.__rpow__:

                    return -1

                return NotImplemented



        self.assertEqual(NothingImplemented() ** RPowOnly(), -1)





def generate_tensor_like_override_tests(cls):

    from torch.testing._internal.generated.annotated_fn_args import annotated_args



    def test_generator(func, override):

                                                                   

        if is_tensor_method_or_property(func):

                                                      

            def instance_gen():

                return SubTensor([5])

        else:

                                    

            def instance_gen():

                return TensorLike()



                                                                                 

                                                                                            

                                                                                 

                                                                                 

                                                                        

                                                         

        kwargs = {}

        if hasattr(func, "__name__") and "linalg_solve_triangular" in func.__name__:

            kwargs = {"upper": True}



        func_args = []

        is_method = is_tensor_method_or_property(func)



        def _simple_type_parser(func, arg_name, arg_type):

                                                                          

            if arg_type == "Tensor":

                return instance_gen()

            elif arg_type == "TensorList" or arg_type == "ITensorListRef":

                return [instance_gen(), instance_gen()]

            elif arg_type == "c10::List<::std::optional<Tensor>>":

                return [instance_gen(), instance_gen()]

            elif arg_type == "IntArrayRef" or arg_type == "SymIntArrayRef":

                size = arg.get("size", 2)

                if size == 1:

                    return 1

                else:

                    return [1] * size

            elif arg_type == "Scalar":

                return 3.5

            elif arg_type == "bool":

                return False

            elif arg_type == "Dimname":

                return ""

            elif arg_type == "DimnameList":

                return [""]

            elif arg_type.startswith("int"):

                return 0

            elif arg_type in {"Stream"}:

                return torch.Stream()

            elif arg_type.startswith("float") or arg_type == "double":

                return 1.0

            elif arg_type in {"Generator", "MemoryFormat", "TensorOptions"}:

                return None

            elif arg_type == "ScalarType":

                return torch.float32

            elif arg_type == "c10::string_view":

                return ""

            elif arg_type in ("std::string_view", "::std::string_view"):

                return ""

            elif arg_type == "SymInt":

                                                   

                return 1

            else:

                raise RuntimeError(

                    f"Unsupported argument type {arg_type} for {arg_name} of function {func}"

                )



                                                                   

        if func is torch.sym_sum:

            func_args.append([TensorLike(), TensorLike()])

        elif func in annotated_args:

            for arg in annotated_args[func]:

                                                                              

                t = arg["simple_type"]

                t = t.removesuffix("?")

                if t == "Tensor" and is_method and arg["name"] == "self":

                                                        

                    func = func.__get__(instance_gen())

                    continue

                arg_to_add = _simple_type_parser(func, arg["name"], t)

                if "is_kwarg_only" in arg and arg["is_kwarg_only"] == str(True):

                    kwargs[arg["name"]] = arg_to_add

                else:

                    func_args.append(arg_to_add)

        else:

            args = inspect.getfullargspec(override)

            try:

                func_args = inspect.getfullargspec(func)

                                                 

                func_args = type(func_args)(**{**func_args, 'annotations': None})

                if func_args != args:

                    raise RuntimeError(f"Override for {func} doesn't match its argspec.\n"

                                       + f"Original: {inspect.signature(func)}\n"

                                       + f"Override: {inspect.signature(override)}")

            except TypeError:

                pass

            nargs = len(args.args)

            if args.defaults is not None:

                nargs -= len(args.defaults)

            func_args = [instance_gen() for _ in range(nargs)]

            if args.varargs is not None:

                func_args += [instance_gen(), instance_gen()]



        def test(self):

            ret = func(*func_args, **kwargs)

                                                                                      

                                                                                 

                                                                

                                           

            if not is_method or ret is None:

                self.assertTrue(WRAPPED_TRIGGERED_IMPLS[func]._triggered)

                return



            self.assertEqual(ret, -1)



        return test



    for func, override in get_testing_overrides().items():

        test_method = test_generator(func, override)

        if func.__name__ == "__get__":

                                          

                                                         

                                                             

                                                     

                                                              

                                                                



                                                    

            module = getattr(

                func.__self__,

                "__qualname__",

                None

            )



                                                        

            if module is None:

                module = "Tensor." + func.__self__.fget.__name__



                                                                          

                                                          

        elif is_tensor_method_or_property(func):

            module = "Tensor"

        else:

            module = func.__module__

        if module:

            name = 'test_{}_{}'.format(module.replace('.', '_'), func.__name__)

        else:

            name = f'test_{func.__name__}'

        test_method.__name__ = name

        setattr(cls, name, test_method)



generate_tensor_like_override_tests(TestTorchFunctionOverride)



class Wrapper:

    

    def __init__(self, data):

        self.__dict__["_data"] = data

        self.__dict__["used_attrs"] = set()

        self.__dict__["used_calls"] = set()



    def __getattr__(self, name):

        if name in self.__dict__:

            return self.__dict__[name]

        self.used_attrs.add(name)



        val = getattr(self._data, name)



                          

        if not isinstance(val, torch.device) and callable(val):

            c = getattr(type(self._data), name)

                                                                   

            if c is val:

                return lambda *a, **kw: wrap(self.__torch_function__(c, (Wrapper,), args=a, kwargs=kw))

                                           

            return lambda *a, **kw: wrap(self.__torch_function__(c, (Wrapper,), args=(self,) + a, kwargs=kw))



        return wrap(val)



    def __setattr__(self, name, value):

        if name in self.__dict__:

            self.__dict__[name] = value



        self.used_attrs.add(name)

        setattr(self._data, name, unwrap(value))



    def __setitem__(self, key, value):

        self._data[unwrap(key)] = unwrap(value)



    def __getitem__(self, key):

        return wrap(self._data[unwrap(key)])



    @classmethod

    def __torch_function__(cls, func, types, args=(), kwargs=None):

        if kwargs is None:

            kwargs = {}

                                                         

        args_of_this_cls = []

        for a in args:

            if isinstance(a, cls):

                args_of_this_cls.append(a)

            elif isinstance(a, collections.abc.Sequence):

                args_of_this_cls.extend(el for el in a if isinstance(el, cls))

        assert len(args_of_this_cls) > 0

        for a in args_of_this_cls:

            a.used_calls.add(func)

        args = unwrap(tuple(args))

        kwargs = {k: unwrap(v) for k, v in kwargs.items()}



        return wrap(func(*args, **kwargs))



    def __add__(self, other):

        return self.__torch_function__(torch.add, (Wrapper,), (self, other))



    def __mul__(self, other):

        return self.__torch_function__(torch.mul, (Wrapper,), (self, other))



    def __sub__(self, other):

        return self.__torch_function__(torch.sub, (Wrapper,), (self, other))



    def __truediv__(self, other):

        return self.__torch_function__(torch.true_divide, (Wrapper,), (self, other))



    def __floordiv__(self, other):

        return self.__torch_function__(torch.floor_divide, (Wrapper,), (self, other))



    def __ge__(self, other):

        return self.__torch_function__(torch.ge, (Wrapper,), (self, other))



    def __gt__(self, other):

        return self.__torch_function__(torch.gt, (Wrapper,), (self, other))



    def __lt__(self, other):

        return self.__torch_function__(torch.lt, (Wrapper,), (self, other))



    def __le__(self, other):

        return self.__torch_function__(torch.le, (Wrapper,), (self, other))



    def __eq__(self, other):

        return self.__torch_function__(torch.eq, (Wrapper,), (self, other))



    def __ne__(self, other):

        return self.__torch_function__(torch.ne, (Wrapper,), (self, other))



    def __bool__(self):

        return self.__torch_function__(torch.Tensor.__bool__, (Wrapper,), (self,))



    def __int__(self):

        return self.__torch_function__(torch.Tensor.__int__, (Wrapper,), (self,))



    def __len__(self):

        return len(self._data)





                            

def unwrap(v):

    if type(v) in {tuple, list}:

        return type(v)(unwrap(vi) for vi in v)



    return v._data if isinstance(v, Wrapper) else v



                          

def wrap(v):

    if type(v) in {tuple, list}:

        return type(v)(wrap(vi) for vi in v)



    return Wrapper(v) if isinstance(v, torch.Tensor) else v



class TestEinsumOverride(TestCase):

    

    def test_wrapper(self):

        x = Wrapper(torch.randn(5))

        y = Wrapper(torch.randn(4))

        self.assertEqual(torch.einsum('i,j->ij', x, y)._data,

                         torch.ger(x, y)._data)



                                                           

        a = Wrapper(torch.randn(2, 3))

        b = Wrapper(torch.randn(5, 3, 7))

        c = Wrapper(torch.randn(2, 7))

        self.assertEqual(torch.einsum('ik,jkl,il->ij', [a, b, c])._data,

                         torch.nn.functional.bilinear(a, c, b)._data)



class TestGradCheckOverride(TestCase):

    

    def test_gradcheck(self):

        from torch.testing._internal.common_utils import gradcheck, gradgradcheck



        def run_test(fast_mode):

            a = wrap(torch.tensor(5.0, dtype=torch.double))

            b = wrap(torch.tensor(6.0, dtype=torch.double))



            a.requires_grad = True

            b.requires_grad = True



            gradcheck(torch.add, (a, b), raise_exception=False, check_batched_grad=False, fast_mode=fast_mode)

            gradgradcheck(torch.add, (a, b), raise_exception=False, check_batched_grad=False, fast_mode=fast_mode)



            total_used_attrs = a.used_attrs.union(b.used_attrs)

            total_used_calls = a.used_calls.union(b.used_calls)



                                                                   

                                                                   

                                                                      

                           

            expected_used_attrs = {

                'data',

                'dtype',

                'is_floating_point',

                'is_sparse',

                'layout',

                'new_zeros',

                'numel',

                'requires_grad',

                'requires_grad_',

                'size',

                'stride',

            }

            if fast_mode:

                expected_used_attrs.add('is_complex')

                expected_used_attrs.add('device')

            self.assertEqual(expected_used_attrs, total_used_attrs)



            expected_used_calls = {

                torch.Tensor.new_zeros,

                torch.Tensor.size,

                torch.Tensor.is_floating_point,

                torch.Tensor.numel,

                torch.Tensor.stride,

                torch.Tensor.requires_grad_,

                torch.autograd.grad,

                torch.add,

            }

            if fast_mode:

                expected_used_calls.add(torch.Tensor.is_complex)

            self.assertEqual(expected_used_calls, total_used_calls)

        run_test(fast_mode=True)

        run_test(fast_mode=False)



class TestNamedTuple(TestCase):

    

    def test_max(self):

        x = torch.tensor([1, 2])

        xs = x.as_subclass(SubTensor2)

        r = torch.max(x, dim=0)

        rs = torch.max(xs, dim=0)

        self.assertEqual(type(r), type(rs))

        self.assertEqual(r, rs)



class TestGradNewOnesOverride(TestCase):

    

    def test_newones(self):

        t = torch.tensor([1, 2]).as_subclass(SubTensor2)

        n = t.new_ones((1, 2))

        self.assertEqual(type(n), SubTensor2)



class TestPickle(TestCase):

    

    def test_pickle(self):

        t = torch.tensor([1]).as_subclass(SubTensor2)

        t.abcd = "e"

        t2 = pickle.loads(pickle.dumps(t))

        self.assertIs(type(t2), SubTensor2)

        self.assertEqual(t2.abcd, "e")



class TestBroadcastAllOverride(TestCase):

    

    def test_broadcast_all(self):

        from torch.distributions.utils import broadcast_all

        a = torch.tensor([1.2, 3.4, 5.6])

        a_w = Wrapper(a)

        b = torch.tensor(5.0)

        b_w = Wrapper(b)

        c = torch.tensor([5.0, 5.0, 5.0])



        o_1 = broadcast_all(a_w, b_w)

        self.assertTrue(isinstance(o_1[0], Wrapper))

        self.assertTrue(isinstance(o_1[1], Wrapper))

        self.assertEqual(o_1[0]._data, a)

        self.assertEqual(o_1[1]._data, c)



        o_2 = broadcast_all(a_w, b)

        self.assertTrue(isinstance(o_2[0], Wrapper))

        self.assertTrue(isinstance(o_2[1], Wrapper))

        self.assertEqual(o_2[0]._data, a)

        self.assertEqual(o_2[1]._data, c)



class TestWrapTorchFunction(TestCase):

    def test_wrap_torch_function(self):

        class A:

            @classmethod

            def __torch_function__(cls, func, types, args, kwargs):

                return -1



        def dispatcher(a):

            return (a,)



        @torch.overrides.wrap_torch_function(dispatcher)

        def f(a):

            return a



        self.assertEqual(f(A()), -1)



class TestIndexing(TestCase):

    

    def test_getitem(self):

        class A:

            @classmethod

            def __torch_function__(cls, func, types, args, kwargs=None):

                return -1



        t = torch.tensor([5])

        self.assertEqual(t[A()], -1)

        self.assertEqual(t, torch.tensor([5]))



    def test_getitem_subclass(self):

        class A(torch.Tensor):

            @classmethod

            def __torch_function__(cls, func, types, args, kwargs=None):

                return -1



        t = torch.tensor([5])

        self.assertEqual(t[A()], -1)

        self.assertEqual(t[5, A()], -1)

        self.assertEqual(t, torch.tensor([5]))



    def test_setitem(self):

        triggered = set()



        class A:

            @classmethod

            def __torch_function__(cls, func, types, args, kwargs=None):

                triggered.add(func)

                return -1



        t = torch.tensor([5])

        t[A()] = 1

        t[5, A()] = 1

        self.assertIn(Tensor.__setitem__, triggered)

        self.assertEqual(t, torch.tensor([5]))



    def test_setitem_val(self):

        triggered = set()



        class A:

            @classmethod

            def __torch_function__(cls, func, types, args, kwargs=None):

                triggered.add(func)

                return -1



        t = torch.tensor([5])

        t[0] = A()

        self.assertIn(Tensor.__setitem__, triggered)

        self.assertEqual(t, torch.tensor([5]))



    def test_setitem_subclass(self):

        triggered = set()



        class A(torch.Tensor):

            @classmethod

            def __torch_function__(cls, func, types, args, kwargs=None):

                triggered.add(func)

                return -1



        t = torch.tensor([5])

        t[A()] = 1

        t[5, A()] = 1

        self.assertIn(Tensor.__setitem__, triggered)

        self.assertEqual(t, torch.tensor([5]))





class TestIterator(TestCase):

                                  

    def test_iterator(self):

        t = torch.tensor([5, 6, 7]).as_subclass(SubTensor2)

        it = iter(t)

        self.assertIs(type(next(it)), SubTensor2)

        self.assertIs(type(next(it)), SubTensor2)

        self.assertIs(type(next(it)), SubTensor2)





class TestRNN(TestCase):

                                  

    def test_rnn(self):

        model = torch.nn.RNN(10, 20, 2)

        input = Wrapper(torch.randn(1, 5, 10))

        model(input)





class TestDisabledTorchFunction(TestCase):

                                  

    def test_parameter_does_not_prevent_dispatch(self):

        class MyTensor:

            @classmethod

            def __torch_function__(cls, func, types, args=(), kwargs=None):

                return "called"



        t1 = MyTensor()

        t2 = torch.nn.Parameter(torch.rand(2, 2))

        self.assertEqual(torch.add(t2, t1), "called")



        inp = torch.rand(10, 10)

        self.assertEqual(torch.nn.functional.linear(inp, t1, t2), "called")

        self.assertEqual(torch.nn.functional.linear(inp, t2, t1), "called")



class TestResolveName(TestCase):

    def test_resolve_name(self):

        for cs in get_overridable_functions().values():

            for c in cs:

                self.assertEqual(

                    eval(torch.overrides.resolve_name(c)),

                    c,

                    msg=f"{c}, {torch.overrides.resolve_name(c)}"

                )



class TestTorchFunctionWarning(TestCase):

    def test_warn_on_invalid_torch_function_standalone_class(self):

        class StandaloneTorchFunctionClass:

            def __torch_function__(self, *args, **kwargs):

                pass

        a = StandaloneTorchFunctionClass()

        with self.assertWarnsRegex(DeprecationWarning, "as a plain method is deprecated"):

                                                                     

            torch.nn.functional.dropout(a)

        with self.assertWarnsRegex(UserWarning, "as a plain method is deprecated"):

                                                         

            torch.abs(a)



    def test_warn_on_invalid_torch_function_tensor_subclass(self):

        class TensorSubclassTorchFunctionClass(torch.Tensor):

            def __torch_function__(self, *args, **kwargs):

                pass

        b = TensorSubclassTorchFunctionClass()

        with self.assertWarnsRegex(DeprecationWarning, "as a plain method is deprecated"):

                                                                     

            torch.nn.functional.dropout(b)

        with self.assertWarnsRegex(UserWarning, "as a plain method is deprecated"):

                                                         

            torch.abs(b)



class TestDisabledUserWarnings(TestCase):

    def test_no_implicit_user_warning_for_deprecated_functions(self):

        self.assertNotWarn(get_ignored_functions)

        self.assertNotWarn(get_testing_overrides)

        self.assertNotWarn(get_overridable_functions)

        self.assertNotWarn(lambda: resolve_name(torch.Tensor.add))

        self.assertNotWarn(lambda: is_tensor_method_or_property(torch.Tensor.add))



@unittest.skipIf(TEST_WITH_CROSSREF, "not run with crossref")

class TestTorchFunctionMode(TestCase):

    def test_basic(self):

        class A(TorchFunctionMode):

            def __torch_function__(self, *args, **kwargs):

                return -1

                                                   

        x = torch.randn(1)

        with A():

            self.assertEqual(torch.randn(3), -1)

            self.assertEqual(torch.add(x, x), -1)

            self.assertEqual(torch.split(None, [2]), -1)               

            self.assertEqual(bar(x), -1)



    def test_factory_override(self):

        class A(TorchFunctionMode):

            def __torch_function__(self, *args, **kwargs):

                return -1



        with A():

            self.assertEqual(torch.tensor([1]), -1)

            self.assertEqual(torch.sparse_coo_tensor(1, 1, 1), -1)

            self.assertEqual(torch.sparse_csr_tensor(1, 1, 1), -1)

            self.assertEqual(torch.sparse_coo_tensor(1, 1, (1, 1), check_invariants=False), -1)

            self.assertEqual(torch.sparse_csr_tensor(1, 1, 1, (1, 1), check_invariants=False), -1)

            self.assertEqual(torch.as_tensor([1]), -1)



    def test_modes_handle_first(self):

        class A(TorchFunctionMode):

            def __torch_function__(self, *args, **kwargs):

                return -40



        x = SubTensor()

        with A():

            self.assertEqual(torch.neg(x), -40)

            self.assertEqual(torch.mean(x), -40)

            self.assertEqual(torch.mm(x, x), -40)

            self.assertEqual(bar(x), -40)



    def test_modes_return_notimplemented(self):

        class MyMode(TorchFunctionMode):

            def __torch_function__(self, *args, **kwargs):

                return NotImplemented



        x = SubTensor()

        with MyMode():

            self.assertEqual(torch.mean(x), 0)

            self.assertEqual(torch.mm(x, x), -1)

            self.assertEqual(bar(x), 1)

            self.assertRaisesRegex(

                TypeError, r'SubTensor',

                lambda: self.assertEqual(torch.max(x, x)))



    def test_with_mode(self):

        class ErrorA(RuntimeError):

            pass



        class A(TorchFunctionMode):

            def __torch_function__(self, *args, **kwargs):

                raise ErrorA



        with self.assertRaises(ErrorA):

            with A():

                torch.empty([])



    def test_with_mode_created_separately(self):

        class ErrorA(RuntimeError):

            pass



        class A(TorchFunctionMode):

            def __torch_function__(self, *args, **kwargs):

                raise ErrorA



        x = A()

        with self.assertRaises(ErrorA):

            with x:

                torch.empty([])



    def test_with_nested_modes(self):

        out = []



        class A(TorchFunctionMode):

            def __init__(self, msg):

                self.msg = msg



            def __torch_function__(self, func, _, args=(), kwargs=None):

                if kwargs is None:

                    kwargs = {}

                out.append(self.msg)

                return func(*args, **kwargs)



        with A("layer1"):

            with A("layer2"):

                torch.empty([])



        self.assertEqual(out, ["layer2", "layer1"])



    def test_nested_same_mode(self):

        out = []



        class A(TorchFunctionMode):

            def __init__(self, msg):

                self.msg = msg



            def __torch_function__(self, func, _, args=(), kwargs=None):

                if kwargs is None:

                    kwargs = {}

                out.append(self.msg)

                return func(*args, **kwargs)



        with A("layer1") as a:

            with a:

                torch.empty([])



        self.assertEqual(out, ["layer1", "layer1"])



    def test_error_using_class_method_on_mode(self):

        class A(TorchFunctionMode):

            @classmethod

            def __torch_function__(cls, func, _, args=(), kwargs=None):

                return func(args, kwargs)



        x = torch.tensor(5.)

        with self.assertRaisesRegex(RuntimeError, "classmethod is not supported, please make it a plain method"):

            with A():

                x + x



    def test_restacking_with_ancestor(self):

        class A(TorchFunctionMode):

            pass



        with A():

            with A() as x:

                pass



        with x:

            pass



    def test_get_cur_mode(self):

        class A(TorchFunctionMode):

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):

                pass



        with A() as mode1:

            self.assertEqual(_get_current_function_mode(), mode1)



        with mode1:

            with A() as mode2:

                self.assertEqual(_get_current_function_mode(), mode2)





    def test_get_mode_stack(self):

        class A(TorchFunctionMode):

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):

                pass



        self.assertEqual(_get_current_function_mode_stack(), [])



        with A() as mode1:

            self.assertEqual(_get_current_function_mode_stack(), [mode1])



        with mode1:

            with A() as mode2:

                self.assertEqual(_get_current_function_mode_stack(), [mode1, mode2])



    def test_all_same_mode(self):

        class A(TorchFunctionMode):

            pass



        x = A()

        y = A()

        self.assertTrue(all_same_mode([x, x, x]))

        self.assertFalse(all_same_mode([x, None]))

        self.assertFalse(all_same_mode([x, y]))



    def test_nested_modes_with_python_has_torch_function(self):

        called = []



        class A(TorchFunctionMode):

            def __torch_function__(self, func, types, args=(), kwargs=None):

                called.append("A")

                kwargs = {} if kwargs is None else kwargs

                return func(*args, **kwargs)



        class B(TorchFunctionMode):

            def __torch_function__(self, func, types, args=(), kwargs=None):

                called.append("B")

                kwargs = {} if kwargs is None else kwargs

                return func(*args, **kwargs)



        x = torch.randn(3, 4)

        with A():

            with B():

                y = bar(x)



        self.assertEqual(y, x)

        self.assertEqual(called, ["B", "A"])





    def test_reentrant_mode_idiom(self):

        log = []



        class A(TorchFunctionMode):

            def __torch_function__(self, func, types, args=(), kwargs=None):

                if kwargs is None:

                    kwargs = {}

                log.append(func)

                if func is torch.sub:

                    with self:

                        input, other = args

                        assert not kwargs

                        return torch.add(input, other, alpha=-1)

                return func(*args, **kwargs)



        x = torch.randn(1)

        y = torch.randn(1)

        with A():

            torch.sub(x, y)

                                            

        self.assertEqual(log, [torch.sub, torch.add])



    def test_nn_parse_to(self):

                                                                           

                                              



        called = False



        class A(TorchFunctionMode):

            def __torch_function__(self, func, types, args=(), kwargs=None):

                nonlocal called

                if kwargs is None:

                    kwargs = {}

                called = True

                return func(*args, **kwargs)



        with A():

            torch._C._nn._parse_to('cpu')



        self.assertTrue(called)



    def test_getitem_call(self):

                                                                           

                                              



        called = False



        class A(TorchFunctionMode):

            def __torch_function__(self, func, types, args=(), kwargs=None):

                nonlocal called

                if kwargs is None:

                    kwargs = {}

                called = True

                return func(*args, **kwargs)



        a = torch.zeros(5)

        b = torch.tensor(0)

        with A():

            a[b]



        self.assertTrue(called)





    def test_distributions_bernoulli(self):

                                                                     

                                                                  

                                                                       

                        



        called = False



        class A(TorchFunctionMode):

            def __torch_function__(self, func, types, args=(), kwargs=None):

                nonlocal called

                if kwargs is None:

                    kwargs = {}

                called = True

                return func(*args, **kwargs)



        with A():

            torch.distributions.Bernoulli(0.3)



        self.assertTrue(called)



    def test_mode_notimplemented_loop(self):

                                                                         

                                                                     

                  



        called = 0



        class A(TorchFunctionMode):

            def __torch_function__(self, func, types, args=(), kwargs=None):

                nonlocal called

                if kwargs is None:

                    kwargs = {}

                called += 1

                                                                           

                                                                           

                                                                         

                                                                          

                                                                      

                if any(t is not torch.Tensor for t in types):

                    return NotImplemented

                else:

                    return func(*args, **kwargs)



        class B(torch.Tensor):

            pass



        b = B()



        with A():

            r = torch.neg(b)



        self.assertIs(type(r), B)

        self.assertEqual(called, 2)



        called = 0



        with A():

            r = bar(b)



        self.assertIs(type(r), B)

        self.assertEqual(called, 2)



    def test_disable_subclass_not_mode(self):

        called = False



        class A(TorchFunctionMode):

            def __torch_function__(self, func, types, args=(), kwargs=None):

                nonlocal called

                if kwargs is None:

                    kwargs = {}

                called = True

                return func(*args, **kwargs)



        class B(torch.Tensor):

            pass



        x = B(torch.randn(5))

        with A():

            with torch._C.DisableTorchFunctionSubclass():

                self.assertNotIsInstance(torch.sum(x), B)



        self.assertTrue(called)



    def test_disable_subclass_mode(self):

        called = False



        class A(TorchFunctionMode):

            def __torch_function__(self, func, types, args=(), kwargs=None):

                nonlocal called

                if kwargs is None:

                    kwargs = {}

                called = True

                return func(*args, **kwargs)



        class B(torch.Tensor):

            pass



        x = B(torch.randn(5))

        with A():

            with torch._C.DisableTorchFunction():

                self.assertNotIsInstance(torch.sum(x), B)



        self.assertFalse(called)



    def test_disable_enable_subclass(self):

        class A(torch.Tensor):

            pass



        x = A(torch.randn(5))

        with torch._C.DisableTorchFunctionSubclass():

            g = torch._C._EnableTorchFunction()

            try:

                self.assertIsInstance(torch.sum(x), A)

            finally:

                del g



    def test_disable_enable_torch_function_ctx(self):

        class A(torch.Tensor):

            pass



        x = A(torch.randn(5))

        with torch._C.DisableTorchFunction():

            with torch.overrides._enable_torch_function():

                self.assertIsInstance(torch.sum(x), A)



    def test_torch_function_all_disabled_api(self):

        from torch._C import _is_torch_function_all_disabled



        state = _is_torch_function_all_disabled()

        self.assertFalse(state)



        with torch._C.DisableTorchFunction():

            state = _is_torch_function_all_disabled()

            self.assertTrue(state)



        state = _is_torch_function_all_disabled()

        self.assertFalse(state)



        with torch._C.DisableTorchFunctionSubclass():

            state = _is_torch_function_all_disabled()

            self.assertFalse(state)





    def test_subclass_hash(self):

        class DiagTensor(torch.Tensor):

            def __init__(self, diag):

                self._diag = diag



            @classmethod

            def __torch_function__(cls, func, types, args=(), kwargs=None):

                kwargs = kwargs or {}



                def get_full_matrices(t):

                    if isinstance(t, DiagTensor):

                        return torch.diag_embed(t._diag)

                    else:

                        return t



                return func(*tree_map(get_full_matrices, args), **tree_map(get_full_matrices, kwargs))



        d = torch.rand(2)

        a = DiagTensor(d)



        self.assertEqual((a + 1), torch.diag_embed(d) + 1)



                                                                       

                                      

                                                                                      

                                                                                       

                                                                 

        s = set()

        s.add(a)

        s.add(DiagTensor(d))



    def test_custom_device_type(self):

        class CustomDeviceContext(TorchFunctionMode):



            def __torch_function__(self, func, types, args=(), kwargs=None):

                kwargs = kwargs or {}

                if func == torch.device:

                    if args and isinstance(args[0], int):

                        args = ("xla", args[0])

                    elif isinstance(kwargs.get('device'), int):

                        kwargs['device'] = f"xla:{kwargs.get('device')}"

                return func(*args, **kwargs)



        with CustomDeviceContext():

            d_args = torch.device(0)

            self.assertEqual(d_args.type, "xla")

            self.assertEqual(d_args.index, 0)

            d_kwargs = torch.device(device=0)

            self.assertEqual(d_kwargs.type, "xla")

            self.assertEqual(d_kwargs.index, 0)



    def test_device_context_semantics(self):

        from torch._C import _len_torch_function_stack

        from torch.utils._device import DeviceContext

        try:

            torch.set_default_device("cuda")



            def get_stack():

                return [torch._C._get_function_stack_at(i) for i in range(_len_torch_function_stack())]



            base_mode = BaseTorchFunctionMode()

            with base_mode:

                torch.set_default_device("cpu")

                stack = get_stack()

                self.assertIsInstance(stack[0], DeviceContext)

                self.assertEqual(stack[0].device, torch.device("cpu"))



            stack = get_stack()

            self.assertIsInstance(stack[0], DeviceContext)

            self.assertEqual(stack[0].device, torch.device("cpu"))

        finally:

            torch.set_default_device(None)











if __name__ == '__main__':

    run_tests()

