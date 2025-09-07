                     



"""
Utility function to facilitate testing.

"""



import contextlib

import gc

import operator

import os

import platform

import pprint

import re

import shutil

import sys

import warnings

from functools import wraps

from io import StringIO

from tempfile import mkdtemp, mkstemp

from warnings import WarningMessage



import torch._numpy as np

from torch._numpy import arange, asarray as asanyarray, empty, float32, intp, ndarray





__all__ = [

    "assert_equal",

    "assert_almost_equal",

    "assert_approx_equal",

    "assert_array_equal",

    "assert_array_less",

    "assert_string_equal",

    "assert_",

    "assert_array_almost_equal",

    "build_err_msg",

    "decorate_methods",

    "print_assert_equal",

    "verbose",

    "assert_",

    "assert_array_almost_equal_nulp",

    "assert_raises_regex",

    "assert_array_max_ulp",

    "assert_warns",

    "assert_no_warnings",

    "assert_allclose",

    "IgnoreException",

    "clear_and_catch_warnings",

    "temppath",

    "tempdir",

    "IS_PYPY",

    "HAS_REFCOUNT",

    "IS_WASM",

    "suppress_warnings",

    "assert_array_compare",

    "assert_no_gc_cycles",

    "break_cycles",

    "IS_PYSTON",

]





verbose = 0



IS_WASM = platform.machine() in ["wasm32", "wasm64"]

IS_PYPY = sys.implementation.name == "pypy"

IS_PYSTON = hasattr(sys, "pyston_version_info")

HAS_REFCOUNT = getattr(sys, "getrefcount", None) is not None and not IS_PYSTON





def assert_(val, msg=""):

    

    __tracebackhide__ = True                              

    if not val:

        try:

            smsg = msg()

        except TypeError:

            smsg = msg

        raise AssertionError(smsg)





def gisnan(x):

    return np.isnan(x)





def gisfinite(x):

    return np.isfinite(x)





def gisinf(x):

    return np.isinf(x)





def build_err_msg(

    arrays,

    err_msg,

    header="Items are not equal:",

    verbose=True,

    names=("ACTUAL", "DESIRED"),

    precision=8,

):

    msg = ["\n" + header]

    if err_msg:

        if err_msg.find("\n") == -1 and len(err_msg) < 79 - len(header):

            msg = [msg[0] + " " + err_msg]

        else:

            msg.append(err_msg)

    if verbose:

        for i, a in enumerate(arrays):

            if isinstance(a, ndarray):

                                                                               

                                                                   

                r_func = ndarray.__repr__

            else:

                r_func = repr



            try:

                r = r_func(a)

            except Exception as exc:

                r = f"[repr failed for <{type(a).__name__}>: {exc}]"

            if r.count("\n") > 3:

                r = "\n".join(r.splitlines()[:3])

                r += "..."

            msg.append(f" {names[i]}: {r}")

    return "\n".join(msg)





def assert_equal(actual, desired, err_msg="", verbose=True):

    

    __tracebackhide__ = True                              



    num_nones = sum([actual is None, desired is None])

    if num_nones == 1:

        raise AssertionError(f"Not equal: {actual} != {desired}")

    elif num_nones == 2:

        return True

                    



    if isinstance(actual, np.DType) or isinstance(desired, np.DType):

        result = actual == desired

        if not result:

            raise AssertionError(f"Not equal: {actual} != {desired}")

        else:

            return True



    if isinstance(desired, str) and isinstance(actual, str):

        assert actual == desired

        return



    if isinstance(desired, dict):

        if not isinstance(actual, dict):

            raise AssertionError(repr(type(actual)))

        assert_equal(len(actual), len(desired), err_msg, verbose)

        for k in desired.keys():

            if k not in actual:

                raise AssertionError(repr(k))

            assert_equal(actual[k], desired[k], f"key={k!r}\n{err_msg}", verbose)

        return

    if isinstance(desired, (list, tuple)) and isinstance(actual, (list, tuple)):

        assert_equal(len(actual), len(desired), err_msg, verbose)

        for k in range(len(desired)):

            assert_equal(actual[k], desired[k], f"item={k!r}\n{err_msg}", verbose)

        return



    from torch._numpy import imag, iscomplexobj, isscalar, ndarray, real, signbit



    if isinstance(actual, ndarray) or isinstance(desired, ndarray):

        return assert_array_equal(actual, desired, err_msg, verbose)

    msg = build_err_msg([actual, desired], err_msg, verbose=verbose)



                                                               

                                     

                                                                          

    try:

        usecomplex = iscomplexobj(actual) or iscomplexobj(desired)

    except (ValueError, TypeError):

        usecomplex = False



    if usecomplex:

        if iscomplexobj(actual):

            actualr = real(actual)

            actuali = imag(actual)

        else:

            actualr = actual

            actuali = 0

        if iscomplexobj(desired):

            desiredr = real(desired)

            desiredi = imag(desired)

        else:

            desiredr = desired

            desiredi = 0

        try:

            assert_equal(actualr, desiredr)

            assert_equal(actuali, desiredi)

        except AssertionError:

            raise AssertionError(msg)              



                                                             

    if isscalar(desired) != isscalar(actual):

        raise AssertionError(msg)



                                    

    try:

        isdesnan = gisnan(desired)

        isactnan = gisnan(actual)

        if isdesnan and isactnan:

            return                      



        if desired == 0 and actual == 0:

            if not signbit(desired) == signbit(actual):

                raise AssertionError(msg)



    except (TypeError, ValueError, NotImplementedError):

        pass



    try:

                                                       

        if not (desired == actual):

            raise AssertionError(msg)



    except (DeprecationWarning, FutureWarning) as e:

                                                                          

        if "elementwise == comparison" in e.args[0]:

            raise AssertionError(msg)              

        else:

            raise





def print_assert_equal(test_string, actual, desired):

    

    __tracebackhide__ = True                              

    import pprint



    if not (actual == desired):

        msg = StringIO()

        msg.write(test_string)

        msg.write(" failed\nACTUAL: \n")

        pprint.pprint(actual, msg)

        msg.write("DESIRED: \n")

        pprint.pprint(desired, msg)

        raise AssertionError(msg.getvalue())





def assert_almost_equal(actual, desired, decimal=7, err_msg="", verbose=True):

    

    __tracebackhide__ = True                              

    from torch._numpy import imag, iscomplexobj, ndarray, real



                                                               

                                     

                                                                          

    try:

        usecomplex = iscomplexobj(actual) or iscomplexobj(desired)

    except ValueError:

        usecomplex = False



    def _build_err_msg():

        header = f"Arrays are not almost equal to {decimal:d} decimals"

        return build_err_msg([actual, desired], err_msg, verbose=verbose, header=header)



    if usecomplex:

        if iscomplexobj(actual):

            actualr = real(actual)

            actuali = imag(actual)

        else:

            actualr = actual

            actuali = 0

        if iscomplexobj(desired):

            desiredr = real(desired)

            desiredi = imag(desired)

        else:

            desiredr = desired

            desiredi = 0

        try:

            assert_almost_equal(actualr, desiredr, decimal=decimal)

            assert_almost_equal(actuali, desiredi, decimal=decimal)

        except AssertionError:

            raise AssertionError(_build_err_msg())              



    if isinstance(actual, (ndarray, tuple, list)) or isinstance(

        desired, (ndarray, tuple, list)

    ):

        return assert_array_almost_equal(actual, desired, decimal, err_msg)

    try:

                                                                           

                                                                        

                   

        if not (gisfinite(desired) and gisfinite(actual)):

            if gisnan(desired) or gisnan(actual):

                if not (gisnan(desired) and gisnan(actual)):

                    raise AssertionError(_build_err_msg())

            else:

                if not desired == actual:

                    raise AssertionError(_build_err_msg())

            return

    except (NotImplementedError, TypeError):

        pass

    if abs(desired - actual) >= np.float64(1.5 * 10.0 ** (-decimal)):

        raise AssertionError(_build_err_msg())





def assert_approx_equal(actual, desired, significant=7, err_msg="", verbose=True):

    

    __tracebackhide__ = True                              

    import numpy as np



    (actual, desired) = map(float, (actual, desired))

    if desired == actual:

        return

                                                        

                                                                                   

    scale = 0.5 * (np.abs(desired) + np.abs(actual))

    scale = np.power(10, np.floor(np.log10(scale)))

    try:

        sc_desired = desired / scale

    except ZeroDivisionError:

        sc_desired = 0.0

    try:

        sc_actual = actual / scale

    except ZeroDivisionError:

        sc_actual = 0.0

    msg = build_err_msg(

        [actual, desired],

        err_msg,

        header=f"Items are not equal to {significant:d} significant digits:",

        verbose=verbose,

    )

    try:

                                                                           

                                                                        

                   

        if not (gisfinite(desired) and gisfinite(actual)):

            if gisnan(desired) or gisnan(actual):

                if not (gisnan(desired) and gisnan(actual)):

                    raise AssertionError(msg)

            else:

                if not desired == actual:

                    raise AssertionError(msg)

            return

    except (TypeError, NotImplementedError):

        pass

    if np.abs(sc_desired - sc_actual) >= np.power(10.0, -(significant - 1)):

        raise AssertionError(msg)





def assert_array_compare(

    comparison,

    x,

    y,

    err_msg="",

    verbose=True,

    header="",

    precision=6,

    equal_nan=True,

    equal_inf=True,

    *,

    strict=False,

):

    __tracebackhide__ = True                              

    from torch._numpy import all, array, asarray, bool_, inf, isnan, max



    x = asarray(x)

    y = asarray(y)



    def array2string(a):

        return str(a)



                                          

    ox, oy = x, y



    def func_assert_same_pos(x, y, func=isnan, hasval="nan"):

        

        __tracebackhide__ = True                              

        x_id = func(x)

        y_id = func(y)

                                                                        

                                          

                                                                             

                         

                                                                       

                                                                            

                                              

                                                                               

                                                                      

                                                                              

                                   

        if (x_id == y_id).all().item() is not True:

            msg = build_err_msg(

                [x, y],

                err_msg + f"\nx and y {hasval} location mismatch:",

                verbose=verbose,

                header=header,

                names=("x", "y"),

                precision=precision,

            )

            raise AssertionError(msg)

                                                                        

                                                                     

        if isinstance(x_id, bool) or x_id.ndim == 0:

            return bool_(x_id)

        elif isinstance(y_id, bool) or y_id.ndim == 0:

            return bool_(y_id)

        else:

            return y_id



    try:

        if strict:

            cond = x.shape == y.shape and x.dtype == y.dtype

        else:

            cond = (x.shape == () or y.shape == ()) or x.shape == y.shape

        if not cond:

            if x.shape != y.shape:

                reason = f"\n(shapes {x.shape}, {y.shape} mismatch)"

            else:

                reason = f"\n(dtypes {x.dtype}, {y.dtype} mismatch)"

            msg = build_err_msg(

                [x, y],

                err_msg + reason,

                verbose=verbose,

                header=header,

                names=("x", "y"),

                precision=precision,

            )

            raise AssertionError(msg)



        flagged = bool_(False)



        if equal_nan:

            flagged = func_assert_same_pos(x, y, func=isnan, hasval="nan")



        if equal_inf:

            flagged |= func_assert_same_pos(

                x, y, func=lambda xy: xy == +inf, hasval="+inf"

            )

            flagged |= func_assert_same_pos(

                x, y, func=lambda xy: xy == -inf, hasval="-inf"

            )



        if flagged.ndim > 0:

            x, y = x[~flagged], y[~flagged]

                                                              

            if x.size == 0:

                return

        elif flagged:

                                                                 

            return



        val = comparison(x, y)



        if isinstance(val, bool):

            cond = val

            reduced = array([val])

        else:

            reduced = val.ravel()

            cond = reduced.all()



                                                                    

                                                                    

                                                                     

                                        

        if not cond:

            n_mismatch = reduced.size - int(reduced.sum(dtype=intp))

            n_elements = flagged.size if flagged.ndim != 0 else reduced.size

            percent_mismatch = 100 * n_mismatch / n_elements

            remarks = [

                f"Mismatched elements: {n_mismatch} / {n_elements} ({percent_mismatch:.3g}%)"

            ]



                                          

                                                 

            with contextlib.suppress(TypeError, RuntimeError):

                error = abs(x - y)

                if np.issubdtype(x.dtype, np.unsignedinteger):

                    error2 = abs(y - x)

                    np.minimum(error, error2, out=error)

                max_abs_error = max(error)

                remarks.append(

                    "Max absolute difference: " + array2string(max_abs_error.item())

                )



                                                                          

                                                               

                                                               

                nonzero = bool_(y != 0)

                if all(~nonzero):

                    max_rel_error = array(inf)

                else:

                    max_rel_error = max(error[nonzero] / abs(y[nonzero]))

                remarks.append(

                    "Max relative difference: " + array2string(max_rel_error.item())

                )



            err_msg += "\n" + "\n".join(remarks)

            msg = build_err_msg(

                [ox, oy],

                err_msg,

                verbose=verbose,

                header=header,

                names=("x", "y"),

                precision=precision,

            )

            raise AssertionError(msg)

    except ValueError:

        import traceback



        efmt = traceback.format_exc()

        header = f"error during assertion:\n\n{efmt}\n\n{header}"



        msg = build_err_msg(

            [x, y],

            err_msg,

            verbose=verbose,

            header=header,

            names=("x", "y"),

            precision=precision,

        )

        raise ValueError(msg)              





def assert_array_equal(x, y, err_msg="", verbose=True, *, strict=False):

    

    __tracebackhide__ = True                              

    assert_array_compare(

        operator.__eq__,

        x,

        y,

        err_msg=err_msg,

        verbose=verbose,

        header="Arrays are not equal",

        strict=strict,

    )





def assert_array_almost_equal(x, y, decimal=6, err_msg="", verbose=True):

    

    __tracebackhide__ = True                              

    from torch._numpy import any as npany, float_, issubdtype, number, result_type



    def compare(x, y):

        try:

            if npany(gisinf(x)) or npany(gisinf(y)):

                xinfid = gisinf(x)

                yinfid = gisinf(y)

                if not (xinfid == yinfid).all():

                    return False

                                                

                if x.size == y.size == 1:

                    return x == y

                x = x[~xinfid]

                y = y[~yinfid]

        except (TypeError, NotImplementedError):

            pass



                                                                          

                             

        dtype = result_type(y, 1.0)

        y = asanyarray(y, dtype)

        z = abs(x - y)



        if not issubdtype(z.dtype, number):

            z = z.astype(float_)                        



        return z < 1.5 * 10.0 ** (-decimal)



    assert_array_compare(

        compare,

        x,

        y,

        err_msg=err_msg,

        verbose=verbose,

        header=f"Arrays are not almost equal to {decimal:d} decimals",

        precision=decimal,

    )





def assert_array_less(x, y, err_msg="", verbose=True):

    

    __tracebackhide__ = True                              

    assert_array_compare(

        operator.__lt__,

        x,

        y,

        err_msg=err_msg,

        verbose=verbose,

        header="Arrays are not less-ordered",

        equal_inf=False,

    )





def assert_string_equal(actual, desired):

    

                                                    

    __tracebackhide__ = True                              

    import difflib



    if not isinstance(actual, str):

        raise AssertionError(repr(type(actual)))

    if not isinstance(desired, str):

        raise AssertionError(repr(type(desired)))

    if desired == actual:

        return



    diff = list(

        difflib.Differ().compare(actual.splitlines(True), desired.splitlines(True))

    )

    diff_list = []

    while diff:

        d1 = diff.pop(0)

        if d1.startswith("  "):

            continue

        if d1.startswith("- "):

            l = [d1]

            d2 = diff.pop(0)

            if d2.startswith("? "):

                l.append(d2)

                d2 = diff.pop(0)

            if not d2.startswith("+ "):

                raise AssertionError(repr(d2))

            l.append(d2)

            if diff:

                d3 = diff.pop(0)

                if d3.startswith("? "):

                    l.append(d3)

                else:

                    diff.insert(0, d3)

            if d2[2:] == d1[2:]:

                continue

            diff_list.extend(l)

            continue

        raise AssertionError(repr(d1))

    if not diff_list:

        return

    msg = f"Differences in strings:\n{''.join(diff_list).rstrip()}"

    if actual != desired:

        raise AssertionError(msg)





import unittest





class _Dummy(unittest.TestCase):

    def nop(self):

        pass





_d = _Dummy("nop")





def assert_raises_regex(exception_class, expected_regexp, *args, **kwargs):

    

    __tracebackhide__ = True                              

    return _d.assertRaisesRegex(exception_class, expected_regexp, *args, **kwargs)





def decorate_methods(cls, decorator, testmatch=None):

    

    if testmatch is None:

        testmatch = re.compile(rf"(?:^|[\\b_\\.{os.sep}-])[Tt]est")

    else:

        testmatch = re.compile(testmatch)

    cls_attr = cls.__dict__



                                           

    from inspect import isfunction



    methods = [_m for _m in cls_attr.values() if isfunction(_m)]

    for function in methods:

        try:

            if hasattr(function, "compat_func_name"):

                funcname = function.compat_func_name

            else:

                funcname = function.__name__

        except AttributeError:

                            

            continue

        if testmatch.search(funcname) and not funcname.startswith("_"):

            setattr(cls, funcname, decorator(function))

    return





def _assert_valid_refcount(op):

    

    if not HAS_REFCOUNT:

        return True



    import gc



    import numpy as np



    b = np.arange(100 * 100).reshape(100, 100)

    c = b

    i = 1



    gc.disable()

    try:

        rc = sys.getrefcount(i)

        for _ in range(15):

            d = op(b, c)

        assert_(sys.getrefcount(i) >= rc)

    finally:

        gc.enable()

    del d                





def assert_allclose(

    actual,

    desired,

    rtol=1e-7,

    atol=0,

    equal_nan=True,

    err_msg="",

    verbose=True,

    check_dtype=False,

):

    

    __tracebackhide__ = True                              



    def compare(x, y):

        return np.isclose(x, y, rtol=rtol, atol=atol, equal_nan=equal_nan)



    actual, desired = asanyarray(actual), asanyarray(desired)

    header = f"Not equal to tolerance rtol={rtol:g}, atol={atol:g}"



    if check_dtype:

        assert actual.dtype == desired.dtype



    assert_array_compare(

        compare,

        actual,

        desired,

        err_msg=str(err_msg),

        verbose=verbose,

        header=header,

        equal_nan=equal_nan,

    )





def assert_array_almost_equal_nulp(x, y, nulp=1):

    

    __tracebackhide__ = True                              

    import numpy as np



    ax = np.abs(x)

    ay = np.abs(y)

    ref = nulp * np.spacing(np.where(ax > ay, ax, ay))

    if not np.all(np.abs(x - y) <= ref):

        if np.iscomplexobj(x) or np.iscomplexobj(y):

            msg = f"X and Y are not equal to {nulp:d} ULP"

        else:

            max_nulp = np.max(nulp_diff(x, y))

            msg = f"X and Y are not equal to {nulp:d} ULP (max is {max_nulp:g})"

        raise AssertionError(msg)





def assert_array_max_ulp(a, b, maxulp=1, dtype=None):

    

    __tracebackhide__ = True                              

    import numpy as np



    ret = nulp_diff(a, b, dtype)

    if not np.all(ret <= maxulp):

        raise AssertionError(

            f"Arrays are not almost equal up to {maxulp:g} "

            f"ULP (max difference is {np.max(ret):g} ULP)"

        )

    return ret





def nulp_diff(x, y, dtype=None):

    

    import numpy as np



    if dtype:

        x = np.asarray(x, dtype=dtype)

        y = np.asarray(y, dtype=dtype)

    else:

        x = np.asarray(x)

        y = np.asarray(y)



    t = np.common_type(x, y)

    if np.iscomplexobj(x) or np.iscomplexobj(y):

        raise NotImplementedError("_nulp not implemented for complex array")



    x = np.array([x], dtype=t)

    y = np.array([y], dtype=t)



    x[np.isnan(x)] = np.nan

    y[np.isnan(y)] = np.nan



    if not x.shape == y.shape:

        raise ValueError(f"x and y do not have the same shape: {x.shape} - {y.shape}")



    def _diff(rx, ry, vdt):

        diff = np.asarray(rx - ry, dtype=vdt)

        return np.abs(diff)



    rx = integer_repr(x)

    ry = integer_repr(y)

    return _diff(rx, ry, t)





def _integer_repr(x, vdt, comp):

                                                                       

                                                     

              

                                                                                                 

    rx = x.view(vdt)

    if not (rx.size == 1):

        rx[rx < 0] = comp - rx[rx < 0]

    else:

        if rx < 0:

            rx = comp - rx



    return rx





def integer_repr(x):

    

    import numpy as np



    if x.dtype == np.float16:

        return _integer_repr(x, np.int16, np.int16(-(2**15)))

    elif x.dtype == np.float32:

        return _integer_repr(x, np.int32, np.int32(-(2**31)))

    elif x.dtype == np.float64:

        return _integer_repr(x, np.int64, np.int64(-(2**63)))

    else:

        raise ValueError(f"Unsupported dtype {x.dtype}")





@contextlib.contextmanager

def _assert_warns_context(warning_class, name=None):

    __tracebackhide__ = True                              

    with suppress_warnings() as sup:

        l = sup.record(warning_class)

        yield

        if not len(l) > 0:

            name_str = f" when calling {name}" if name is not None else ""

            raise AssertionError("No warning raised" + name_str)





def assert_warns(warning_class, *args, **kwargs):

    

    if not args:

        return _assert_warns_context(warning_class)



    func = args[0]

    args = args[1:]

    with _assert_warns_context(warning_class, name=func.__name__):

        return func(*args, **kwargs)





@contextlib.contextmanager

def _assert_no_warnings_context(name=None):

    __tracebackhide__ = True                              

    with warnings.catch_warnings(record=True) as l:

        warnings.simplefilter("always")

        yield

        if len(l) > 0:

            name_str = f" when calling {name}" if name is not None else ""

            raise AssertionError(f"Got warnings{name_str}: {l}")





def assert_no_warnings(*args, **kwargs):

    

    if not args:

        return _assert_no_warnings_context()



    func = args[0]

    args = args[1:]

    with _assert_no_warnings_context(name=func.__name__):

        return func(*args, **kwargs)





def _gen_alignment_data(dtype=float32, type="binary", max_size=24):

    

    ufmt = "unary offset=(%d, %d), size=%d, dtype=%r, %s"

    bfmt = "binary offset=(%d, %d, %d), size=%d, dtype=%r, %s"

    for o in range(3):

        for s in range(o + 2, max(o + 3, max_size)):

            if type == "unary":



                def inp():

                    return arange(s, dtype=dtype)[o:]



                out = empty((s,), dtype=dtype)[o:]

                yield out, inp(), ufmt % (o, o, s, dtype, "out of place")

                d = inp()

                yield d, d, ufmt % (o, o, s, dtype, "in place")

                yield (

                    out[1:],

                    inp()[:-1],

                    ufmt

                    % (

                        o + 1,

                        o,

                        s - 1,

                        dtype,

                        "out of place",

                    ),

                )

                yield (

                    out[:-1],

                    inp()[1:],

                    ufmt

                    % (

                        o,

                        o + 1,

                        s - 1,

                        dtype,

                        "out of place",

                    ),

                )

                yield inp()[:-1], inp()[1:], ufmt % (o, o + 1, s - 1, dtype, "aliased")

                yield inp()[1:], inp()[:-1], ufmt % (o + 1, o, s - 1, dtype, "aliased")

            if type == "binary":



                def inp1():

                    return arange(s, dtype=dtype)[o:]



                inp2 = inp1

                out = empty((s,), dtype=dtype)[o:]

                yield out, inp1(), inp2(), bfmt % (o, o, o, s, dtype, "out of place")

                d = inp1()

                yield d, d, inp2(), bfmt % (o, o, o, s, dtype, "in place1")

                d = inp2()

                yield d, inp1(), d, bfmt % (o, o, o, s, dtype, "in place2")

                yield (

                    out[1:],

                    inp1()[:-1],

                    inp2()[:-1],

                    bfmt

                    % (

                        o + 1,

                        o,

                        o,

                        s - 1,

                        dtype,

                        "out of place",

                    ),

                )

                yield (

                    out[:-1],

                    inp1()[1:],

                    inp2()[:-1],

                    bfmt

                    % (

                        o,

                        o + 1,

                        o,

                        s - 1,

                        dtype,

                        "out of place",

                    ),

                )

                yield (

                    out[:-1],

                    inp1()[:-1],

                    inp2()[1:],

                    bfmt

                    % (

                        o,

                        o,

                        o + 1,

                        s - 1,

                        dtype,

                        "out of place",

                    ),

                )

                yield (

                    inp1()[1:],

                    inp1()[:-1],

                    inp2()[:-1],

                    bfmt

                    % (

                        o + 1,

                        o,

                        o,

                        s - 1,

                        dtype,

                        "aliased",

                    ),

                )

                yield (

                    inp1()[:-1],

                    inp1()[1:],

                    inp2()[:-1],

                    bfmt

                    % (

                        o,

                        o + 1,

                        o,

                        s - 1,

                        dtype,

                        "aliased",

                    ),

                )

                yield (

                    inp1()[:-1],

                    inp1()[:-1],

                    inp2()[1:],

                    bfmt

                    % (

                        o,

                        o,

                        o + 1,

                        s - 1,

                        dtype,

                        "aliased",

                    ),

                )





class IgnoreException(Exception):

    





@contextlib.contextmanager

def tempdir(*args, **kwargs):

    

    tmpdir = mkdtemp(*args, **kwargs)

    try:

        yield tmpdir

    finally:

        shutil.rmtree(tmpdir)





@contextlib.contextmanager

def temppath(*args, **kwargs):

    

    fd, path = mkstemp(*args, **kwargs)

    os.close(fd)

    try:

        yield path

    finally:

        os.remove(path)





class clear_and_catch_warnings(warnings.catch_warnings):

    



    class_modules = ()



    def __init__(self, record=False, modules=()):

        self.modules = set(modules).union(self.class_modules)

        self._warnreg_copies = {}

        super().__init__(record=record)



    def __enter__(self):

        for mod in self.modules:

            if hasattr(mod, "__warningregistry__"):

                mod_reg = mod.__warningregistry__

                self._warnreg_copies[mod] = mod_reg.copy()

                mod_reg.clear()

        return super().__enter__()



    def __exit__(self, *exc_info):

        super().__exit__(*exc_info)

        for mod in self.modules:

            if hasattr(mod, "__warningregistry__"):

                mod.__warningregistry__.clear()

            if mod in self._warnreg_copies:

                mod.__warningregistry__.update(self._warnreg_copies[mod])





class suppress_warnings:

    



    def __init__(self, forwarding_rule="always"):

        self._entered = False



                                                                            

        self._suppressions = []



        if forwarding_rule not in {"always", "module", "once", "location"}:

            raise ValueError("unsupported forwarding rule.")

        self._forwarding_rule = forwarding_rule



    def _clear_registries(self):

        if hasattr(warnings, "_filters_mutated"):

                                                                           

                                                    

            warnings._filters_mutated()

            return

                                                                      

                                                                  

        for module in self._tmp_modules:

            if hasattr(module, "__warningregistry__"):

                module.__warningregistry__.clear()



    def _filter(self, category=Warning, message="", module=None, record=False):

        if record:

            record = []                                   

        else:

            record = None

        if self._entered:

            if module is None:

                warnings.filterwarnings("always", category=category, message=message)

            else:

                module_regex = module.__name__.replace(".", r"\.") + "$"

                warnings.filterwarnings(

                    "always", category=category, message=message, module=module_regex

                )

                self._tmp_modules.add(module)

                self._clear_registries()



            self._tmp_suppressions.append(

                (category, message, re.compile(message, re.IGNORECASE), module, record)

            )

        else:

            self._suppressions.append(

                (category, message, re.compile(message, re.IGNORECASE), module, record)

            )



        return record



    def filter(self, category=Warning, message="", module=None):

        

        self._filter(category=category, message=message, module=module, record=False)



    def record(self, category=Warning, message="", module=None):

        

        return self._filter(

            category=category, message=message, module=module, record=True

        )



    def __enter__(self):

        if self._entered:

            raise RuntimeError("cannot enter suppress_warnings twice.")



        self._orig_show = warnings.showwarning

        self._filters = warnings.filters

        warnings.filters = self._filters[:]



        self._entered = True

        self._tmp_suppressions = []

        self._tmp_modules = set()

        self._forwarded = set()



        self.log = []                                                



        for cat, mess, _, mod, log in self._suppressions:

            if log is not None:

                del log[:]                 

            if mod is None:

                warnings.filterwarnings("always", category=cat, message=mess)

            else:

                module_regex = mod.__name__.replace(".", r"\.") + "$"

                warnings.filterwarnings(

                    "always", category=cat, message=mess, module=module_regex

                )

                self._tmp_modules.add(mod)

        warnings.showwarning = self._showwarning

        self._clear_registries()



        return self



    def __exit__(self, *exc_info):

        warnings.showwarning = self._orig_show

        warnings.filters = self._filters

        self._clear_registries()

        self._entered = False

        del self._orig_show

        del self._filters



    def _showwarning(

        self, message, category, filename, lineno, *args, use_warnmsg=None, **kwargs

    ):

        for cat, _, pattern, mod, rec in (self._suppressions + self._tmp_suppressions)[

            ::-1

        ]:

            if issubclass(category, cat) and pattern.match(message.args[0]) is not None:

                if mod is None:

                                                                            

                    if rec is not None:

                        msg = WarningMessage(

                            message, category, filename, lineno, **kwargs

                        )

                        self.log.append(msg)

                        rec.append(msg)

                    return

                                                                         

                                  

                elif mod.__file__.startswith(filename):

                                                             

                    if rec is not None:

                        msg = WarningMessage(

                            message, category, filename, lineno, **kwargs

                        )

                        self.log.append(msg)

                        rec.append(msg)

                    return



                                                                     

                                            

        if self._forwarding_rule == "always":

            if use_warnmsg is None:

                self._orig_show(message, category, filename, lineno, *args, **kwargs)

            else:

                self._orig_showmsg(use_warnmsg)

            return



        if self._forwarding_rule == "once":

            signature = (message.args, category)

        elif self._forwarding_rule == "module":

            signature = (message.args, category, filename)

        elif self._forwarding_rule == "location":

            signature = (message.args, category, filename, lineno)



        if signature in self._forwarded:

            return

        self._forwarded.add(signature)

        if use_warnmsg is None:

            self._orig_show(message, category, filename, lineno, *args, **kwargs)

        else:

            self._orig_showmsg(use_warnmsg)



    def __call__(self, func):

        



        @wraps(func)

        def new_func(*args, **kwargs):

            with self:

                return func(*args, **kwargs)



        return new_func





@contextlib.contextmanager

def _assert_no_gc_cycles_context(name=None):

    __tracebackhide__ = True                              



                                                       

    if not HAS_REFCOUNT:

        yield

        return



    assert_(gc.isenabled())

    gc.disable()

    gc_debug = gc.get_debug()

    try:

        for _ in range(100):

            if gc.collect() == 0:

                break

        else:

            raise RuntimeError(

                "Unable to fully collect garbage - perhaps a __del__ method "

                "is creating more reference cycles?"

            )



        gc.set_debug(gc.DEBUG_SAVEALL)

        yield

                                                                             

                                                                                  

        n_objects_in_cycles = gc.collect()

        objects_in_cycles = gc.garbage[:]

    finally:

        del gc.garbage[:]

        gc.set_debug(gc_debug)

        gc.enable()



    if n_objects_in_cycles:

        name_str = f" when calling {name}" if name is not None else ""

        raise AssertionError(

            "Reference cycles were found{}: {} objects were collected, "

            "of which {} are shown below:{}".format(

                name_str,

                n_objects_in_cycles,

                len(objects_in_cycles),

                "".join(

                    "\n  {} object with id={}:\n    {}".format(

                        type(o).__name__,

                        id(o),

                        pprint.pformat(o).replace("\n", "\n    "),

                    )

                    for o in objects_in_cycles

                ),

            )

        )





def assert_no_gc_cycles(*args, **kwargs):

    

    if not args:

        return _assert_no_gc_cycles_context()



    func = args[0]

    args = args[1:]

    with _assert_no_gc_cycles_context(name=func.__name__):

        func(*args, **kwargs)





def break_cycles():

    



    gc.collect()

    if IS_PYPY:

                                                                     

        gc.collect()

        gc.collect()

        gc.collect()

        gc.collect()





def requires_memory(free_bytes):

    

    import pytest



    def decorator(func):

        @wraps(func)

        def wrapper(*a, **kw):

            msg = check_free_memory(free_bytes)

            if msg is not None:

                pytest.skip(msg)



            try:

                return func(*a, **kw)

            except MemoryError:

                                                                                

                pytest.xfail("MemoryError raised")



        return wrapper



    return decorator





def check_free_memory(free_bytes):

    

    env_var = "NPY_AVAILABLE_MEM"

    env_value = os.environ.get(env_var)

    if env_value is not None:

        try:

            mem_free = _parse_size(env_value)

        except ValueError as exc:

            raise ValueError(              

                f"Invalid environment variable {env_var}: {exc}"

            )



        msg = (

            f"{free_bytes / 1e9} GB memory required, but environment variable "

            f"NPY_AVAILABLE_MEM={env_value} set"

        )

    else:

        mem_free = _get_mem_available()



        if mem_free is None:

            msg = (

                "Could not determine available memory; set NPY_AVAILABLE_MEM "

                "environment variable (e.g. NPY_AVAILABLE_MEM=16GB) to run "

                "the test."

            )

            mem_free = -1

        else:

            msg = f"{free_bytes / 1e9} GB memory required, but {mem_free / 1e9} GB available"



    return msg if mem_free < free_bytes else None





def _parse_size(size_str):

    

    suffixes = {

        "": 1,

        "b": 1,

        "k": 1000,

        "m": 1000**2,

        "g": 1000**3,

        "t": 1000**4,

        "kb": 1000,

        "mb": 1000**2,

        "gb": 1000**3,

        "tb": 1000**4,

        "kib": 1024,

        "mib": 1024**2,

        "gib": 1024**3,

        "tib": 1024**4,

    }



    size_re = re.compile(

        r"^\s*(\d+|\d+\.\d+)\s*({})\s*$".format("|".join(suffixes.keys())),

        re.IGNORECASE,

    )



    m = size_re.match(size_str.lower())

    if not m or m.group(2) not in suffixes:

        raise ValueError(f"value {size_str!r} not a valid size")

    return int(float(m.group(1)) * suffixes[m.group(2)])





def _get_mem_available():

    

    try:

        import psutil



        return psutil.virtual_memory().available

    except (ImportError, AttributeError):

        pass



    if sys.platform.startswith("linux"):

        info = {}

        with open("/proc/meminfo") as f:

            for line in f:

                p = line.split()

                info[p[0].strip(":").lower()] = int(p[1]) * 1024



        if "memavailable" in info:

                           

            return info["memavailable"]

        else:

            return info["memfree"] + info["cached"]



    return None





def _no_tracing(func):

    

    if not hasattr(sys, "gettrace"):

        return func

    else:



        @wraps(func)

        def wrapper(*args, **kwargs):

            original_trace = sys.gettrace()

            try:

                sys.settrace(None)

                return func(*args, **kwargs)

            finally:

                sys.settrace(original_trace)



        return wrapper





def _get_glibc_version():

    try:

        ver = os.confstr("CS_GNU_LIBC_VERSION").rsplit(" ")[1]

    except Exception:

        ver = "0.0"



    return ver





_glibcver = _get_glibc_version()





def _glibc_older_than(x):

    return _glibcver != "0.0" and _glibcver < x

