



from jit.mydecorator import my_decorator

from jit.myfunction_b import my_function_b





@my_decorator

def my_function_a(x: float) -> float:

    return my_function_b(x) + 1

