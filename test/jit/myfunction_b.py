



from jit.mydecorator import my_decorator





@my_decorator

def my_function_b(x: float) -> float:

    return my_function_c(x) + 2





def my_function_c(x: float) -> float:

    return x + 3

