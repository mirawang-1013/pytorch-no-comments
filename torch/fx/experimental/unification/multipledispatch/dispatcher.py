                          

import inspect

import itertools as itl

from typing_extensions import deprecated

from warnings import warn



from .conflict import ambiguities, AmbiguityWarning, ordering, super_signature

from .utils import expand_tuples

from .variadic import isvariadic, Variadic





__all__ = [

    "MDNotImplementedError",

    "ambiguity_warn",

    "halt_ordering",

    "restart_ordering",

    "variadic_signature_matches_iter",

    "variadic_signature_matches",

    "Dispatcher",

    "source",

    "MethodDispatcher",

    "str_signature",

    "warning_text",

]





class MDNotImplementedError(NotImplementedError):

    





def ambiguity_warn(dispatcher, ambiguities):

    

    warn(warning_text(dispatcher.name, ambiguities), AmbiguityWarning)





@deprecated(

    "`halt_ordering` is deprecated, you can safely remove this call.",

    category=FutureWarning,

)

def halt_ordering():

    





@deprecated(

    "`restart_ordering` is deprecated, if you would like to eagerly order the dispatchers, "

    "you should call the `reorder()` method on each dispatcher.",

    category=FutureWarning,

)

def restart_ordering(on_ambiguity=ambiguity_warn):

    





def variadic_signature_matches_iter(types, full_signature):

    

    sigiter = iter(full_signature)

    sig = next(sigiter)

    for typ in types:

        matches = issubclass(typ, sig)

        yield matches

        if not isvariadic(sig):

                                                                         

                                      

            sig = next(sigiter)

    else:

        try:

            sig = next(sigiter)

        except StopIteration:

            assert isvariadic(sig)

            yield True

        else:

                                                                        

                             

            yield False





def variadic_signature_matches(types, full_signature):

                                                      

    assert full_signature

    return all(variadic_signature_matches_iter(types, full_signature))





class Dispatcher:

    



    __slots__ = "__name__", "name", "funcs", "_ordering", "_cache", "doc"



    def __init__(self, name, doc=None):

        self.name = self.__name__ = name

        self.funcs = {}

        self.doc = doc



        self._cache = {}



    def register(self, *types, **kwargs):

        



        def _df(func):

            self.add(types, func, **kwargs)                          

            return func



        return _df



    @classmethod

    def get_func_params(cls, func):

        if hasattr(inspect, "signature"):

            sig = inspect.signature(func)

            return sig.parameters.values()



    @classmethod

    def get_func_annotations(cls, func):

        

        params = cls.get_func_params(func)

        if params:

            Parameter = inspect.Parameter



            params = (

                param

                for param in params

                if param.kind

                in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)

            )



            annotations = tuple(param.annotation for param in params)



            if all(ann is not Parameter.empty for ann in annotations):

                return annotations



    def add(self, signature, func):

        

                            

        if not signature:

            annotations = self.get_func_annotations(func)

            if annotations:

                signature = annotations



                            

        if any(isinstance(typ, tuple) for typ in signature):

            for typs in expand_tuples(signature):

                self.add(typs, func)

            return



        new_signature = []



        for index, typ in enumerate(signature, start=1):

            if not isinstance(typ, (type, list)):

                str_sig = ", ".join(

                    c.__name__ if isinstance(c, type) else str(c) for c in signature

                )

                raise TypeError(

                    f"Tried to dispatch on non-type: {typ}\n"

                    f"In signature: <{str_sig}>\n"

                    f"In function: {self.name}"

                )



                                        

            if isinstance(typ, list):

                if index != len(signature):

                    raise TypeError("Variadic signature must be the last element")



                if len(typ) != 1:

                    raise TypeError(

                        "Variadic signature must contain exactly one element. "

                        "To use a variadic union type place the desired types "

                        "inside of a tuple, e.g., [(int, str)]"

                    )

                new_signature.append(Variadic[typ[0]])

            else:

                new_signature.append(typ)



        self.funcs[tuple(new_signature)] = func

        self._cache.clear()



        try:

            del self._ordering

        except AttributeError:

            pass



    @property

    def ordering(self):

        try:

            return self._ordering

        except AttributeError:

            return self.reorder()



    def reorder(self, on_ambiguity=ambiguity_warn):

        self._ordering = od = ordering(self.funcs)

        amb = ambiguities(self.funcs)

        if amb:

            on_ambiguity(self, amb)

        return od



    def __call__(self, *args, **kwargs):

        types = tuple([type(arg) for arg in args])

        try:

            func = self._cache[types]

        except KeyError as e:

            func = self.dispatch(*types)

            if not func:

                raise NotImplementedError(

                    f"Could not find signature for {self.name}: <{str_signature(types)}>"

                ) from e

            self._cache[types] = func

        try:

            return func(*args, **kwargs)



        except MDNotImplementedError as e:

            funcs = self.dispatch_iter(*types)

            next(funcs)              

            for func in funcs:

                try:

                    return func(*args, **kwargs)

                except MDNotImplementedError:

                    pass



            raise NotImplementedError(

                "Matching functions for "

                f"{self.name}: <{str_signature(types)}> found, but none completed successfully",

            ) from e



    def __str__(self):

        return f"<dispatched {self.name}>"



    __repr__ = __str__



    def dispatch(self, *types):

        



        if types in self.funcs:

            return self.funcs[types]



        try:

            return next(self.dispatch_iter(*types))

        except StopIteration:

            return None



    def dispatch_iter(self, *types):

        n = len(types)

        for signature in self.ordering:

            if len(signature) == n and all(map(issubclass, types, signature)):

                result = self.funcs[signature]

                yield result

            elif len(signature) and isvariadic(signature[-1]):

                if variadic_signature_matches(types, signature):

                    result = self.funcs[signature]

                    yield result



    @deprecated(

        "`resolve()` is deprecated, use `dispatch(*types)`", category=FutureWarning

    )

    def resolve(self, types):

        

        return self.dispatch(*types)



    def __getstate__(self):

        return {"name": self.name, "funcs": self.funcs}



    def __setstate__(self, d):

        self.name = d["name"]

        self.funcs = d["funcs"]

        self._ordering = ordering(self.funcs)

        self._cache = {}



    @property

    def __doc__(self):                          

        docs = [f"Multiply dispatched method: {self.name}"]



        if self.doc:

            docs.append(self.doc)



        other = []

        for sig in self.ordering[::-1]:

            func = self.funcs[sig]

            if func.__doc__:

                s = f"Inputs: <{str_signature(sig)}>\n"

                s += "-" * len(s) + "\n"

                s += func.__doc__.strip()

                docs.append(s)

            else:

                other.append(str_signature(sig))



        if other:

            docs.append("Other signatures:\n    " + "\n    ".join(other))



        return "\n\n".join(docs)



    def _help(self, *args):

        return self.dispatch(*map(type, args)).__doc__



    def help(self, *args, **kwargs):

        

        print(self._help(*args))



    def _source(self, *args):

        func = self.dispatch(*map(type, args))

        if not func:

            raise TypeError("No function found")

        return source(func)



    def source(self, *args, **kwargs):

        

        print(self._source(*args))





def source(func):

    s = f"File: {inspect.getsourcefile(func)}\n\n"

    s = s + inspect.getsource(func)

    return s





class MethodDispatcher(Dispatcher):

    



    __slots__ = ("obj", "cls")



    @classmethod

    def get_func_params(cls, func):

        if hasattr(inspect, "signature"):

            sig = inspect.signature(func)

            return itl.islice(sig.parameters.values(), 1, None)



    def __get__(self, instance, owner):

        self.obj = instance

        self.cls = owner

        return self



    def __call__(self, *args, **kwargs):

        types = tuple([type(arg) for arg in args])

        func = self.dispatch(*types)

        if not func:

            raise NotImplementedError(

                f"Could not find signature for {self.name}: <{str_signature(types)}>"

            )

        return func(self.obj, *args, **kwargs)





def str_signature(sig):

    

    return ", ".join(cls.__name__ for cls in sig)





def warning_text(name, amb):

    

    text = f"\nAmbiguities exist in dispatched function {name}\n\n"

    text += "The following signatures may result in ambiguous behavior:\n"

    for pair in amb:

        text += "\t" + ", ".join("[" + str_signature(s) + "]" for s in pair) + "\n"

    text += "\n\nConsider making the following additions:\n\n"

    text += "\n\n".join(

        [

            "@dispatch(" + str_signature(super_signature(s)) + f")\ndef {name}(...)"

            for s in amb

        ]

    )

    return text

