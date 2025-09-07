import inspect



import torch

from torch.utils._pytree import register_pytree_node, SequenceKey





__all__ = ["pytree_register_structseq", "all_return_types"]



all_return_types = []



                                                

return_types = torch._C._return_types                              





def pytree_register_structseq(cls):

    def structseq_flatten(structseq):

        return list(structseq), None



    def structseq_flatten_with_keys(structseq):

        values, context = structseq_flatten(structseq)

        return [(SequenceKey(i), v) for i, v in enumerate(values)], context



    def structseq_unflatten(values, context):

        return cls(values)



    register_pytree_node(

        cls,

        structseq_flatten,

        structseq_unflatten,

        flatten_with_keys_fn=structseq_flatten_with_keys,

    )





for name in dir(return_types):

    if name.startswith("__"):

        continue



    _attr = getattr(return_types, name)

    globals()[name] = _attr



    if not name.startswith("_"):

        __all__.append(name)

        all_return_types.append(_attr)



                                                                                    

                                                                                     

                            

                                                                                    

                     

    if inspect.isclass(_attr) and issubclass(_attr, tuple):

        pytree_register_structseq(_attr)

