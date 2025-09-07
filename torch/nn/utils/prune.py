                          

r"""Pruning methods."""



import numbers

from abc import ABC, abstractmethod

from collections.abc import Iterable



import torch





class BasePruningMethod(ABC):

    



    _tensor_name: str



    def __call__(self, module, inputs):

        

        setattr(module, self._tensor_name, self.apply_mask(module))



    @abstractmethod

    def compute_mask(self, t, default_mask):

        



    def apply_mask(self, module):

        

                                                                                

                                                                       

        assert self._tensor_name is not None, (

            f"Module {module} has to be pruned"

        )                            

        mask = getattr(module, self._tensor_name + "_mask")

        orig = getattr(module, self._tensor_name + "_orig")

        pruned_tensor = mask.to(dtype=orig.dtype) * orig

        return pruned_tensor



    @classmethod

    def apply(cls, module, name, *args, importance_scores=None, **kwargs):

        



        def _get_composite_method(cls, module, name, *args, **kwargs):

                                                                   

                                                                

            old_method = None

            found = 0

                                                                            

                                       

            hooks_to_remove = []

            for k, hook in module._forward_pre_hooks.items():

                                                                      

                                         

                if isinstance(hook, BasePruningMethod) and hook._tensor_name == name:

                    old_method = hook

                    hooks_to_remove.append(k)

                    found += 1

            assert found <= 1, (

                f"Avoid adding multiple pruning hooks to the\
                same tensor {name} of module {module}. Use a PruningContainer."

            )



            for k in hooks_to_remove:

                del module._forward_pre_hooks[k]



                                                                            

                               

            method = cls(*args, **kwargs)               

                                                                               

            method._tensor_name = name



                                                                         

            if old_method is not None:                                 

                                                                          

                                                     

                if isinstance(old_method, PruningContainer):

                    old_method.add_pruning_method(method)

                    method = old_method                                



                                                                         

                                                                       

                elif isinstance(old_method, BasePruningMethod):

                    container = PruningContainer(old_method)

                                                                             

                                                              

                    container.add_pruning_method(method)

                    method = container                               

            return method



        method = _get_composite_method(cls, module, name, *args, **kwargs)

                                                                         

                                                                          

                                                                              

                                           



                                                                       

                                                                           

                                                                              



        orig = getattr(module, name)

        if importance_scores is not None:

            assert importance_scores.shape == orig.shape, (

                f"importance_scores should have the same shape as parameter                 {name} of {module}"

            )

        else:

            importance_scores = orig



                                                                           

                                                                          

                                             

        if not isinstance(method, PruningContainer):

                                                             

            module.register_parameter(name + "_orig", orig)

                                               

            del module._parameters[name]

            default_mask = torch.ones_like(orig)        

                                                                            

                                                                             

               

        else:

            default_mask = (

                getattr(module, name + "_mask")

                .detach()

                .clone(memory_format=torch.contiguous_format)

            )



                                                                     

                                                    

        try:

                                                                           

            mask = method.compute_mask(importance_scores, default_mask=default_mask)

                                                                          

            module.register_buffer(name + "_mask", mask)

                                                             

            setattr(module, name, method.apply_mask(module))

                                                                      

                                                                          

            module.register_forward_pre_hook(method)



        except Exception as e:

            if not isinstance(method, PruningContainer):

                orig = getattr(module, name + "_orig")

                module.register_parameter(name, orig)

                del module._parameters[name + "_orig"]

            raise e



        return method



    def prune(self, t, default_mask=None, importance_scores=None):

        

        if importance_scores is not None:

            assert importance_scores.shape == t.shape, (

                "importance_scores should have the same shape as tensor t"

            )

        else:

            importance_scores = t

        default_mask = default_mask if default_mask is not None else torch.ones_like(t)

        return t * self.compute_mask(importance_scores, default_mask=default_mask)



    def remove(self, module):

        

                                                                            

        assert self._tensor_name is not None, (

            f"Module {module} has to be pruned            before pruning can be removed"

        )                            



                                                          

        weight = self.apply_mask(module)                  



                          

        if hasattr(module, self._tensor_name):

            delattr(module, self._tensor_name)

        orig = module._parameters[self._tensor_name + "_orig"]

        orig.data = weight.data

        del module._parameters[self._tensor_name + "_orig"]

        del module._buffers[self._tensor_name + "_mask"]

        setattr(module, self._tensor_name, orig)





class PruningContainer(BasePruningMethod):

    



    def __init__(self, *args):

        self._pruning_methods: tuple[BasePruningMethod, ...] = ()

        if not isinstance(args, Iterable):               

            self._tensor_name = args._tensor_name

            self.add_pruning_method(args)

        elif len(args) == 1:                          

            self._tensor_name = args[0]._tensor_name

            self.add_pruning_method(args[0])

        else:                                                                

            for method in args:

                self.add_pruning_method(method)



    def add_pruning_method(self, method):

        

                                                                   

        if not isinstance(method, BasePruningMethod) and method is not None:

            raise TypeError(f"{type(method)} is not a BasePruningMethod subclass")

        elif method is not None and self._tensor_name != method._tensor_name:

            raise ValueError(

                "Can only add pruning methods acting on "

                f"the parameter named '{self._tensor_name}' to PruningContainer {self}."

                + f" Found '{method._tensor_name}'"

            )

                                                             

        self._pruning_methods += (method,)                          



    def __len__(self):

        return len(self._pruning_methods)



    def __iter__(self):

        return iter(self._pruning_methods)



    def __getitem__(self, idx):

        return self._pruning_methods[idx]



    def compute_mask(self, t, default_mask):

        



        def _combine_masks(method, t, mask):

            

            new_mask = mask                                

            new_mask = new_mask.to(dtype=t.dtype)



                                                                                 

            if method.PRUNING_TYPE == "unstructured":

                                                        

                slc = mask == 1



                                                                         

                             

            elif method.PRUNING_TYPE == "structured":

                if not hasattr(method, "dim"):

                    raise AttributeError(

                        "Pruning methods of PRUNING_TYPE "

                        '"structured" need to have the attribute `dim` defined.'

                    )



                                                                               

                                                                   

                n_dims = t.dim()                                  

                dim = method.dim

                                           

                if dim < 0:

                    dim = n_dims + dim

                                                                           

                if dim < 0:

                    raise IndexError(

                        f"Index is out of bounds for tensor with dimensions {n_dims}"

                    )

                                                                                

                keep_channel = mask.sum(dim=[d for d in range(n_dims) if d != dim]) != 0

                                                        

                slc = [slice(None)] * n_dims

                slc[dim] = keep_channel



            elif method.PRUNING_TYPE == "global":

                n_dims = len(t.shape)                                  

                slc = [slice(None)] * n_dims



            else:

                raise ValueError(f"Unrecognized PRUNING_TYPE {method.PRUNING_TYPE}")



                                                                        

            if isinstance(slc, list):

                slc = tuple(slc)

            partial_mask = method.compute_mask(t[slc], default_mask=mask[slc])

            new_mask[slc] = partial_mask.to(dtype=new_mask.dtype)



            return new_mask



        method = self._pruning_methods[-1]

        mask = _combine_masks(method, t, default_mask)

        return mask





class Identity(BasePruningMethod):

    



    PRUNING_TYPE = "unstructured"



    def compute_mask(self, t, default_mask):

        mask = default_mask

        return mask



    @classmethod

    def apply(cls, module, name):                          

        

        return super().apply(module, name)





class RandomUnstructured(BasePruningMethod):

    



    PRUNING_TYPE = "unstructured"



    def __init__(self, amount):

                                                   

        _validate_pruning_amount_init(amount)

        self.amount = amount



    def compute_mask(self, t, default_mask):

                                                                             

                         

        tensor_size = t.nelement()

                                                          

                                   

        nparams_toprune = _compute_nparams_toprune(self.amount, tensor_size)

                                                                              

                                                

        _validate_pruning_amount(nparams_toprune, tensor_size)



        mask = default_mask.clone(memory_format=torch.contiguous_format)



        if nparams_toprune != 0:                                       

            prob = torch.rand_like(t)

            topk = torch.topk(prob.view(-1), k=nparams_toprune)

            mask.view(-1)[topk.indices] = 0



        return mask



    @classmethod

    def apply(cls, module, name, amount):                          

        

        return super().apply(module, name, amount=amount)





class L1Unstructured(BasePruningMethod):

    



    PRUNING_TYPE = "unstructured"



    def __init__(self, amount):

                                                   

        _validate_pruning_amount_init(amount)

        self.amount = amount



    def compute_mask(self, t, default_mask):

                                                                             

                         

        tensor_size = t.nelement()

                                                          

                                   

        nparams_toprune = _compute_nparams_toprune(self.amount, tensor_size)

                                                                              

                                                

        _validate_pruning_amount(nparams_toprune, tensor_size)



        mask = default_mask.clone(memory_format=torch.contiguous_format)



        if nparams_toprune != 0:                                       

                                                                

                                  

            topk = torch.topk(torch.abs(t).view(-1), k=nparams_toprune, largest=False)

                                                 

            mask.view(-1)[topk.indices] = 0



        return mask



    @classmethod

    def apply(cls, module, name, amount, importance_scores=None):                          

        

        return super().apply(

            module, name, amount=amount, importance_scores=importance_scores

        )





class RandomStructured(BasePruningMethod):

    



    PRUNING_TYPE = "structured"



    def __init__(self, amount, dim=-1):

                                           

        _validate_pruning_amount_init(amount)

        self.amount = amount

        self.dim = dim



    def compute_mask(self, t, default_mask):

        

                                                                           

                                                    

        _validate_structured_pruning(t)



                                                                              

        _validate_pruning_dim(t, self.dim)



                                                                                

                                              

        tensor_size = t.shape[self.dim]

                                                          

                                   

        nparams_toprune = _compute_nparams_toprune(self.amount, tensor_size)

                                                                              

                                                

        _validate_pruning_amount(nparams_toprune, tensor_size)



                                                                              

                                                             

                                             

        def make_mask(t, dim, nchannels, nchannels_toprune):

                                                                             

            prob = torch.rand(nchannels)

                                                                          

                                                                          

            threshold = torch.kthvalue(prob, k=nchannels_toprune).values

            channel_mask = prob > threshold



            mask = torch.zeros_like(t)

            slc = [slice(None)] * len(t.shape)

            slc[dim] = channel_mask

            slc = tuple(slc)

            mask[slc] = 1

            return mask



        if nparams_toprune == 0:                                       

            mask = default_mask

        else:

                                                                        

                                

            mask = make_mask(t, self.dim, tensor_size, nparams_toprune)

            mask *= default_mask.to(dtype=mask.dtype)

        return mask



    @classmethod

    def apply(cls, module, name, amount, dim=-1):                          

        

        return super().apply(module, name, amount=amount, dim=dim)





class LnStructured(BasePruningMethod):

    



    PRUNING_TYPE = "structured"



    def __init__(self, amount, n, dim=-1):

                                           

        _validate_pruning_amount_init(amount)

        self.amount = amount

        self.n = n

        self.dim = dim



    def compute_mask(self, t, default_mask):

        

                                                                           

                                                    

        _validate_structured_pruning(t)

                                                                              

        _validate_pruning_dim(t, self.dim)



                                                                                

                                              

        tensor_size = t.shape[self.dim]

                                                          

                                   

        nparams_toprune = _compute_nparams_toprune(self.amount, tensor_size)

        nparams_tokeep = tensor_size - nparams_toprune

                                                                              

                                                

        _validate_pruning_amount(nparams_toprune, tensor_size)



                                                                          

                                                                         

                

        norm = _compute_norm(t, self.n, self.dim)

                                                            

                                                        

        topk = torch.topk(norm, k=nparams_tokeep, largest=True)

                                             



                                                                              

                                                             

                                             

        def make_mask(t, dim, indices):

                            

            mask = torch.zeros_like(t)

                                                                 

            slc = [slice(None)] * len(t.shape)

                                                         

                                                                            

            slc[dim] = indices

            slc = tuple(slc)

                                                                       

                                             

            mask[slc] = 1

            return mask



        if nparams_toprune == 0:                                       

            mask = default_mask

        else:

            mask = make_mask(t, self.dim, topk.indices)

            mask *= default_mask.to(dtype=mask.dtype)



        return mask



    @classmethod

    def apply(cls, module, name, amount, n, dim, importance_scores=None):                          

        

        return super().apply(

            module,

            name,

            amount=amount,

            n=n,

            dim=dim,

            importance_scores=importance_scores,

        )





class CustomFromMask(BasePruningMethod):

    PRUNING_TYPE = "global"



    def __init__(self, mask):

        self.mask = mask



    def compute_mask(self, t, default_mask):

        assert default_mask.shape == self.mask.shape

        mask = default_mask * self.mask.to(dtype=default_mask.dtype)

        return mask



    @classmethod

    def apply(cls, module, name, mask):                          

        

        return super().apply(module, name, mask=mask)





def identity(module, name):

    

    Identity.apply(module, name)

    return module





def random_unstructured(module, name, amount):

    

    RandomUnstructured.apply(module, name, amount)

    return module





def l1_unstructured(module, name, amount, importance_scores=None):

    

    L1Unstructured.apply(

        module, name, amount=amount, importance_scores=importance_scores

    )

    return module





def random_structured(module, name, amount, dim):

    

    RandomStructured.apply(module, name, amount, dim)

    return module





def ln_structured(module, name, amount, n, dim, importance_scores=None):

    

    LnStructured.apply(

        module, name, amount, n, dim, importance_scores=importance_scores

    )

    return module





def global_unstructured(parameters, pruning_method, importance_scores=None, **kwargs):

    

                                                        

    if not isinstance(parameters, Iterable):

        raise TypeError("global_unstructured(): parameters is not an Iterable")



    importance_scores = importance_scores if importance_scores is not None else {}

    if not isinstance(importance_scores, dict):

        raise TypeError("global_unstructured(): importance_scores must be of type dict")



                                                                              

    relevant_importance_scores = torch.nn.utils.parameters_to_vector(

        [

            importance_scores.get((module, name), getattr(module, name))

            for (module, name) in parameters

        ]

    )

                                                                             

                                       

    default_mask = torch.nn.utils.parameters_to_vector(

        [

            getattr(module, name + "_mask", torch.ones_like(getattr(module, name)))

            for (module, name) in parameters

        ]

    )



                                                                            

                                                              

    container = PruningContainer()

    container._tensor_name = "temp"                                     

    method = pruning_method(**kwargs)

    method._tensor_name = "temp"                                        

    if method.PRUNING_TYPE != "unstructured":

        raise TypeError(

            'Only "unstructured" PRUNING_TYPE supported for '

            f"the `pruning_method`. Found method {pruning_method} of type {method.PRUNING_TYPE}"

        )



    container.add_pruning_method(method)



                                                                          

                                                                

    final_mask = container.compute_mask(relevant_importance_scores, default_mask)



                                                                       

    pointer = 0

    for module, name in parameters:

        param = getattr(module, name)

                                     

        num_param = param.numel()

                                    

        param_mask = final_mask[pointer : pointer + num_param].view_as(param)

                                                                           

                                                                

        custom_from_mask(module, name, mask=param_mask)



                                                                  

        pointer += num_param





def custom_from_mask(module, name, mask):

    

    CustomFromMask.apply(module, name, mask)

    return module





def remove(module, name):

    

    for k, hook in module._forward_pre_hooks.items():

        if isinstance(hook, BasePruningMethod) and hook._tensor_name == name:

            hook.remove(module)

            del module._forward_pre_hooks[k]

            return module



    raise ValueError(

        f"Parameter '{name}' of module {module} has to be pruned before pruning can be removed"

    )





def is_pruned(module):

    

    for _, submodule in module.named_modules():

        for hook in submodule._forward_pre_hooks.values():

            if isinstance(hook, BasePruningMethod):

                return True

    return False





def _validate_pruning_amount_init(amount):

    

    if not isinstance(amount, numbers.Real):

        raise TypeError(f"Invalid type for amount: {amount}. Must be int or float.")



    if (isinstance(amount, numbers.Integral) and amount < 0) or (

        not isinstance(amount, numbers.Integral)                   

        and (float(amount) > 1.0 or float(amount) < 0.0)

    ):

        raise ValueError(

            f"amount={amount} should either be a float in the range [0, 1] or a non-negative integer"

        )





def _validate_pruning_amount(amount, tensor_size):

    

                                                                      

                                                                         

                                                                        



    if isinstance(amount, numbers.Integral) and amount > tensor_size:

        raise ValueError(

            f"amount={amount} should be smaller than the number of parameters to prune={tensor_size}"

        )





def _validate_structured_pruning(t):

    

    shape = t.shape

    if len(shape) <= 1:

        raise ValueError(

            "Structured pruning can only be applied to "

            "multidimensional tensors. Found tensor of shape "

            f"{shape} with {len(shape)} dims"

        )





def _compute_nparams_toprune(amount, tensor_size):

    

                                                                     

    if isinstance(amount, numbers.Integral):

        return amount

    else:

        return round(amount * tensor_size)





def _validate_pruning_dim(t, dim):

    

    if dim >= t.dim():

        raise IndexError(f"Invalid index {dim} for tensor of size {t.shape}")





def _compute_norm(t, n, dim):

    

                                                             

    dims = list(range(t.dim()))

                               

    if dim < 0:

        dim = dims[dim]

    dims.remove(dim)



    norm = torch.norm(t, p=n, dim=dims)

    return norm

