                          

import torch

import torch.distributed._shard.sharded_tensor as sharded_tensor

from torch.distributed._shard.sharded_tensor import _sharded_op_impl





def validate_param(param, param_name):

    if param is None:

        raise ValueError(f"param: {param_name} shouldn't be None!")





@_sharded_op_impl(torch.nn.init.uniform_)

def uniform_(types, args=(), kwargs=None, pg=None):

    

    validate_param(kwargs, "kwargs")

    sharded_tensor = kwargs["tensor"]

    validate_param(sharded_tensor, "tensor")

    a = kwargs["a"]

    validate_param(a, "a")

    b = kwargs["b"]

    validate_param(b, "b")



    for shard in sharded_tensor.local_shards():

        torch.nn.init.uniform_(shard.tensor, a=a, b=b)

    return sharded_tensor





@_sharded_op_impl(torch.nn.init.normal_)

def normal_(types, args=(), kwargs=None, pg=None):

    

    validate_param(kwargs, "kwargs")

    sharded_tensor = kwargs["tensor"]

    validate_param(sharded_tensor, "tensor")

    mean = kwargs["mean"]

    validate_param(mean, "mean")

    std = kwargs["std"]

    validate_param(std, "std")



    for shard in sharded_tensor.local_shards():

        torch.nn.init.normal_(shard.tensor, mean=mean, std=std)

    return sharded_tensor





@_sharded_op_impl(torch.nn.init.kaiming_uniform_)

def kaiming_uniform_(types, args=(), kwargs=None, pg=None):

    

    validate_param(kwargs, "kwargs")

    sharded_tensor = kwargs["tensor"]

    validate_param(sharded_tensor, "tensor")

    a = kwargs["a"]

    validate_param(a, "a")

    mode = kwargs["mode"]

    validate_param(mode, "mode")

    nonlinearity = kwargs["nonlinearity"]

    validate_param(nonlinearity, "nonlinearity")



    for shard in sharded_tensor.local_shards():

        torch.nn.init.kaiming_uniform_(

            shard.tensor, a=a, mode=mode, nonlinearity=nonlinearity

        )

    return sharded_tensor





@_sharded_op_impl(torch.nn.init.constant_)

def constant_(types, args=(), kwargs=None, pg=None):

    

    validate_param(kwargs, "kwargs")

    sharded_tensor = kwargs["tensor"]

    validate_param(sharded_tensor, "tensor")

    val = kwargs["val"]

    validate_param(val, "val")

    for shard in sharded_tensor.local_shards():

        torch.nn.init.constant_(shard.tensor, val=val)

    return sharded_tensor





tensor_like_creation_op_map = {

    torch.full_like: sharded_tensor.full,

    torch.empty_like: sharded_tensor.empty,

    torch.zeros_like: sharded_tensor.zeros,

    torch.ones_like: sharded_tensor.ones,

    torch.rand_like: sharded_tensor.rand,

    torch.randn_like: sharded_tensor.randn,

}





                                                       

def register_tensor_creation_op(op):

    @_sharded_op_impl(op)

    def tensor_creation_op(types, args=(), kwargs=None, pg=None):

        

        creation_op = tensor_like_creation_op_map.get(op, None)

        if creation_op is None:

            raise RuntimeError(f"Tensor creation {op} not supported!")

        if kwargs is None:

            kwargs = {}



        st = args[0]



        new_st = creation_op(st.sharding_spec(), st.size(), *args[1:], **kwargs)                          

        return new_st





register_tensor_creation_op(torch.full_like)

register_tensor_creation_op(torch.empty_like)

register_tensor_creation_op(torch.zeros_like)

register_tensor_creation_op(torch.ones_like)

register_tensor_creation_op(torch.rand_like)

register_tensor_creation_op(torch.randn_like)

