                          



import torch._C._lazy

from torch.utils._pytree import tree_flatten, tree_unflatten



from .closure import add_step_closure, run_step_closures





def mark_step(device: str = "", wait=False):

    

                                                                                     

    torch._C._lazy._mark_step(device, [], wait=wait)



    run_step_closures()





def wait_device_ops(devices=None):

    

    if devices is None:

        devices = []

    torch._C._lazy._wait_device_ops(devices=devices)





def sync_multi(tensors, devices):

    

    torch._C._lazy._sync_multi(tensors, devices)





def get_tensor_id(tensor):

    

    return torch._C._lazy._get_tensor_id(tensor)





def to_cpu(tensors, devices=None):

    devices = devices or ["lazy"]



    flattened, spec = tree_flatten(tensors)

    sync_multi(flattened, devices)

    return tree_unflatten([t.to("cpu") for t in flattened], spec)





def save(tensors, *args, **kwargs):

    torch.save(to_cpu(tensors), *args, **kwargs)

