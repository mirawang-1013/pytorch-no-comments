                          



import torch.distributed as dist

from torch._C._distributed_c10d import FakeProcessGroup





class FakeStore(dist.Store):

    





def _create_fake_pg(common_opts, backend_opts):

    

    return FakeProcessGroup(

        common_opts.group_rank, common_opts.group_size, backend_opts

    )





dist.Backend.register_backend(

    "fake", _create_fake_pg, extended_api=True, devices=["cpu", "cuda", "hpu"]

)

