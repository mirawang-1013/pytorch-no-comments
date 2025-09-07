import logging

from typing import Callable, Optional



import torch

from torch._inductor.fx_passes.bucketing import (

    bucket_all_gather_by_mb,

    bucket_reduce_scatter_by_mb,

    merge_all_gather,

    merge_reduce_scatter,

)





logger: logging.Logger = logging.getLogger(__name__)

logger.setLevel(logging.INFO)





def is_graph_input(node: torch.fx.Node) -> bool:

    return node.op == "placeholder"





def is_fsdp_all_gather_wait(wait: torch.fx.Node) -> bool:

                                                               

                                        

    ag_node = wait.args[0]                                      

    return (

        is_graph_input(ag_node.args[0])                                      

        or (                                      

            ag_node.args[0].op == "call_function"                                      

            and ag_node.args[0].target                                      

            == torch.ops.prims.convert_element_type.default                                      

            and is_graph_input(ag_node.args[0].args[0])                                      

        )

    )





def is_graph_output(node: torch.fx.Node) -> bool:

    return all(user.op == "output" for user in node.users)





def is_fsdp_reduce_scatter_wait(wait: torch.fx.Node) -> bool:

    if is_graph_output(wait):

        return True



    if len(wait.users) == 1:

        user = next(iter(wait.users))

        assert user is not None

        return (

            is_graph_output(user)

            and user.op == "call_function"

            and user.target == torch.ops.prims.convert_element_type.default

        )



    return False





def bucket_fsdp_all_gather(

    gm: torch.fx.GraphModule,

    bucket_cap_mb_by_bucket_idx: Optional[Callable[[int], float]] = None,

) -> None:

    

    if bucket_cap_mb_by_bucket_idx is None:

        from torch._inductor.fx_passes.bucketing import (

            bucket_cap_mb_by_bucket_idx_default,

        )



        bucket_cap_mb_by_bucket_idx = bucket_cap_mb_by_bucket_idx_default

    assert bucket_cap_mb_by_bucket_idx is not None

    ag_buckets = bucket_all_gather_by_mb(

        gm,

        bucket_cap_mb_by_bucket_idx,

        filter_wait_node=is_fsdp_all_gather_wait,

    )

    if len(ag_buckets) == 0:

        return

    merge_all_gather(gm, ag_buckets)





def bucket_fsdp_reduce_scatter(

    gm: torch.fx.GraphModule,

    bucket_cap_mb_by_bucket_idx: Optional[Callable[[int], float]] = None,

) -> None:

    

    if bucket_cap_mb_by_bucket_idx is None:

        from torch._inductor.fx_passes.bucketing import (

            bucket_cap_mb_by_bucket_idx_default,

        )



        bucket_cap_mb_by_bucket_idx = bucket_cap_mb_by_bucket_idx_default

    rs_buckets = bucket_reduce_scatter_by_mb(

        gm,

        bucket_cap_mb_by_bucket_idx,

        filter_wait_node=is_fsdp_reduce_scatter_wait,

    )

    if len(rs_buckets) == 0:

        return

    merge_reduce_scatter(gm, rs_buckets)

