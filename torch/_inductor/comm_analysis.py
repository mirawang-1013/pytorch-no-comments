import functools

import math

from enum import IntEnum



import sympy



import torch



from . import ir

from .utils import get_dtype_size, sympy_product

from .virtualized import V





class NCCL_COLL(IntEnum):

    ALL_REDUCE = 0

    ALL_GATHER = 1

    REDUCE_SCATTER = 2





class NVIDIA_GPU_TYPE(IntEnum):

    VOLTA = 0

    AMPERE = 1

    HOPPER = 2





@functools.lru_cache

def get_gpu_type() -> NVIDIA_GPU_TYPE:

    gpu_info = torch.utils.collect_env.get_gpu_info(torch.utils.collect_env.run) or ""

    if "V100" in gpu_info:

        return NVIDIA_GPU_TYPE.VOLTA

    elif "A100" in gpu_info:

        return NVIDIA_GPU_TYPE.AMPERE

    elif "H100" in gpu_info:

        return NVIDIA_GPU_TYPE.HOPPER

    else:

                                            

        return NVIDIA_GPU_TYPE.AMPERE





def get_collective_type(node: ir.IRNode) -> NCCL_COLL:

    if not isinstance(node, ir._CollectiveKernel):

        raise ValueError(f"node is not a collective kernel: {node}")



    kernel_name = node.python_kernel_name

    assert kernel_name is not None

    if "all_reduce" in kernel_name:

        return NCCL_COLL.ALL_REDUCE

    elif "all_gather" in kernel_name:

        return NCCL_COLL.ALL_GATHER

    elif "reduce_scatter" in kernel_name:

        return NCCL_COLL.REDUCE_SCATTER

    else:

        raise ValueError(f"Unsupported collective kernel: {kernel_name}")





def get_collective_input_size_bytes(node: ir.IRNode) -> int:

    sz_bytes = 0

    for inp in node.inputs:                              

        numel = sympy_product(inp.layout.size)

        if isinstance(numel, sympy.Integer):

                                 

            numel = int(numel)

        else:

            numel = V.graph.sizevars.size_hint(numel, fallback=0)

        sz_bytes += numel * get_dtype_size(inp.layout.dtype)

    return sz_bytes





def get_collective_group_size(node: ir.IRNode) -> int:

    if isinstance(node, ir._CollectiveKernel) and not isinstance(node, ir._WaitKernel):

        from torch.distributed.distributed_c10d import _get_group_size_by_name



        return _get_group_size_by_name(node.constant_args[-1])

    else:

        raise TypeError(f"Unsupported collective type: {node}")





                                                                                                                    

                                                                                                                    

                                                                                                                    





class NCCL_HW(IntEnum):

    NVLINK = 0

    PCI = 1

    NET = 2





class NCCL_ALGO(IntEnum):

    TREE = 0

    RING = 1





class NCCL_PROTO(IntEnum):

                                                           

                                                                                                            

                                                                                                                  

    LL = 0               

                                        

                





                 

                                  

                                                                             

baseLat = [

          

    [

        6.8,      

    ],

          

    [

        6.6,      

    ],

]



                 

                                                 

hwLat = [

            

    [

        [0.6],             

        [0.6],             

    ],

         

    [

        [1.0],             

        [1.0],             

    ],

         

    [

        [5.0],             

        [2.7],             

    ],

]





                          

llMaxBws = [

                                

    [

        39.0,

        39.0,

        20.4,

    ],

                             

    [

        87.7,

        22.5,                      

        19.0,

    ],

                             

    [

        87.7,

        22.5,                      

        19.0,

    ],

]





def estimate_nccl_collective_runtime(node: ir.IRNode) -> float:

    

    tensor_storage_size_bytes = get_collective_input_size_bytes(node)

                         

    tensor_storage_size_GB = tensor_storage_size_bytes / 1024 / 1024 / 1024



                                                                                                          

                                                                                  

    num_gpus_per_node = 8

    group_size = get_collective_group_size(node)

    nNodes = math.ceil(group_size / num_gpus_per_node)

    nRanks = group_size                                                                           



    if nRanks <= 1:

        return 0



                            

    nccl_algo = NCCL_ALGO.RING

    nccl_proto = NCCL_PROTO.LL

    coll = get_collective_type(node)



                                                           

                                                                           



    bwIntra = torch._inductor.config.intra_node_bw

    bwInter = torch._inductor.config.inter_node_bw



    compCapIndex = get_gpu_type()

    index2 = nNodes - 1 if nNodes <= 2 else 2

                                                                                   

    index1 = compCapIndex if nNodes == 1 else 0

    llMaxBw = llMaxBws[index1][index2]



                                                        

                                                                                   

                                                         

                                                                                               

                                                                         

    bw = bwIntra if nNodes == 1 else bwInter

    nChannels = 2                          

    busBw = nChannels * bw



                               

    busBw = min(

        llMaxBw,

        busBw

        * (1.0 / 4.0 if (nNodes > 1 or coll == NCCL_COLL.ALL_REDUCE) else 1.0 / 3.0),

    )



    if coll == NCCL_COLL.ALL_REDUCE:

        nsteps = 2 * (nRanks - 1)

    elif coll in (NCCL_COLL.REDUCE_SCATTER, NCCL_COLL.ALL_GATHER):

        nsteps = nRanks - 1



                                                                                    

    ratio = (1.0 * nRanks) / nsteps                                    

    bandwidth = busBw * ratio

                           

    bandwidth_GB_per_ns = bandwidth / 1e9



                                                         

    intraHw = NCCL_HW.NVLINK



    if coll == NCCL_COLL.ALL_REDUCE:

        if nNodes > 1:

            nInterSteps = 2 * nNodes

        else:

            nInterSteps = 0

    elif coll in (NCCL_COLL.REDUCE_SCATTER, NCCL_COLL.ALL_GATHER):

        nInterSteps = nNodes - 1



                                                                    

    latency = baseLat[nccl_algo][nccl_proto]

    intraLat = hwLat[intraHw][nccl_algo][nccl_proto]

    interLat = hwLat[NCCL_HW.NET][nccl_algo][nccl_proto]



                                                                  

    netOverhead = 0.0

    if nNodes > 1:

        netOverhead = 1.0                         

    intraLat = max(intraLat, netOverhead)

    latency += (nsteps - nInterSteps) * intraLat + nInterSteps * interLat                                    

                      

    latency_ns = latency * 1e3



                                                  

    transport_ns = tensor_storage_size_GB / bandwidth_GB_per_ns

    return transport_ns + latency_ns





                                                                                                                

                                                                                                                

                                                                                                                

