                          

import torch._C._lazy

import torch._C._lazy_ts_backend





def get_tensors_ts_device_data_node(tensors):

    

    return torch._C._lazy_ts_backend._get_tensors_ts_device_data_node(tensors)





def get_graph_hash(tensors):

    

    return torch._C._lazy._get_graph_hash(tensors)





def run_cached_graph(hash_str, graph_inputs):

    

    return torch._C._lazy_ts_backend._run_cached_graph(hash_str, graph_inputs)

