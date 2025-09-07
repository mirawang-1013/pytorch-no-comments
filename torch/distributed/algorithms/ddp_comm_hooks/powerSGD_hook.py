                          

import logging

import math

from collections import defaultdict



import torch

import torch.distributed as dist

from torch.distributed import distributed_c10d

from torch.utils._typing_utils import not_none



from . import default_hooks as default





__all__ = ["PowerSGDState", "powerSGD_hook", "batched_powerSGD_hook"]



logger = logging.getLogger(__name__)





def _orthogonalize(matrices, epsilon=0):

    

    assert len(matrices.shape) == 3 and matrices.shape[2] <= matrices.shape[1]



    num_matrices = matrices.shape[0]

    rank = matrices.shape[2]

    dtype = matrices.dtype

    if rank <= 2 or dtype in [torch.float16, torch.bfloat16]:

        _orthogonalize_gram_schmidt(matrices, epsilon=epsilon)

    else:

        torch.linalg.qr(

            matrices,

            out=(

                matrices,

                torch.empty(

                    num_matrices, rank, rank, device=matrices.device, dtype=dtype

                ),

            ),

        )





def _orthogonalize_gram_schmidt(matrices, epsilon=0):

    

    num_cols = matrices.shape[2]

    for i in range(num_cols):

                                    

        col = matrices[:, :, i : i + 1]

                                                                                             

                                                                                                                     

                                

        if epsilon == 0:

                                                                       

                                                                                                                 

            try:

                col /= torch.norm(col, dim=1, keepdim=True)

            except ZeroDivisionError:

                logger.error(

                    "The matrices to be orthogonalized has at least a column of all 0s. Please set a small value such as 1e-8 "

                    "as `orthogonalization_epsilon` in PowerSGD state."

                )

                                                     

                col.fill_(0.0)

        else:

            col /= torch.norm(col, dim=1, keepdim=True) + epsilon

                                               

        if i + 1 < num_cols:

            rest = matrices[:, :, i + 1 :]

            rest -= torch.sum(col * rest, dim=1, keepdim=True) * col





def _should_compress(

    num_rows, num_cols, matrix_approximation_rank, min_compression_rate

):

                  

    uncompressed_size = num_rows * num_cols

    compressed_size = (num_rows + num_cols) * matrix_approximation_rank

    return (

        compressed_size * min_compression_rate < uncompressed_size,

        uncompressed_size,

        compressed_size,

    )





def _report_compression_stats(bucket, state):

    

    if bucket.is_last() and state.iter >= state.next_stats_report:

        stats = state.compression_stats()

        logger.info(

            "Compression stats: iter %s, total before compression %s, total after compression %s, "

            "rate %s",

            state.iter,

            stats[1],

            stats[2],

            stats[0],

        )

        state.next_stats_report = state.iter + state.compression_stats_logging_frequency





class PowerSGDState:

                  



    __slots__ = [

        "process_group",

                                                                                           

        "matrix_approximation_rank",

        "start_powerSGD_iter",

                                                                                         

        "min_compression_rate",

        "orthogonalization_epsilon",

                                                                                                                   

        "use_error_feedback",

        "warm_start",

        "batch_tensors_with_same_shape",

                                              

        "rng",

        "error_dict",

        "p_memory_dict",

        "q_memory_dict",

        "iter",

                                                               

        "total_numel_before_compression",

        "total_numel_after_compression",

        "compression_stats_logging_frequency",

        "next_stats_report",

    ]



    def __init__(

        self,

        process_group,

        matrix_approximation_rank=1,

        start_powerSGD_iter=1_000,

        min_compression_rate=2,

        use_error_feedback=True,

        warm_start=True,

        orthogonalization_epsilon=0,

        random_seed=0,

        compression_stats_logging_frequency=10_000,

        batch_tensors_with_same_shape: bool = False,

    ):

        logger.info(

            "PowerSGD config: matrix_approximation_rank = %s; start_powerSGD_iter = %s; "

            "min_compression_rate = %s; orthogonalization_epsilon = %s; use_error_feedback = %s; warm_start = %s; "

            "random_seed = %s; compression_stats_logging_frequency = %s; batch_tensors_with_same_shape = %s",

            matrix_approximation_rank,

            start_powerSGD_iter,

            min_compression_rate,

            orthogonalization_epsilon,

            use_error_feedback,

            warm_start,

            random_seed,

            compression_stats_logging_frequency,

            batch_tensors_with_same_shape,

        )



        self.process_group = process_group

        self.matrix_approximation_rank = matrix_approximation_rank

                                                                                                 

                                                                                

                                                                              

                                                                                               

                                                                                      

                                                                                    

                                            

                                                          

                                                                                              

                                                                                  

                                                                                          

        if (use_error_feedback or warm_start) and start_powerSGD_iter <= 1:

            raise ValueError(

                "Expect `start_powerSGD_iter` > 1 if `use_error_feedback` or `warm_start` is enabled, "

                "because PowerSGD can only be applied after the first two iterations in DDP."

            )

        self.start_powerSGD_iter = start_powerSGD_iter

        self.min_compression_rate = min_compression_rate

                                                                                        

                                                  

                                                                                                           

                                                                          

                                                                                         

                                                                                                               

                                                                                    

                                                                             

        self.use_error_feedback = use_error_feedback

                                                                      

                                                                                    

                                                                                               

                                            

                                                       

        self.warm_start = warm_start

                                                                                                                     

        self.orthogonalization_epsilon = orthogonalization_epsilon

                                                                                                             

                                                         

                                                                                                                            

                                                

                                                                                      

        import numpy as np



        self.rng = np.random.RandomState(random_seed)

                                                                                

                                                                                       

        self.error_dict: dict[int, torch.Tensor] = {}

        self.p_memory_dict: dict[int, torch.Tensor] = {}

        self.q_memory_dict: dict[int, torch.Tensor] = {}

                                              

        self.iter = 0

                                        

        self.total_numel_before_compression = 0

        self.total_numel_after_compression = 0

                                                                                               

                                                                     

        self.compression_stats_logging_frequency = max(

            1, compression_stats_logging_frequency

        )

        self.next_stats_report = 0

                                                                                                               

                                                                                                             

                                                                                                              

                                  

                                                                             

        self.batch_tensors_with_same_shape = batch_tensors_with_same_shape



    def __getstate__(self):

        

        logger.warning(

            "NOTE: Process group is not serializable and excluded from a saved state."

        )

        return {

            slot: getattr(self, slot)

            for slot in self.__slots__

            if slot != "process_group"

        }



    def __setstate__(self, state):

        

        self.process_group = distributed_c10d._get_default_group()

        logger.warning(

            "NOTE: Process group will be set to a default group (i.e. the world size).\
                If a different group is desired, please set `self.process_group` after PowerSGD state is loaded."

        )

        for slot, value in state.items():

            setattr(self, slot, value)



    def maybe_increase_iter(self, bucket):

        

                                                                         

                                                          

        if bucket.is_last():

            self.iter += 1



        if self.iter == self.start_powerSGD_iter:

            logger.info("Start to apply PowerSGD after %s iterations.", self.iter)



    def compression_stats(self):

                      

        compress_rate = (

            self.total_numel_before_compression / self.total_numel_after_compression

            if self.total_numel_after_compression > 0

            else 0

        )

        return (

            compress_rate,

            self.total_numel_before_compression,

            self.total_numel_after_compression,

        )





def powerSGD_hook(

    state: PowerSGDState, bucket: dist.GradBucket

) -> torch.futures.Future[torch.Tensor]:

                  

    process_group = state.process_group

    group_to_use = (

        process_group if process_group is not None else not_none(dist.group.WORLD)

    )

    world_size = group_to_use.size()



                                                

    input_tensor = bucket.buffer()



                                                                          

    if state.iter < state.start_powerSGD_iter:

        state.maybe_increase_iter(bucket)

        return default._allreduce_fut(group_to_use, input_tensor)



                                                            

    device = input_tensor.device

    dtype = input_tensor.dtype



                                                                       

    bucket_index = bucket.index()

    input_tensor_cp = None

    total_length = input_tensor.shape[0]

    if state.use_error_feedback:

        if bucket_index in state.error_dict:

            input_tensor.add_(state.error_dict[bucket_index])

        else:

            logger.info(

                "A zero tensor of length %s that represents local error is created.",

                total_length,

            )

            state.error_dict[bucket_index] = torch.zeros(

                total_length, device=device, dtype=dtype

            )



                                          

                                                                             

                                                                                  

        input_tensor_cp = input_tensor.detach().clone()



                                                                                        

    tensors = bucket.gradients()



                                                     

                                                                                                            

    tensors_to_compress, uncompressed_tensors = [], []

    total_Ps_size = 0

    total_Qs_size = 0

    for tensor in tensors:

        matrix = tensor.view(tensor.shape[0], -1)

        n, m = matrix.shape

        matrix_approximation_rank = min(n, m, state.matrix_approximation_rank)

        compress_test = _should_compress(

            n, m, matrix_approximation_rank, state.min_compression_rate

        )

        state.total_numel_before_compression += compress_test[1]

        if compress_test[0]:

            tensors_to_compress.append(matrix)

            total_Ps_size += n * matrix_approximation_rank

            total_Qs_size += m * matrix_approximation_rank

            state.total_numel_after_compression += compress_test[2]

        else:

            uncompressed_tensors.append(tensor)

            state.total_numel_after_compression += compress_test[1]



    _report_compression_stats(bucket, state)



                                           

                                                                            

    uncompressed_tensors_memory = (

        torch.cat([tensor.view(-1) for tensor in uncompressed_tensors])

        if uncompressed_tensors

        else torch.tensor([], device=device, dtype=dtype)

    )



                                                             

                                                                        

                                                                                        

                                                                                                          

    need_randomize_qs = False

    if not state.warm_start or bucket_index not in state.p_memory_dict:

        need_randomize_qs = True

                                                                                        

                                                        

        if state.warm_start:

            logger.info(

                "Allocating contiguous memory of length %s for Ps, and of length %s for Qs, respectively.",

                total_Ps_size,

                total_Qs_size,

            )

        state.p_memory_dict[bucket_index] = torch.empty(

            total_Ps_size, device=device, dtype=dtype

        )

        state.q_memory_dict[bucket_index] = torch.empty(

            total_Qs_size, device=device, dtype=dtype

        )



                                         

    shape_to_tensors = defaultdict(list)

    for tensor in tensors_to_compress:

        shape_to_tensors[tensor.shape].append(tensor)



                                                                                                      

                                                         

    def maybe_batched_tensors_to_compress():

        for tensors in shape_to_tensors.values():

            if state.batch_tensors_with_same_shape:

                batch_size = len(tensors)

                if batch_size == 1:

                                                            

                    yield tensors[0].unsqueeze(0)

                else:

                    yield torch.stack(tensors)

            else:

                for tensor in tensors:

                    yield tensor.unsqueeze(0)



                                                          

    tensors_to_compress = []

    ps = []

    qs = []

    p_idx = 0

    q_idx = 0

    for tensor in maybe_batched_tensors_to_compress():

        batch_size, n, m = tensor.shape

        matrix_approximation_rank = min(n, m, state.matrix_approximation_rank)

        tensors_to_compress.append(tensor)

        ps.append(

            state.p_memory_dict[bucket_index][

                p_idx : p_idx + batch_size * n * matrix_approximation_rank

            ].view(batch_size, n, matrix_approximation_rank)

        )

        qs.append(

            state.q_memory_dict[bucket_index][

                q_idx : q_idx + batch_size * m * matrix_approximation_rank

            ].view(batch_size, m, matrix_approximation_rank)

        )

        p_idx += batch_size * n * matrix_approximation_rank

        q_idx += batch_size * m * matrix_approximation_rank



                                                                                                                

                                                                    

    if not need_randomize_qs:

        for q in qs:

            _orthogonalize(q, state.orthogonalization_epsilon)

    else:

        with torch.random.fork_rng(devices=[]):

                                                                                                                                

                                                                                                          

                                                    

                                                                                  

                                                                                                        

            torch.manual_seed(state.rng.randint(1_000_000_000))

            for q in qs:

                q.copy_(

                    torch.randn(

                        *q.shape,

                        device="cpu",

                        dtype=dtype,

                    )

                )

                _orthogonalize(q, state.orthogonalization_epsilon)



                 

    for tensor, q, p in zip(tensors_to_compress, qs, ps):

        torch.bmm(tensor, q, out=p)



                                                             

                                                                                                                                

                                                                          

    allreduce_contiguous_uncompressed_tensors_fut = dist.all_reduce(

        uncompressed_tensors_memory, group=group_to_use, async_op=True

    ).get_future()



    def unpack_uncompressed_tensors_and_allreduce_ps(fut):

        uncompressed_tensors_memory = fut.value()[0].div_(world_size)

        idx = 0

        for tensor in uncompressed_tensors:

            tensor.copy_(

                uncompressed_tensors_memory[idx : idx + tensor.numel()].view_as(tensor)

            )

            idx += tensor.numel()



                                                                                            

        return (

            dist.all_reduce(

                state.p_memory_dict[bucket_index], group=group_to_use, async_op=True

            )

            .get_future()

            .wait()[0]

        )



    def compute_qs(fut):

        state.p_memory_dict[bucket_index] = fut.value()

        for p in ps:

            _orthogonalize(p, state.orthogonalization_epsilon)



                     

        for tensor, p, q in zip(tensors_to_compress, ps, qs):

            torch.bmm(tensor.transpose(1, 2), p, out=q)



                                                                                    

                                                               

                                                                                       



                       

        return (

            dist.all_reduce(

                state.q_memory_dict[bucket_index], group=group_to_use, async_op=True

            )

            .get_future()

            .wait()[0]

        )



    def decompress(fut):

        state.q_memory_dict[bucket_index] = fut.value().div_(world_size)



        for p, q, tensor in zip(ps, qs, tensors_to_compress):

            torch.bmm(p, q.transpose(1, 2), out=tensor)



                                                       

        if state.batch_tensors_with_same_shape:

            for tensor in tensors_to_compress:

                if tensor.shape[0] == 1:

                                                                                           

                    continue

                original_tensors = shape_to_tensors[tensor.shape[1:]]

                for i, original_tensor in enumerate(original_tensors):

                    original_tensor.copy_(tensor[i])



        if torch.cuda.is_available():

            torch.cuda.synchronize(device)



        if state.use_error_feedback:

                                        

            assert input_tensor_cp is not None

            state.error_dict[bucket_index] = input_tensor_cp - input_tensor

        if not state.warm_start:

            state.p_memory_dict.clear()

            state.q_memory_dict.clear()



        state.maybe_increase_iter(bucket)



        return input_tensor



    return (

        allreduce_contiguous_uncompressed_tensors_fut.then(

            unpack_uncompressed_tensors_and_allreduce_ps

        )

        .then(compute_qs)

        .then(decompress)

    )





def batched_powerSGD_hook(

    state: PowerSGDState, bucket: dist.GradBucket

) -> torch.futures.Future[torch.Tensor]:

                  

    process_group = state.process_group

    group_to_use = (

        process_group if process_group is not None else not_none(dist.group.WORLD)

    )

    world_size = group_to_use.size()



                                                

    input_tensor = bucket.buffer()



                                                                          

    if state.iter < state.start_powerSGD_iter:

        state.maybe_increase_iter(bucket)

        return default._allreduce_fut(group_to_use, input_tensor)



                                                            

    device = input_tensor.device

    total_length = input_tensor.shape[0]

    state.total_numel_before_compression += total_length



                                                                                 

    square_side_length = math.ceil(math.sqrt(total_length))

    state.total_numel_after_compression += (

        square_side_length * state.matrix_approximation_rank * 2

    )

    padded_total_length = square_side_length**2

    input_tensor.resize_(padded_total_length)

    input_tensor[total_length:padded_total_length].fill_(0)



    _report_compression_stats(bucket, state)



                                                                       

    bucket_index = bucket.index()

    input_tensor_cp = None

    if state.use_error_feedback:

        if bucket_index in state.error_dict:

            input_tensor.add_(state.error_dict[bucket_index])

        else:

            logger.info(

                "A zero tensor of length %s that represents local error is created.",

                padded_total_length,

            )

            state.error_dict[bucket_index] = torch.zeros(

                padded_total_length, device=device, dtype=input_tensor.dtype

            )



                                          

                                                                             

                                                                                  

        input_tensor_cp = input_tensor.detach().clone()

    matrix = input_tensor.view(square_side_length, square_side_length)



                                                            

                                                                                                        

    if not state.warm_start or bucket_index not in state.p_memory_dict:

                                                                                        

                                                        

        if state.warm_start:

            logger.info(

                "Initializing low-rank tensors P and Q, each of which has a shape of %s x %s.",

                square_side_length,

                state.matrix_approximation_rank,

            )



        def create_low_rank_tensor(fill_random_values, rng):

            

            if fill_random_values:

                with torch.random.fork_rng(devices=[]):

                                                                                                         

                                                    

                                                                                                                  

                                                            

                                                                                          

                                                                                             

                    torch.manual_seed(rng.randint(1_000_000_000))

                    return torch.randn(

                        square_side_length,

                        state.matrix_approximation_rank,

                        device="cpu",

                        dtype=input_tensor.dtype,

                    ).to(device)

            else:

                return torch.empty(

                    square_side_length,

                    state.matrix_approximation_rank,

                    device=device,

                    dtype=input_tensor.dtype,

                )



        state.p_memory_dict[bucket_index] = create_low_rank_tensor(

            fill_random_values=False, rng=state.rng

        )

        state.q_memory_dict[bucket_index] = create_low_rank_tensor(

            fill_random_values=True, rng=state.rng

        )

    _orthogonalize(state.q_memory_dict[bucket_index])



    torch.matmul(

        matrix, state.q_memory_dict[bucket_index], out=state.p_memory_dict[bucket_index]

    )

    allreduce_p_fut = dist.all_reduce(

        state.p_memory_dict[bucket_index], group=group_to_use, async_op=True

    ).get_future()



    def compute_q(fut):

        state.p_memory_dict[bucket_index] = fut.value()[0]

        _orthogonalize(state.p_memory_dict[bucket_index])



        torch.matmul(

            matrix.t(),

            state.p_memory_dict[bucket_index],

            out=state.q_memory_dict[bucket_index],

        )



                                                                                    

                                                               

                                                                                       



        return (

            dist.all_reduce(

                state.q_memory_dict[bucket_index], group=group_to_use, async_op=True

            )

            .get_future()

            .wait()[0]

        )



    def decompress(fut):

        state.q_memory_dict[bucket_index] = fut.value().div_(world_size)

        torch.matmul(

            state.p_memory_dict[bucket_index],

            state.q_memory_dict[bucket_index].t(),

            out=matrix,

        )



        if state.use_error_feedback:

                                        

            assert input_tensor_cp is not None

            state.error_dict[bucket_index] = input_tensor_cp - input_tensor

                                                                              

                                                            

        if torch.cuda.is_available():

            torch.cuda.synchronize(device)

        if not state.warm_start:

            state.p_memory_dict.clear()

            state.q_memory_dict.clear()

        ret = input_tensor.resize_(total_length)



        state.maybe_increase_iter(bucket)



        return ret



    return allreduce_p_fut.then(compute_q).then(decompress)

