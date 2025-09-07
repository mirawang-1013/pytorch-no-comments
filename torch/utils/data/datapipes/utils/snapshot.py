                          

from torch.utils.data.datapipes._hook_iterator import _SnapshotState

from torch.utils.data.datapipes.datapipe import IterDataPipe

from torch.utils.data.graph_settings import apply_random_seed





               

                                                                                    

                                                                                               

                                     

def _simple_graph_snapshot_restoration(

    datapipe: IterDataPipe, n_iterations: int, rng=None

) -> None:

    

    if datapipe._snapshot_state == _SnapshotState.Restored:

        raise RuntimeError(

            "Snapshot restoration cannot be applied. You can only restore simple snapshot to the graph "

            "if your graph has not been restored."

        )



                                                                                                      

                                                                                                                 

                                              

    datapipe.reset()                                                                                         

    apply_random_seed(datapipe, rng)



    remainder = n_iterations

    it = iter(datapipe)                                                        

    while remainder > 0:

        try:

            next(it)

            remainder -= 1

        except StopIteration as e:

            raise RuntimeError(

                f"Fast-forward {datapipe} by {n_iterations} iterations "

                "exceeds the number of samples available."

            ) from e

    datapipe._fast_forward_iterator = it

                                                                                                                



                                                                        

                                                                            

    datapipe._snapshot_state = _SnapshotState.Restored

