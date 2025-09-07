                     



                                                  

                      

 

                                                                       

                                                         



"""
This module contains pre-dispatch wrappers for functorch operations
that enable proper tracing in PT2 non-strict export/compile fx graph.
"""



import torch

from torch._C._functorch import (

    _add_batch_dim as _add_batch_dim_impl,

    _remove_batch_dim as _remove_batch_dim_impl,

    _vmap_decrement_nesting as _vmap_decrement_nesting_impl,

    _vmap_increment_nesting as _vmap_increment_nesting_impl,

)





def _add_batch_dim(self, batch_dim, level):

    

    from torch._export.utils import _maybe_find_pre_dispatch_tf_mode_for_export



    mode = _maybe_find_pre_dispatch_tf_mode_for_export()



    if mode:

        return torch.overrides.handle_torch_function(

            _add_batch_dim, (self,), self, batch_dim, level

        )



    res = _add_batch_dim_impl(self, batch_dim, level)

    return res





def _remove_batch_dim(self, level, batch_size, out_dim):

    

    from torch._export.utils import _maybe_find_pre_dispatch_tf_mode_for_export



    mode = _maybe_find_pre_dispatch_tf_mode_for_export()



    if mode:

        return torch.overrides.handle_torch_function(

            _remove_batch_dim, (self,), self, level, batch_size, out_dim

        )



    res = _remove_batch_dim_impl(self, level, batch_size, out_dim)

    return res





def _vmap_increment_nesting(batch_size, randomness):

    

    from torch._export.utils import _maybe_find_pre_dispatch_tf_mode_for_export



    mode = _maybe_find_pre_dispatch_tf_mode_for_export()



    if mode:

        return torch.overrides.handle_torch_function(

            _vmap_increment_nesting, (batch_size,), batch_size, randomness

        )

    res = _vmap_increment_nesting_impl(batch_size, randomness)

    return res





def _vmap_decrement_nesting():

    

    from torch._export.utils import _maybe_find_pre_dispatch_tf_mode_for_export



    mode = _maybe_find_pre_dispatch_tf_mode_for_export()



    if mode:

        return torch.overrides.handle_torch_function(

            _vmap_decrement_nesting,

            (),

        )

    return _vmap_decrement_nesting_impl()





                                               

DECOMPOSITIONS_LOADED = False

DECOMPOSITIONS_LOCK = None                                   

VMAP_DECOMPOSITIONS_LIB = None





def lazy_load_decompositions():

    

    from torch._export.utils import _maybe_find_pre_dispatch_tf_mode_for_export



    mode = _maybe_find_pre_dispatch_tf_mode_for_export()



    if mode:

        return torch.overrides.handle_torch_function(lazy_load_decompositions, ())



    global DECOMPOSITIONS_LOADED, DECOMPOSITIONS_LOCK, VMAP_DECOMPOSITIONS_LIB



    if DECOMPOSITIONS_LOADED:

        return



                               

    if DECOMPOSITIONS_LOCK is None:

        import threading



        DECOMPOSITIONS_LOCK = threading.Lock()



    with DECOMPOSITIONS_LOCK:

        if DECOMPOSITIONS_LOADED:

            return



        import os



        if not (os.environ.get("PYTORCH_JIT", "1") == "1" and __debug__):

            DECOMPOSITIONS_LOADED = True

            return



                                                                                   

                                                                                 

                                                                              

                                          

        VMAP_DECOMPOSITIONS_LIB = torch.library.Library(

            "aten", "IMPL", "FuncTorchBatched"

        )



        from torch._decomp import decomposition_table



        def _register_python_decomposition_vmap(decomp):

            if decomp in decomposition_table:

                VMAP_DECOMPOSITIONS_LIB.impl(decomp, decomposition_table[decomp])

            else:

                raise RuntimeError(f"could not find decomposition for {decomp}")



        _register_python_decomposition_vmap(torch.ops.aten.mse_loss_backward.default)

        _register_python_decomposition_vmap(

            torch.ops.aten.smooth_l1_loss_backward.default

        )

        _register_python_decomposition_vmap(torch.ops.aten.huber_loss_backward.default)

        _register_python_decomposition_vmap(torch.ops.aten.nll_loss_forward.default)

        _register_python_decomposition_vmap(torch.ops.aten.nll_loss2d_forward.default)

        _register_python_decomposition_vmap(torch.ops.aten.nll_loss_backward.default)

        _register_python_decomposition_vmap(torch.ops.aten.nll_loss2d_backward.default)

        _register_python_decomposition_vmap(torch.ops.aten.addr.default)



        DECOMPOSITIONS_LOADED = True

