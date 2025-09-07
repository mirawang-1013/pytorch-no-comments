from collections.abc import Sequence



import torch.fx as fx





__all__ = ["set_trace"]





def set_trace(gm: fx.GraphModule) -> fx.GraphModule:

    



    def insert_pdb(body: Sequence[str]) -> list[str]:

        return ["import pdb; pdb.set_trace()\n", *body]



    with gm.graph.on_generate_code(

        make_transformer=lambda cur_transform: (

                                              

            lambda body: (insert_pdb(cur_transform(body) if cur_transform else body))

        )

    ):

        gm.recompile()



    return gm

