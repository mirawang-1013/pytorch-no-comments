from typing import Any, Callable, Optional



from torch.utils._pytree import Context, TreeSpec





def reorder_kwargs(user_kwargs: dict[str, Any], spec: TreeSpec) -> dict[str, Any]:

    

                                                                    

    assert spec.type is tuple

    assert spec.num_children == 2

    kwargs_spec = spec.children_specs[1]

    assert kwargs_spec.type is dict



    if set(user_kwargs) != set(kwargs_spec.context):

        raise ValueError(

            f"Ran into a kwarg keyword mismatch: "

            f"Got the following keywords {list(user_kwargs)} but expected {kwargs_spec.context}"

        )



    reordered_kwargs = {}

    for kw in kwargs_spec.context:

        reordered_kwargs[kw] = user_kwargs[kw]



    return reordered_kwargs





def is_equivalent(

    spec1: TreeSpec,

    spec2: TreeSpec,

    equivalence_fn: Callable[[Optional[type], Context, Optional[type], Context], bool],

) -> bool:

    

    if not equivalence_fn(spec1.type, spec1.context, spec2.type, spec2.context):

        return False



                         

    if len(spec1.children_specs) != len(spec2.children_specs):

        return False



    for child_spec1, child_spec2 in zip(spec1.children_specs, spec2.children_specs):

        if not is_equivalent(child_spec1, child_spec2, equivalence_fn):

            return False



    return True

