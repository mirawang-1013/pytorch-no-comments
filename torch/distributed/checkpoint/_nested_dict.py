                                                   



from torch.distributed.checkpoint.metadata import STATE_DICT_TYPE



from . import _version

from ._traverse import (

    OBJ_PATH,

    set_element,

    STATE_DICT_ITEM,

    traverse_state_dict,

    traverse_state_dict_v_2_3,

)





"""
TODO:
Need to add ability to handle tuple, OrderedDict, NamedTuple.
Update mappings from dict to a class.
Change set_element to recreate the right type for tuple, OrderedDict, and NamedTuple.
"""





FLATTEN_MAPPING = dict[str, OBJ_PATH]





                                           

def flatten_state_dict(

    state_dict: STATE_DICT_TYPE,

) -> tuple[STATE_DICT_TYPE, FLATTEN_MAPPING]:

    

    flattened: STATE_DICT_TYPE = {}

    mappings: FLATTEN_MAPPING = {}



    def flat_copy(path: OBJ_PATH, value: STATE_DICT_ITEM) -> None:

        new_fqn = ".".join(map(str, path))

        if new_fqn in flattened:

            raise ValueError(f"duplicated flatten key {new_fqn}")

        flattened[new_fqn] = value

        mappings[new_fqn] = path



                                                                            

                                                                          

                                                             

    use_v_2_3 = (

        _version._derived_version is not None and _version._derived_version == "2_3"

    )

    if use_v_2_3:

        traverse_state_dict_v_2_3(state_dict, flat_copy)

    else:

        traverse_state_dict(state_dict, flat_copy)

    return flattened, mappings





def unflatten_state_dict(

    state_dict: STATE_DICT_TYPE, mapping: FLATTEN_MAPPING

) -> STATE_DICT_TYPE:

    

    nested: STATE_DICT_TYPE = {}

    for key, value in state_dict.items():

        set_element(nested, mapping[key], value)

    return nested

