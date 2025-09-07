                                                   

import dataclasses

from collections import defaultdict

from typing import TYPE_CHECKING



from torch.distributed.checkpoint.planner import SavePlan, WriteItem





if TYPE_CHECKING:

    from torch.distributed.checkpoint.metadata import MetadataIndex



__all__ = ["dedup_save_plans"]





def dedup_save_plans(

    all_plans: list[SavePlan],

    save_to_lowest_rank: bool = False,

) -> list[SavePlan]:

    



                                                                      

    write_item_to_plan_indices: dict[MetadataIndex, set[int]] = defaultdict(set)

                                                

    write_item_idx_to_write_item: dict[MetadataIndex, WriteItem] = {}

                                                             

                                                                                                         

    plan_to_item_indices: list[set[MetadataIndex]] = [

        {item.index for item in plan.items} for plan in all_plans

    ]



    for plan_idx, plan in enumerate(all_plans):

        for write_item in plan.items:

                                             

            write_item_to_plan_indices[write_item.index].add(plan_idx)

            write_item_idx_to_write_item[write_item.index] = write_item

    plan_to_size = [0] * len(all_plans)

    for write_item_idx, plan_indices in write_item_to_plan_indices.items():

        if save_to_lowest_rank:

            select_plan_idx = min(plan_indices)

        else:

            select_plan_idx = min(

                plan_indices, key=lambda plan_idx: plan_to_size[plan_idx]

            )



        write_item = write_item_idx_to_write_item[write_item_idx]

                                                                         

                                                       

        plan_to_size[select_plan_idx] += write_item.tensor_storage_size() or 1

        for plan_idx in plan_indices - {select_plan_idx}:

            plan_to_item_indices[plan_idx].discard(write_item_idx)

                  

    assert len(all_plans) == len(plan_to_item_indices)

                                                                      

    return [

        dataclasses.replace(

            plan, items=[item for item in plan.items if item.index in item_indexes]

        )

        for plan, item_indexes in zip(all_plans, plan_to_item_indices)

    ]

