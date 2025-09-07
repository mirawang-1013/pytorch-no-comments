                                                    

                      

 

                                                                       

                                                         



import argparse

import ast

import copy

import os

import sys

from typing import Any                              



from tools.flight_recorder.components.fr_logger import FlightRecorderLogger

from tools.flight_recorder.components.types import (

    Collective,

    Database,

    EntryState,

    Group,

    MatchStateRecord,

    Membership,

    NCCLCall,

    Op,

    Traceback,

)

from tools.flight_recorder.components.utils import (

    add_stack_id_in_entries,

    align_trace_from_beginning,

    check_current_entry_match,

    check_no_missing_dump_files,

    check_version,

    error_analysis,

    find_coalesced_group as find_coalesced_group_p2p_only,

    find_coalesced_group_with_non_p2p,

    get_version_detail,

    just_print_entries,

    match_coalesced_groups as match_coalesced_groups_p2p_only,

    match_coalesced_groups_with_non_p2p,

)





                

logger: FlightRecorderLogger = FlightRecorderLogger()





try:

    from tabulate import tabulate

except ModuleNotFoundError:

    logger.warning("tabulate is not installed. Proceeding without it.")



                                      

    def tabulate(data: Any, headers: Any = None) -> Any:                      

        return data





"""
Flat DB builder
"""





def build_groups_memberships(

    pg_config: Any,

) -> tuple[

    list[Group],

    dict[Any, Group],

    list[Membership],

    dict[str, set[Any]],

    dict[tuple[str, int], str],

]:

    

                           

    groups = []

    memberships = []



                                            

    _groups = {}

    _memberships = {}

    _pg_guids = {}

    for global_rank in pg_config:

        for pg_uid in pg_config[global_rank]:

            desc = pg_config[global_rank][pg_uid]["desc"]

            ranks = ast.literal_eval(pg_config[global_rank][pg_uid]["ranks"])

                                                                                                                

                                                                                

                                                                                        

            pg_guid = pg_uid + str(hash(frozenset(ranks)))

            _pg_guids[(pg_uid, global_rank)] = pg_guid

            if isinstance(ranks, str):

                                                                   

                ranks = eval(ranks)



            if pg_guid not in _groups:

                groups.append(Group(id=pg_guid, desc=desc, size=len(ranks)))

                for rank in ranks:

                    memberships.append(Membership(group_id=pg_guid, global_rank=rank))

                _groups[pg_guid] = groups[-1]

                _memberships[pg_guid] = set(ranks)

            else:

                                         

                assert _groups[pg_guid].desc == desc, (

                    f"mismatch in desc {_groups[pg_guid].desc} vs {desc} for group {pg_guid}"

                )

                assert _memberships[pg_guid] == set(ranks), (

                    f"mismatch in membership for group {pg_guid} {_memberships[pg_guid]} vs {set(ranks)}"

                )

    return groups, _groups, memberships, _memberships, _pg_guids





def build_collectives(

    all_entries: dict[int, list[dict[str, Any]]],

    _groups: dict[str, Group],

    _memberships: dict[str, set[Any]],

    _pg_guids: dict[tuple[str, int], str],

    version: str,

) -> tuple[list[Traceback], list[Collective], list[NCCLCall]]:

    

    tracebacks: list[Traceback] = []



    collectives: list[Collective] = []

    nccl_calls: list[NCCLCall] = []



                                                                                                       

                                                         

    mismatch = {_groups[g].id: 0 for g in _groups}

    MISMATCH_TAIL = 10



                                       

    dumps_ranks = {int(key) for key in all_entries.keys()}

    """
    - it doesn't matter what order I put collectives/ncclops into their table. we can later on re-sort it by start time
    - there could be multiple options for the "first" collective to pair up (rank 0,1 might do a bcast while rank 2,3 do a bcast)
    - within a group, the first collective must be the same on all ranks in the group, then it can be marked as a
    collective and removed
    """

    while all_entries:

                                                                                                

                                                                                     

        rank_iter = iter(all_entries)

        first_rank = next(rank_iter)

        other_ranks = list(rank_iter)



        if len(all_entries[first_rank]) == 0:

            all_entries.pop(first_rank)

            continue



                                                                                                              

                                                                           

        entries = all_entries[first_rank]

        current_entry = entries[0]

        desc = current_entry["process_group"][1]

                                                                                                

        original_pg_name = current_entry["process_group"][0]

        pg_name = _pg_guids[(original_pg_name, first_rank)]

        expected_ranks = set(_memberships[pg_name])

        entry_state = EntryState(current_entry, expected_ranks)

        match_record = MatchStateRecord(

            expected_ranks=expected_ranks,

            other_ranks=other_ranks,

            entry_state=entry_state,

            candidate_ranks={first_rank},

            candidate_idx={},

            found_ranks=set(),

            found_idx={},

            errors=set(),

        )



        major_v, minor_v = get_version_detail(version)

        find_coalesced_group = (

            find_coalesced_group_p2p_only

            if major_v <= 2 and minor_v < 7

            else find_coalesced_group_with_non_p2p

        )

        maybe_coalesced_group = find_coalesced_group(

            pg_name, entries, _pg_guids, first_rank

        )

        if len(maybe_coalesced_group) > 1:

            num_coalesced_entries = len(maybe_coalesced_group)

                                                                                  

            candidate_ranks = copy.deepcopy(expected_ranks)

            done_ranks = set()

            all_coalesced_entries = {}

            while candidate_ranks:

                curr = candidate_ranks.pop()

                done_ranks.add(curr)

                grp = (

                    find_coalesced_group(pg_name, all_entries[curr], _pg_guids, curr)                       

                    if curr in all_entries                                    

                    else []

                )

                all_coalesced_entries[curr] = grp

                for _, entry in grp:

                    op = Op(entry, _memberships, pg_name)

                    peer = None

                    if op.type == "send":

                        assert op._src_g == curr, (

                            f"Send src error: {curr} expected but {op._src_g} is set"

                        )

                        peer = op._dst_g

                    elif op.type == "recv":

                        assert op._dst_g == curr, (

                            f"Recv dst error: {curr} expected but {op._dst_g} is set"

                        )

                        peer = op._src_g

                    if peer and peer not in done_ranks:

                        candidate_ranks.add(peer)



            if major_v <= 2 and minor_v < 7:

                match = match_coalesced_groups_p2p_only(

                    all_coalesced_entries,

                    group_size=_groups[pg_name].size,

                    groups=_groups,

                    memberships=_memberships,

                    _pg_guids=_pg_guids,

                )

            else:

                match = match_coalesced_groups_with_non_p2p(

                    copy.deepcopy(

                        all_coalesced_entries

                    ),                                       

                    pg_info=(pg_name, desc),

                    memberships=_memberships,

                    _pg_guids=_pg_guids,

                    mismatch=mismatch,

                    dumps_ranks=dumps_ranks,

                    version=version,

                    collectives=collectives,

                    match_record=match_record,

                )



            if match and mismatch[pg_name] == 0:

                                                                        

                                                                                                     

                collectives.append(

                    match_record.entry_state.to_collective(len(collectives))

                )

            else:

                mismatch[pg_name] += 1

            for r in all_coalesced_entries:

                idx_map = {r: i for i, _ in reversed(all_coalesced_entries[r])}              

                nccl_calls.extend(

                    reversed(

                        match_record.entry_state.to_nccl_call(

                            all_entries,

                            idx_map,

                            len(nccl_calls),

                            collectives[-1].id if match else None,

                        )

                    )

                )

                                                                                                                    

                for i, k in idx_map.items():

                    for _ in range(1, num_coalesced_entries):

                        all_entries[i].pop(k)

        else:

                                                                                                   

            check_current_entry_match(

                all_entries,

                _pg_guids,

                (pg_name, desc),

                current_entry,

                _memberships,

                mismatch,

                match_record,

            )



                                                                                              

            error_analysis(

                all_entries,

                match_record,

                dumps_ranks,

                first_rank,

                current_entry,

                mismatch,

                get_version_detail(version),

                pg_name,

            )



                                                     

                                                                                

                                                                                                    

            if match_record.found_ranks == expected_ranks and mismatch[pg_name] == 0:

                collectives.append(

                    match_record.entry_state.to_collective(len(collectives))

                )

                idx_map = {

                    r: match_record.found_idx[r] if r != first_rank else 0

                    for r in match_record.found_ranks

                }

                nccl_calls.extend(

                    match_record.entry_state.to_nccl_call(

                        all_entries, idx_map, len(nccl_calls), collectives[-1].id

                    )

                )



                                                                    

                                  

                                                                                                                     

                                                                  

            else:

                logger.debug("appending a non-matching collective")

                idx_map = {

                    r: match_record.candidate_idx[r] if r != first_rank else 0

                    for r in match_record.candidate_ranks

                }

                collectives.append(

                    match_record.entry_state.to_collective(

                        len(collectives),

                        errors=match_record.errors,

                        idx_map=idx_map,

                        all_entries=all_entries,

                    )

                )

                nccl_calls.extend(

                    match_record.entry_state.to_nccl_call(

                        all_entries, idx_map, len(nccl_calls), None

                    )

                )



        if mismatch[pg_name] > MISMATCH_TAIL:

            logger.error(

                "Too many mismatches for process_group %s: %s aborting", pg_name, desc

            )

            break



    return tracebacks, collectives, nccl_calls





def build_db(

    details: dict[str, dict[str, Any]], args: argparse.Namespace, version: str

) -> Database:

    if args.verbose:

        os.environ["FR_TRACE_VERBOSE_OUTPUT"] = "1"

                                                

    entries = {}

    pg_config = {}

    version_by_ranks = {}

    for dump in details.values():

        rank = dump["rank"]

        entries[rank] = dump["entries"]

        version_by_ranks[rank] = dump["version"]

        pg_config[rank] = dump["pg_config"]



                                                    

    check_version(version_by_ranks, version)

    entries = align_trace_from_beginning(entries)

    stack_id_trace_map: dict[str, int] = {}

    if args.just_print_entries:

        entries, stack_id_trace_map = add_stack_id_in_entries(entries)



                        

    groups, _groups, memberships, _memberships, _pg_guids = build_groups_memberships(

        pg_config

    )

    logger.debug("built groups, memberships")



    if args.just_print_entries:

        just_print_entries(

            entries, _groups, _memberships, _pg_guids, args, stack_id_trace_map

        )

        sys.exit(0)



    if not args.allow_incomplete_ranks:

        check_no_missing_dump_files(entries, memberships)



    tracebacks, collectives, nccl_calls = build_collectives(

        entries, _groups, _memberships, _pg_guids, version

    )

    logger.debug("built collectives, nccl_calls")

    if args.verbose:

        logger.debug("Groups")

        logger.debug(tabulate(groups, headers=Group._fields))

        logger.debug("Memberships")

        logger.debug(tabulate(memberships, headers=Membership._fields))

        logger.debug("Collectives")

        logger.debug(tabulate(collectives, headers=Collective._fields))

        logger.debug("NCCLCalls")

        logger.debug(tabulate(nccl_calls, headers=NCCLCall._fields))

    db = Database(

        tracebacks=tracebacks,

        collectives=collectives,

        ncclcalls=nccl_calls,

        groups=groups,

        memberships=memberships,

    )

    return db

