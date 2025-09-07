                                                    

                      

 

                                                                       

                                                         



import argparse

import math

from typing import Any



from tools.flight_recorder.components.fr_logger import FlightRecorderLogger

from tools.flight_recorder.components.types import (

    Collective,

    EntryState,

    Group,

    MatchInfo,

    MatchState,

    MatchStateRecord,

    Membership,

    Op,

    P2P,

)





logger: FlightRecorderLogger = FlightRecorderLogger()





try:

    from tabulate import tabulate

except ModuleNotFoundError:

    logger.debug("tabulate is not installed. Proceeding without it.")





def format_frame(frame: dict[str, str]) -> str:

    name = frame["name"]

    filename = frame["filename"]

    line = frame["line"]

    return f"{name} at {filename}:{line}"





def format_frames(frames: list[dict[str, str]]) -> str:

    formatted_frames = []

    for frame in frames:

        formatted_frames.append(format_frame(frame))

    return "\n".join(formatted_frames)





def match_one_event(

    event_a: dict[Any, Any],

    event_b: dict[Any, Any],

    memberships: dict[str, set[Any]],

    pg_name: str,

) -> MatchInfo:

    op_a = Op(event_a, memberships, pg_name)

    op_b = Op(event_b, memberships, pg_name)

    return op_a.match(op_b)





def match_coalesced_groups(

    all_rank_events: dict[Any, Any],

    group_size: int,

    groups: dict[str, Group],

    memberships: dict[str, set[Any]],

    _pg_guids: dict[tuple[str, int], str],

) -> bool:

    

    all_ops = {

        rank: [

            Op(e, memberships, _pg_guids[(e["process_group"][0], rank)])

            for i, e in all_rank_events[rank]

        ]

        for rank in all_rank_events

    }



    def visualize_ops(

        match: bool,

        _pg_guids: dict[tuple[str, int], str],

    ) -> None:

        all_ops = {

            rank: [

                Op(e, memberships, _pg_guids[(e["process_group"][0], rank)])

                for i, e in all_rank_events[rank]

            ]

            for rank in all_rank_events

        }



        i = 0

        row = []

        progress = True

        table = []

        while progress:

            progress = False

            for r in all_ops:

                if len(all_ops[r]) > i:

                    rank, event = all_rank_events[r][i]

                                                                                 

                    pg_key = (event["process_group"][0], rank)

                    if pg_key in _pg_guids:

                        row.append(

                            Op(

                                event,

                                memberships,

                                _pg_guids[pg_key],

                            )

                        )

                    else:

                                                                          

                        row.append(None)                          

                    progress = True

                else:

                    row.append(None)                          

            table.append(row)

            row = []

            i += 1

        title = "Match" if match else "MISMATCH"

        logger.info("%s \n", title)

        logger.info("%s", tabulate(table))                          



                                                                                                        

    for op_list in all_ops.values():

        if not op_list:

                                                                                                                

            return False

        assert op_list[-1].type == "coalesced"

        op_list.pop(-1)



    while all_ops:

        first_rank = next(iter(all_ops))

        my_ops = all_ops[first_rank]



        if len(all_ops[first_rank]) == 0:

            all_ops.pop(first_rank)

            continue



                                                                                                              

                                                                           

        op = my_ops[0]

        match_idx = -1

        if op.type in P2P:

            dst_global_rank = sorted(memberships[op.pg_name])[op.dst]

            peer_ops = all_ops[dst_global_rank]

            for i, other in enumerate(peer_ops):

                if op.match(other).state == MatchState.FULLY_MATCHED:

                    match_idx = i

                    break

                elif op.dst == other.src:

                            

                    break

                else:

                            

                    continue

        else:

            raise NotImplementedError("coalesced collective ops")

        if match_idx >= 0:

            my_ops.pop(0)

            peer_ops.pop(match_idx)

        else:

            visualize_ops(False, _pg_guids)

            return False



    visualize_ops(True, _pg_guids)

    return True





                                                                                

def match_coalesced_groups_with_non_p2p(

    all_rank_events: dict[Any, Any],

    pg_info: tuple[str, str],

    memberships: dict[str, set[Any]],

    _pg_guids: dict[tuple[str, int], str],

    mismatch: dict[str, int],

    dumps_ranks: set[int],

    version: str,

    collectives: list[Collective],

    match_record: MatchStateRecord,

) -> bool:

    

    all_ops = {

        rank: [

            Op(e, memberships, _pg_guids[(e["process_group"][0], rank)])

            for _, e in all_rank_events[rank]

        ]

        for rank in all_rank_events

    }

    is_p2p = any(op.type in P2P for ops in all_ops.values() for op in ops)

    pg_name = pg_info[0]



    def visualize_ops(

        match: bool,

        _pg_guids: dict[tuple[str, int], str],

    ) -> None:

        all_ops = {

            rank: [

                Op(e, memberships, _pg_guids[(e["process_group"][0], rank)])

                for _, e in all_rank_events[rank]

            ]

            for rank in all_rank_events

        }



        i = 0

        row = []

        progress = True

        table = []

        while progress:

            progress = False

            for r in all_ops:

                if len(all_ops[r]) > i:

                    rank, event = all_rank_events[r][i]

                                                                                 

                    pg_key = (event["process_group"][0], rank)

                    if pg_key in _pg_guids:

                        row.append(

                            Op(

                                event,

                                memberships,

                                _pg_guids[pg_key],

                            )

                        )

                    else:

                                                                          

                        row.append(None)                          

                    progress = True

                else:

                    row.append(None)                          

            table.append(row)

            row = []

            i += 1

        title = "Match" if match else "MISMATCH"

        logger.info("%s \n", title)

        logger.info("%s", tabulate(table))                          



                                                       

    for rank, op_list in all_ops.items():

        if not op_list:

            logger.error("Rank %s has an empty op list.", rank)

            continue

        if op_list[-1].type == "coalesced" and is_p2p:

            op_list.pop(-1)



    while all_ops:

        first_rank = next(iter(all_ops))

        my_ops = all_ops[first_rank]



        if len(all_ops[first_rank]) == 0:

            all_ops.pop(first_rank)

            continue



                                                                                                              

                                                                           

        op = my_ops[0]

        match_idx = -1

        if is_p2p:

            dst_global_rank = sorted(memberships[op.pg_name])[op.dst]

            peer_ops = all_ops[dst_global_rank]

            for i, other in enumerate(peer_ops):

                if op.match(other).state == MatchState.FULLY_MATCHED:

                    match_idx = i

                    break

                elif op.dst == other.src:

                            

                    break

                else:

                            

                    continue

            if match_idx >= 0:

                my_ops.pop(0)

                peer_ops.pop(match_idx)

            else:

                visualize_ops(False, _pg_guids)

                return False

        else:

            all_coalesced_entries = {

                rank: [e for _, e in all_rank_events[rank]] for rank in all_rank_events

            }

            current_entry = all_coalesced_entries[first_rank][0]

            my_ops.pop(0)



            match_record.reset_for_coalesced(

                EntryState(current_entry, match_record.expected_ranks),

                {first_rank},

            )



                                                                                                   

            check_current_entry_match(

                all_coalesced_entries,

                _pg_guids,

                pg_info,

                current_entry,

                memberships,

                mismatch,

                match_record,

            )



                                                                                              

            error_analysis(

                all_coalesced_entries,

                match_record,

                dumps_ranks,

                first_rank,

                current_entry,

                mismatch,

                get_version_detail(version),

                pg_info[0],

            )



                                                                                                             

                                                                               

                                      



                                                     

                                                                                

                                                                                                    

            if (

                match_record.found_ranks == match_record.expected_ranks

                and mismatch[pg_name] == 0

            ):

                                               

                idx_map = {

                    r: match_record.found_idx[r] if r != first_rank else 0

                    for r in match_record.found_ranks

                }

                for i, k in idx_map.items():

                    all_rank_events[i].pop(k)

                for r in match_record.found_ranks:

                    if r != first_rank:

                        all_ops[r].pop(0)



                                                                    

                                  

                                                                                                                     

            else:

                logger.debug("Non-matching collective inside coalesced group")

                idx_map = {

                    r: match_record.candidate_idx[r] if r != first_rank else 0

                    for r in match_record.candidate_ranks

                }

                collectives.append(

                    match_record.entry_state.to_collective(

                        len(collectives),

                        errors=match_record.errors,

                        idx_map=idx_map,

                        all_entries=all_coalesced_entries,

                    )

                )

                return False



    if is_p2p:

        visualize_ops(True, _pg_guids)

    return True





def check_size_alltoall(alltoall_cases: list[dict[str, Any]]) -> tuple[bool, int, int]:

    input_numel = 0

    output_numel = 0

    for e in alltoall_cases:

        input_numel += math.prod(e["input_sizes"][0])

        output_numel += math.prod(e["output_sizes"][0])

    return input_numel != output_numel, input_numel, output_numel





def check_current_entry_match(

    all_entries: dict[int, list[dict[str, Any]]],

    _pg_guids: dict[tuple[str, int], str],

    pg_info: tuple[str, str],

    current_entry: dict[str, Any],

    _memberships: dict[str, set[Any]],

    mismatch: dict[str, int],

    match_record: MatchStateRecord,

) -> None:

    pg_name, desc = pg_info[0], pg_info[1]

    for o in match_record.expected_ranks.intersection(set(match_record.other_ranks)):

        for i, e in enumerate(all_entries[o]):                       

                                          

                                                        

            if (

                _pg_guids[(e["process_group"][0], o)] == pg_name

                and e["process_group"][1] == desc

                and e["collective_seq_id"] == match_record.entry_state.collective_seq_id

            ):

                match_info = match_one_event(current_entry, e, _memberships, pg_name)

                if (

                    match_info.state in [MatchState.FULLY_MATCHED, MatchState.UNDECIDED]

                    and mismatch[pg_name] == 0

                ):

                    match_record.found_ranks.add(o)

                    match_record.found_idx[o] = i

                    match_record.has_undecided_case = (

                        match_info.state == MatchState.UNDECIDED

                    )

                else:

                    match_record.candidate_ranks.add(o)

                    match_record.candidate_idx[o] = i

                    if match_info.state not in [

                        MatchState.FULLY_MATCHED,

                        MatchState.UNDECIDED,

                    ]:

                                                                                         

                                                                                                 

                                                                       

                                                                                                      

                        match_record.errors.add((o, match_info))

                break





def error_analysis(

    all_entries: dict[int, list[dict[str, Any]]],

    match_record: MatchStateRecord,

    dumps_ranks: set[int],

    first_rank: int,

    current_entry: dict[str, Any],

    mismatch: dict[str, int],

    version: tuple[int, int],

    pg_name: str,

) -> None:

    major_v, minor_v = version[0], version[1]

                                                                             

    if (

        match_record.candidate_ranks | match_record.found_ranks

    ) != match_record.expected_ranks and match_record.expected_ranks - (

        match_record.candidate_ranks | match_record.found_ranks

    ) <= dumps_ranks:

        mismatch[pg_name] += 1

        logger_msg = "Not all ranks joining collective, sequence number: %s"

        missing_ranks = match_record.expected_ranks - (

            match_record.candidate_ranks | match_record.found_ranks

        )

        match_record.entry_state.log(

            logger, logger_msg, format_frames, missing_ranks=missing_ranks

        )

        match_record.candidate_ranks.update(match_record.found_ranks)

        match_record.candidate_idx.update(match_record.found_idx)

        match_record.found_idx.clear()

        match_record.found_ranks.clear()

                                                                        

    elif len(

        match_record.candidate_ranks

    ) == 1 and match_record.expected_ranks.issubset(dumps_ranks):

                                                   

        if match_record.has_undecided_case:

            alltoall_cases = [current_entry] + [

                all_entries[o][match_record.found_idx[o]]

                for o in match_record.found_ranks

            ]

            fail_check, total_input_numel, total_output_numel = check_size_alltoall(

                alltoall_cases

            )

            if major_v <= 2 and minor_v <= 3:

                                                                               

                                                                             

                fail_check = False

            if fail_check:

                                                                                                            

                mismatch[pg_name] += 1

                logger_msg = (

                    "Input/output mismatch in the collective sequence number: %s"

                )

                match_record.entry_state.log(

                    logger,

                    logger_msg,

                    format_frames,

                    total_numel=(total_input_numel, total_output_numel),

                )

                match_record.candidate_ranks.update(match_record.found_ranks)

                match_record.candidate_idx.update(match_record.found_idx)

                match_record.found_idx.clear()

                match_record.found_ranks.clear()

                match_record.errors.add(

                    (first_rank, MatchInfo(MatchState.SIZE_OR_SYNTAX_MISMATCH))

                )

            else:

                match_record.found_ranks.update(match_record.candidate_ranks)

                match_record.found_idx.update(match_record.candidate_idx)

                match_record.candidate_idx.clear()

                match_record.candidate_ranks.clear()

                                                                     

        else:

            match_record.found_ranks.update(match_record.candidate_ranks)

            match_record.found_idx.update(match_record.candidate_idx)

            match_record.candidate_idx.clear()

            match_record.candidate_ranks.clear()

                                                                                      

    elif len(match_record.errors) > 0:

        mismatch[pg_name] += 1

        logger_msg = "Collective sequence number: %s has errors"

        match_record.entry_state.log(

            logger, logger_msg, format_frames, errors=match_record.errors

        )

        match_record.candidate_ranks.update(match_record.found_ranks)

        match_record.candidate_idx.update(match_record.found_idx)

        match_record.found_idx.clear()

        match_record.found_ranks.clear()

                                                                                          

    else:

        match_record.candidate_ranks.update(match_record.found_ranks)

        match_record.candidate_idx.update(match_record.found_idx)

        match_record.found_idx.clear()

        match_record.found_ranks.clear()

                                                              

        if match_record.expected_ranks - dumps_ranks:

            mismatch[pg_name] += 1

            logger.info(

                "We cannot decide what's wrong with this collective entry "

                "because we missed FR dumps from ranks (%s) so we don't have enough "

                "information. If you want to debug further use -j to dump all raw trace",

                str(match_record.expected_ranks - dumps_ranks),

            )

        else:

            logger.info(

                "No errors found for this collective entry, There could be some "

                "other reasons why we see collective timeout."

            )





def find_coalesced_group(

    pg_name: str,

    entries: list[dict[str, Any]],

    _pg_guids: dict[tuple[str, int], str],

    rank: int,

) -> list[tuple[int, dict[str, Any]]]:

    

    found = []

    collective_seq_id = None

    for i, e in enumerate(entries):

        if _pg_guids[(e["process_group"][0], rank)] != pg_name:

            continue

        elif collective_seq_id is None:

            collective_seq_id = (

                e["p2p_seq_id"] if e["is_p2p"] else e["collective_seq_id"]

            )

            found.append((i, e))

        elif not e["is_p2p"] and e["collective_seq_id"] == collective_seq_id:

            found.append((i, e))

        elif e["is_p2p"] and e["p2p_seq_id"] == collective_seq_id:

            found.append((i, e))

        else:

            break



    if len(found) > 1:

        assert found[-1][1]["profiling_name"] == "nccl:coalesced"

        return found

    return []





                                                                                

def find_coalesced_group_with_non_p2p(

    pg_name: str,

    entries: list[dict[str, Any]],

    _pg_guids: dict[tuple[str, int], str],

    rank: int,

) -> list[tuple[int, dict[str, Any]]]:

    

    found = []

    collective_seq_id = None

    for i, e in enumerate(entries):

        if _pg_guids[(e["process_group"][0], rank)] != pg_name:

            continue

        elif collective_seq_id is None:

            collective_seq_id = (

                e["p2p_seq_id"] if e["is_p2p"] else e["collective_seq_id"]

            )

            found.append((i, e))

        elif not e["is_p2p"] and e["collective_seq_id"] == collective_seq_id:

            found.append((i, e))

        elif e["is_p2p"] and e["p2p_seq_id"] == collective_seq_id:

            found.append((i, e))

        else:

            break



    if len(found) > 1:

        name = found[-1][1]["profiling_name"]

        if name.startswith("nccl:") and not name.endswith("_coalesced"):

            logger.error("Rank %s does not have a coalesced end.", rank)

        return found

    return []





def just_print_entries(

    all_entries: dict[int, list[dict[str, Any]]],

    _groups: dict[str, Group],

    _memberships: dict[str, set[Any]],

    _pg_guids: dict[tuple[str, int], str],

    args: argparse.Namespace,

    stack_id_trace_map: dict[str, int],

) -> None:

    rows = []

    ranks = sorted(all_entries.keys())

    headers = [

        f"Rank {rank}"

        for rank in ranks

        if args.selected_ranks is None or rank in args.selected_ranks

    ]

    progress = True

    while progress:

        progress = False

        row = []

        for rank in ranks:

            if args.selected_ranks is not None and rank not in args.selected_ranks:

                continue

            if len(all_entries[rank]) == 0:

                row.append("")

            else:

                entry = all_entries[rank].pop(0)

                pg_name = _pg_guids[(entry["process_group"][0], rank)]

                if (

                    args.pg_filters is None

                    or entry["process_group"][1] in args.pg_filters

                    or entry["process_group"][0] in args.pg_filters

                ):

                    row.append(str(Op(entry, _memberships, pg_name)))

                else:

                    row.append("")

                progress = True

        if progress:

            rows.append(row)



    logger.info(tabulate(rows, headers=headers))



    if stack_id_trace_map and args.print_stack_trace:

        headers = ["stack_id", "frame_stack"]

        rows = []



        for frame, stack_id in sorted(

            stack_id_trace_map.items(), key=lambda item: item[1]

        ):

            rows.append([str(stack_id), frame])



        logger.info(tabulate(rows, headers=headers))





def check_no_missing_dump_files(

    entries: dict[int, Any], memberships: list[Membership]

) -> None:

    all_ranks = set()

    for membership in memberships:

        all_ranks.add(int(membership.global_rank))

    dumps_ranks = {int(key) for key in entries.keys()}

    assert dumps_ranks == all_ranks, (

        f"Missing dump files from ranks {all_ranks - dumps_ranks}"

    )





def check_version(version_by_ranks: dict[str, str], version: str) -> None:

    for rank, v in version_by_ranks.items():

        assert v == version, (

            f"Rank {rank} has different version {v} from the given version {version}"

        )





def get_version_detail(version: str) -> tuple[int, int]:

    version = version.split(".")

    assert len(version) == 2, f"Invalid version {version}"

    major, minor = map(int, version)

    return major, minor





def add_stack_id_in_entries(

    entries: dict[int, list[dict[str, Any]]],

) -> tuple[dict[int, list[dict[str, Any]]], dict[str, int]]:

    stack_id = 0

    stack_id_trace_map = {}

    for rank in entries:

        for dump in entries[rank]:

            if dump.get("frames", []):

                frames = str(dump["frames"])

                if frames not in stack_id_trace_map:

                    stack_id_trace_map[frames] = stack_id

                    dump["stack_id"] = stack_id

                    stack_id += 1

                else:

                    dump["stack_id"] = stack_id_trace_map[frames]

            else:

                dump["stack_id"] = -1



    return entries, stack_id_trace_map





def align_trace_from_beginning(

    entries: dict[int, list[dict[str, Any]]],

) -> dict[int, list[dict[str, Any]]]:

    



    maximum_starting_record_id = 0

    for rank in entries:

                                                                                                          

                                                                                                        

                                       

                                       

                                       

                                          

                                                                                     

                                                                                  

        first_record_id = entries[rank][0]["record_id"]

        maximum_starting_record_id = max(maximum_starting_record_id, first_record_id)



    for rank in entries:

        entries[rank] = [

            entry

            for entry in entries[rank]

            if entry["record_id"] >= maximum_starting_record_id

        ]



    return entries

