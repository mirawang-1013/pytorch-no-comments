                      

                    



import json

import logging

import os

import re

import subprocess

import sys

import warnings

from enum import Enum

from functools import cache

from logging import info

from typing import Any, Callable, Optional

from urllib.request import Request, urlopen



import yaml





REENABLE_TEST_REGEX = "(?i)(Close(d|s)?|Resolve(d|s)?|Fix(ed|es)?) (#|https://github.com/pytorch/pytorch/issues/)([0-9]+)"

MAIN_BRANCH = "main"



PREFIX = "test-config/"



logging.basicConfig(level=logging.INFO)





def is_cuda_or_rocm_job(job_name: Optional[str]) -> bool:

    if not job_name:

        return False



    return "cuda" in job_name or "rocm" in job_name





                                                                        

                                   

SUPPORTED_PERIODICAL_MODES: dict[str, Callable[[Optional[str]], bool]] = {

                                                                                      

    "mem_leak_check": is_cuda_or_rocm_job,

    "rerun_disabled_tests": lambda job_name: True,

}



                                                 

DISABLED_JOBS_URL = "https://ossci-metrics.s3.amazonaws.com/disabled-jobs.json"

                   

UNSTABLE_JOBS_URL = "https://ossci-metrics.s3.amazonaws.com/unstable-jobs.json"



                                                          

JOB_NAME_SEP = "/"

BUILD_JOB_NAME = "build"

TEST_JOB_NAME = "test"

BUILD_AND_TEST_JOB_NAME = "build-and-test"

JOB_NAME_CFG_REGEX = re.compile(r"(?P<job>[\w-]+)\s+\((?P<cfg>[\w-]+)\)")

EXCLUDED_BRANCHES = ["nightly"]

MEM_LEAK_LABEL = "enable-mem-leak-check"





class IssueType(Enum):

    DISABLED = "disabled"

    UNSTABLE = "unstable"





def parse_args() -> Any:

    from argparse import ArgumentParser



    parser = ArgumentParser(

        "Filter all test configurations and keep only requested ones"

    )

    parser.add_argument(

        "--test-matrix", type=str, required=True, help="the original test matrix"

    )

    parser.add_argument(

        "--selected-test-configs",

        type=str,

        default="",

        help="a comma-separated list of test configurations from the test matrix to keep",

    )

    parser.add_argument(

        "--workflow", type=str, help="the name of the current workflow, i.e. pull"

    )

    parser.add_argument(

        "--job-name",

        type=str,

        help="the name of the current job, i.e. linux-jammy-py3.8-gcc7 / build",

    )

    parser.add_argument("--pr-number", type=str, help="the pull request number")

    parser.add_argument("--tag", type=str, help="the associated tag if it exists")

    parser.add_argument(

        "--event-name",

        type=str,

        help="name of the event that triggered the job (pull, schedule, etc)",

    )

    parser.add_argument(

        "--schedule",

        type=str,

        help="cron schedule that triggered the job",

    )

    parser.add_argument(

        "--branch",

        type=str,

        default=MAIN_BRANCH,

        help="the branch name",

    )

    return parser.parse_args()





@cache

def get_pr_info(pr_number: int) -> dict[str, Any]:

    

                                                                                        

    pytorch_repo = os.environ.get("GITHUB_REPOSITORY", "pytorch/pytorch")

    pytorch_github_api = f"https://api.github.com/repos/{pytorch_repo}"

    github_token = os.environ["GITHUB_TOKEN"]



    headers = {

        "Accept": "application/vnd.github.v3+json",

        "Authorization": f"token {github_token}",

    }

    json_response: dict[str, Any] = download_json(

        url=f"{pytorch_github_api}/issues/{pr_number}",

        headers=headers,

    )



    if not json_response:

        warnings.warn(f"Failed to get the labels for #{pr_number}")

        return {}



    return json_response





def get_labels(pr_number: int) -> set[str]:

    

    pr_info = get_pr_info(pr_number)

    return {

        label.get("name") for label in pr_info.get("labels", []) if label.get("name")

    }





def filter_labels(labels: set[str], label_regex: Any) -> set[str]:

    

    return {l for l in labels if re.match(label_regex, l)}





def filter(test_matrix: dict[str, list[Any]], labels: set[str]) -> dict[str, list[Any]]:

    

    filtered_test_matrix: dict[str, list[Any]] = {"include": []}



    for entry in test_matrix.get("include", []):

        config_name = entry.get("config", "")

        if not config_name:

            continue



        label = f"{PREFIX}{config_name.strip()}"

        if label in labels:

            msg = f"Select {config_name} because label {label} is present in the pull request by the time the test starts"

            info(msg)

            filtered_test_matrix["include"].append(entry)



    test_config_labels = filter_labels(labels, re.compile(f"{PREFIX}.+"))

    if not filtered_test_matrix["include"] and not test_config_labels:

        info("Found no test-config label on the PR, so all test configs are included")

                                                                                           

                                                                     

        return test_matrix

    else:

        msg = f"Found {test_config_labels} on the PR so only these test configs are run"

        info(msg)

                                                                                     

                                                             

        return filtered_test_matrix





def filter_selected_test_configs(

    test_matrix: dict[str, list[Any]], selected_test_configs: set[str]

) -> dict[str, list[Any]]:

    

    if not selected_test_configs:

        return test_matrix



    filtered_test_matrix: dict[str, list[Any]] = {"include": []}

    for entry in test_matrix.get("include", []):

        config_name = entry.get("config", "")

        if not config_name:

            continue



        if config_name in selected_test_configs:

            filtered_test_matrix["include"].append(entry)



    return filtered_test_matrix





def set_periodic_modes(

    test_matrix: dict[str, list[Any]], job_name: Optional[str]

) -> dict[str, list[Any]]:

    

    scheduled_test_matrix: dict[str, list[Any]] = {

        "include": [],

    }



    for config in test_matrix.get("include", []):

        for mode, cond in SUPPORTED_PERIODICAL_MODES.items():

            if not cond(job_name):

                continue



            cfg = config.copy()

            cfg[mode] = mode

            scheduled_test_matrix["include"].append(cfg)



    return scheduled_test_matrix





def mark_unstable_jobs(

    workflow: str, job_name: str, test_matrix: dict[str, list[Any]]

) -> dict[str, list[Any]]:

    

    return process_jobs(

        workflow=workflow,

        job_name=job_name,

        test_matrix=test_matrix,

        issue_type=IssueType.UNSTABLE,

        url=UNSTABLE_JOBS_URL,

    )





def remove_disabled_jobs(

    workflow: str, job_name: str, test_matrix: dict[str, list[Any]]

) -> dict[str, list[Any]]:

    

    return process_jobs(

        workflow=workflow,

        job_name=job_name,

        test_matrix=test_matrix,

        issue_type=IssueType.DISABLED,

        url=DISABLED_JOBS_URL,

    )





def _filter_jobs(

    test_matrix: dict[str, list[Any]],

    issue_type: IssueType,

    target_cfg: Optional[str] = None,

) -> dict[str, list[Any]]:

    

                                    

    filtered_test_matrix: dict[str, list[Any]] = {"include": []}



                                          

    if issue_type == IssueType.DISABLED:

                                                                 

        if target_cfg:

                                                           

            filtered_test_matrix["include"] = [

                r for r in test_matrix["include"] if r.get("config", "") != target_cfg

            ]



        return filtered_test_matrix



    if issue_type == IssueType.UNSTABLE:

        for r in test_matrix["include"]:

            cpy = r.copy()



            if (target_cfg and r.get("config", "") == target_cfg) or not target_cfg:

                                                                                     

                                             

                cpy[IssueType.UNSTABLE.value] = IssueType.UNSTABLE.value



            filtered_test_matrix["include"].append(cpy)



        return filtered_test_matrix



                                          

    return test_matrix





def process_jobs(

    workflow: str,

    job_name: str,

    test_matrix: dict[str, list[Any]],

    issue_type: IssueType,

    url: str,

) -> dict[str, list[Any]]:

    

    try:

                                                                                        

                                          

        current_platform, _ = (n.strip() for n in job_name.split(JOB_NAME_SEP, 1) if n)

    except ValueError:

        warnings.warn(f"Invalid job name {job_name}, returning")

        return test_matrix



    for record in download_json(url=url, headers={}).values():

        (

            author,

            _,

            target_url,

            target_workflow,

            target_platform,

            target_job_cfg,

        ) = record



        if target_workflow != workflow:

                                                            

            continue



        cleanup_regex = rf"(-{BUILD_JOB_NAME}|-{TEST_JOB_NAME})$"

                                                                                     

                                                                                       

                                                                                 

                                                                                    

                       

        target_platform_no_suffix = re.sub(cleanup_regex, "", target_platform)

        current_platform_no_suffix = re.sub(cleanup_regex, "", current_platform)



        if (

            target_platform != current_platform

            and target_platform_no_suffix != current_platform_no_suffix

        ):

                                                            

            continue



                                                     

         

                                                                             

                                                                               

                                                                              

                              

         

                                                                            

                                                                             

                                                                              

                                                                           

         

                                                                             

                                                                              

                                                                            

                                               

         

                                                                                 

                                                 

        if not target_job_cfg:

            msg = (

                f"Issue {target_url} created by {author} has {issue_type.value} "

                + f"all CI jobs for {workflow} / {job_name}"

            )

            info(msg)

            return _filter_jobs(

                test_matrix=test_matrix,

                issue_type=issue_type,

            )



        if target_job_cfg == BUILD_JOB_NAME:

            msg = (

                f"Issue {target_url} created by {author} has {issue_type.value} "

                + f"the build job for {workflow} / {job_name}"

            )

            info(msg)

            return _filter_jobs(

                test_matrix=test_matrix,

                issue_type=issue_type,

            )



        if target_job_cfg in (TEST_JOB_NAME, BUILD_AND_TEST_JOB_NAME):

            msg = (

                f"Issue {target_url} created by {author} has {issue_type.value} "

                + f"all the test jobs for {workflow} / {job_name}"

            )

            info(msg)

            return _filter_jobs(

                test_matrix=test_matrix,

                issue_type=issue_type,

            )



        m = JOB_NAME_CFG_REGEX.match(target_job_cfg)

        if m:

            target_job = m.group("job")

                                                                                                   

            if target_job in (TEST_JOB_NAME, BUILD_AND_TEST_JOB_NAME):

                target_cfg = m.group("cfg")



                                                                                                        

                test_matrix = _filter_jobs(

                    test_matrix=test_matrix,

                    issue_type=issue_type,

                    target_cfg=target_cfg,

                )

        else:

            warnings.warn(

                f"Found a matching {issue_type.value} issue {target_url} for {workflow} / {job_name}, "

                + f"but the name {target_job_cfg} is invalid"

            )



                                                                 

    return test_matrix





def download_json(url: str, headers: dict[str, str], num_retries: int = 3) -> Any:

    for _ in range(num_retries):

        try:

            req = Request(url=url, headers=headers)

            content = urlopen(req, timeout=5).read().decode("utf-8")

            return json.loads(content)

        except Exception as e:

            warnings.warn(f"Could not download {url}: {e}")



    warnings.warn(f"All {num_retries} retries exhausted, downloading {url} failed")

    return {}





def set_output(name: str, val: Any) -> None:

    print(f"Setting output {name}={val}")

    if os.getenv("GITHUB_OUTPUT"):

        with open(str(os.getenv("GITHUB_OUTPUT")), "a") as env:

            print(f"{name}={val}", file=env)

    else:

        print(f"::set-output name={name}::{val}")





def parse_reenabled_issues(s: Optional[str]) -> list[str]:

                                                                              

                               

    if not s:

        return []



                                                                      

                                                                        

                                                                                                          

                                                                                         

                                                                                                   

    issue_numbers = [x[5] for x in re.findall(REENABLE_TEST_REGEX, s)]

    return issue_numbers





def get_reenabled_issues(pr_body: str = "") -> list[str]:

    default_branch = f"origin/{os.environ.get('GIT_DEFAULT_BRANCH', 'main')}"

    try:

        commit_messages = subprocess.check_output(

            f"git cherry -v {default_branch}".split(" ")

        ).decode("utf-8")

    except Exception as e:

        warnings.warn(f"failed to get commit messages: {e}")

        commit_messages = ""

    return parse_reenabled_issues(pr_body) + parse_reenabled_issues(commit_messages)





def check_for_setting(labels: set[str], body: str, setting: str) -> bool:

    return setting in labels or f"[{setting}]" in body





def perform_misc_tasks(

    labels: set[str],

    test_matrix: dict[str, list[Any]],

    job_name: str,

    pr_body: str,

    branch: Optional[str] = None,

) -> None:

    

    set_output(

        "keep-going",

        branch == MAIN_BRANCH or check_for_setting(labels, pr_body, "keep-going"),

    )

    set_output(

        "ci-verbose-test-logs",

        check_for_setting(labels, pr_body, "ci-verbose-test-logs"),

    )

    set_output(

        "ci-test-showlocals", check_for_setting(labels, pr_body, "ci-test-showlocals")

    )

    set_output(

        "ci-no-test-timeout", check_for_setting(labels, pr_body, "ci-no-test-timeout")

    )

    set_output("ci-no-td", check_for_setting(labels, pr_body, "ci-no-td"))

                                                                               

                              

    set_output(

        "ci-td-distributed", check_for_setting(labels, pr_body, "ci-td-distributed")

    )



                                                                                

    is_unstable = job_name and IssueType.UNSTABLE.value in job_name

    if not is_unstable and test_matrix and test_matrix.get("include"):

                                                                                  

                                                                                    

                                                                                 

         

                                                                                   

                                                                                    

                                                      

        is_unstable = all(IssueType.UNSTABLE.value in r for r in test_matrix["include"])



    set_output(

        "is-unstable",

        is_unstable,

    )



    set_output("reenabled-issues", ",".join(get_reenabled_issues(pr_body=pr_body)))



    if MEM_LEAK_LABEL in labels:

                                                 

        for config in test_matrix.get("include", []):

            if is_cuda_or_rocm_job(job_name):

                config["mem_leak_check"] = "mem_leak_check"





def main() -> None:

    args = parse_args()

                                                                             

                                                                              

                             

    test_matrix = yaml.safe_load(args.test_matrix)



    if test_matrix is None:

        warnings.warn(f"Invalid test matrix input '{args.test_matrix}', exiting")

                                                                         

        set_output("is-test-matrix-empty", True)

        sys.exit(0)



    pr_number = args.pr_number

    tag = args.tag



                                                                               

                         

    tag_regex = re.compile(r"^ciflow/[\w\-]+/(?P<pr_number>\d+)$")



    labels = set()

    if pr_number:

                                                                  

        labels = get_labels(int(pr_number))

                                                                     

        filtered_test_matrix = filter(test_matrix, labels)



    elif tag:

        m = tag_regex.match(tag)



        if m:

            pr_number = m.group("pr_number")



                                                                          

            labels = get_labels(int(pr_number))

                                                                    

            filtered_test_matrix = filter(test_matrix, labels)



        else:

                                                                                

            filtered_test_matrix = test_matrix



    else:

                                                                           

        filtered_test_matrix = test_matrix



    if args.selected_test_configs:

        selected_test_configs = {

            v.strip().lower()

            for v in args.selected_test_configs.split(",")

            if v.strip()

        }

        filtered_test_matrix = filter_selected_test_configs(

            filtered_test_matrix, selected_test_configs

        )



    if args.event_name == "schedule" and args.schedule == "29 8 * * *":

                                                                             

                                                                 

        filtered_test_matrix = set_periodic_modes(filtered_test_matrix, args.job_name)



    if args.workflow and args.job_name and args.branch not in EXCLUDED_BRANCHES:

                                                                                       

                                                                               

        filtered_test_matrix = remove_disabled_jobs(

            args.workflow, args.job_name, filtered_test_matrix

        )



        filtered_test_matrix = mark_unstable_jobs(

            args.workflow, args.job_name, filtered_test_matrix

        )



    pr_body = get_pr_info(int(pr_number)).get("body", "") if pr_number else ""



    perform_misc_tasks(

        labels=labels,

        test_matrix=filtered_test_matrix,

        job_name=args.job_name,

        pr_body=pr_body if pr_body else "",

        branch=args.branch,

    )



                                                

    set_output("test-matrix", json.dumps(filtered_test_matrix))



    filtered_test_matrix_len = len(filtered_test_matrix.get("include", []))

                                                                             

                                                                

    set_output("is-test-matrix-empty", filtered_test_matrix_len == 0)





if __name__ == "__main__":

    main()

