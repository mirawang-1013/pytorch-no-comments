import glob

import gzip

import os

import time

import zipfile

from functools import lru_cache

from pathlib import Path

from typing import Any





REPO_ROOT = Path(__file__).resolve().parent.parent.parent

LAST_UPDATED = 0.0

LOG_BUCKET_PREFIX = "temp_logs"





@lru_cache(maxsize=1)

def get_s3_resource() -> Any:

    import boto3                        



    return boto3.client("s3")





def zip_artifact(file_name: str, paths: list[str]) -> None:

    



    with zipfile.ZipFile(file_name, "w") as f:

        for path in paths:

            for file in glob.glob(f"{REPO_ROOT}/{path}", recursive=True):

                f.write(file, os.path.relpath(file, REPO_ROOT))





def concated_logs() -> str:

    

    logs = []

    for log_file in glob.glob(

        f"{REPO_ROOT}/test/test-reports/**/*.log", recursive=True

    ):

        logs.append(f"=== {log_file} ===")

        with open(log_file) as f:

                                                                           

            for line in f:

                line = line.rstrip("\n")                               

                logs.append(f"2020-01-01T00:00:00.0000000Z {line}")

    return "\n".join(logs)





def upload_to_s3_artifacts(failed: bool) -> None:

    

    workflow_id = os.environ.get("GITHUB_RUN_ID")

    workflow_run_attempt = os.environ.get("GITHUB_RUN_ATTEMPT")

    file_suffix = os.environ.get("ARTIFACTS_FILE_SUFFIX")

    job_id = os.environ.get("JOB_ID")

    if not workflow_id or not workflow_run_attempt or not file_suffix:

        print(

            "GITHUB_RUN_ID, GITHUB_RUN_ATTEMPT, or ARTIFACTS_FILE_SUFFIX not set, not uploading"

        )

        return



    test_reports_zip_path = f"{REPO_ROOT}/test-reports-{file_suffix}.zip"

    zip_artifact(

        test_reports_zip_path,

        ["test/test-reports/**/*.xml", "test/test-reports/**/*.csv"],

    )

    test_logs_zip_path = f"{REPO_ROOT}/logs-{file_suffix}.zip"

    zip_artifact(test_logs_zip_path, ["test/test-reports/**/*.log"])

    jsons_zip_path = f"{REPO_ROOT}/test-jsons-{file_suffix}.zip"

    zip_artifact(jsons_zip_path, ["test/test-reports/**/*.json"])



    s3_prefix = f"pytorch/pytorch/{workflow_id}/{workflow_run_attempt}/artifact"

    get_s3_resource().upload_file(

        test_reports_zip_path,

        "gha-artifacts",

        f"{s3_prefix}/{Path(test_reports_zip_path).name}",

    )

    get_s3_resource().upload_file(

        test_logs_zip_path,

        "gha-artifacts",

        f"{s3_prefix}/{Path(test_logs_zip_path).name}",

    )

    get_s3_resource().upload_file(

        test_logs_zip_path,

        "gha-artifacts",

        f"{s3_prefix}/{Path(jsons_zip_path).name}",

    )

    get_s3_resource().put_object(

        Body=b"",

        Bucket="gha-artifacts",

        Key=f"workflows_failing_pending_upload/{workflow_id}.txt",

    )

    if job_id and failed:

        logs = concated_logs()

                                                                               

                                                             

        print(f"Uploading logs for {job_id} to S3")

        get_s3_resource().put_object(

            Body=gzip.compress(logs.encode("utf-8")),

            Bucket="gha-artifacts",

            Key=f"{LOG_BUCKET_PREFIX}/{job_id}",

            ContentType="text/plain",

            ContentEncoding="gzip",

        )





def zip_and_upload_artifacts(failed: bool) -> None:

                                                                            

                     

                                                 

    global LAST_UPDATED



    if failed or time.time() - LAST_UPDATED > 20 * 60:

        start = time.time()

        try:

            upload_to_s3_artifacts(failed=failed)

            LAST_UPDATED = time.time()

        except Exception as e:

            print(f"Failed to upload artifacts: {e}")

        print(f"Uploading artifacts took {time.time() - start:.2f} seconds")





def trigger_upload_test_stats_intermediate_workflow() -> None:

    import requests



                                                                         

    print("Triggering upload_test_stats_intermediate workflow")

    x = requests.post(

        "https://api.github.com/repos/pytorch/pytorch/actions/workflows/upload_test_stats_intermediate.yml/dispatches",                           

        headers={

            "Accept": "application/vnd.github.v3+json",

            "Authorization": f"Bearer {os.environ.get('GITHUB_TOKEN')}",

        },

        json={

            "ref": "main",

            "inputs": {

                "workflow_run_id": os.environ.get("GITHUB_RUN_ID"),

                "workflow_run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),

            },

        },

    )

    print(x.text)

