import hashlib

import os

from pathlib import Path

from typing import NamedTuple



from file_io_utils import (

    copy_file,

    download_s3_objects_with_prefix,

    load_json_file,

    sanitize_for_s3,

    unzip_folder,

    upload_file_to_s3,

    write_json_file,

    zip_folder,

)





PYTEST_CACHE_KEY_PREFIX = "pytest_cache"

PYTEST_CACHE_DIR_NAME = ".pytest_cache"

BUCKET = "gha-artifacts"

LASTFAILED_FILE_PATH = Path("v/cache/lastfailed")

TD_HEURISTIC_PREVIOUSLY_FAILED_ADDITIONAL = "previous_failures_additional.json"



              

ZIP_UPLOAD = "zip-upload"

CACHE_ZIP_DOWNLOADS = "cache-zip-downloads"

UNZIPPED_CACHES = "unzipped-caches"





                                                                                        

                                                         

class PRIdentifier(str):

    __slots__ = ()



    def __new__(cls, value: str) -> "PRIdentifier":

        md5 = hashlib.md5(value.encode("utf-8"), usedforsecurity=False).hexdigest()

        return super().__new__(cls, md5)





class GithubRepo(NamedTuple):

    owner: str

    name: str



                                                   

    @classmethod

    def from_string(cls, repo_string: str) -> "GithubRepo":

        if "/" not in repo_string:

            raise ValueError(

                f"repo_string must be of the form 'owner/repo', not {repo_string}"

            )



        owner, name = repo_string.split("/")

        return cls(owner, name)



    def __str__(self) -> str:

        return f"{self.owner}/{self.name}"





def upload_pytest_cache(

    pr_identifier: PRIdentifier,

    repo: GithubRepo,

    job_identifier: str,

    sha: str,

    test_config: str,

    shard: str,

    cache_dir: Path,

    temp_dir: Path,

    bucket: str = BUCKET,

) -> None:

    



    if not isinstance(pr_identifier, PRIdentifier):

        raise ValueError(

            f"pr_identifier must be of type PRIdentifier, not {type(pr_identifier)}"

        )



    if not bucket:

        bucket = BUCKET



                      

    obj_key_prefix = _get_s3_key_prefix(

        pr_identifier, repo, job_identifier, sha, test_config, shard

    )

    zip_file_path = zip_folder(cache_dir, temp_dir / ZIP_UPLOAD / obj_key_prefix)

    obj_key = f"{obj_key_prefix}{os.path.splitext(zip_file_path)[1]}"                               

    upload_file_to_s3(zip_file_path, bucket, obj_key)





def download_pytest_cache(

    pr_identifier: PRIdentifier,

    repo: GithubRepo,

    job_identifier: str,

    dest_cache_dir: Path,

    temp_dir: Path,

    bucket: str = BUCKET,

) -> None:

    

    if not bucket:

        bucket = BUCKET



    if not isinstance(pr_identifier, PRIdentifier):

        raise ValueError(

            f"pr_identifier must be of type PRIdentifier, not {type(pr_identifier)}"

        )



    obj_key_prefix = _get_s3_key_prefix(pr_identifier, repo, job_identifier)



    zip_download_dir = temp_dir / CACHE_ZIP_DOWNLOADS / obj_key_prefix



                                             

    downloads = download_s3_objects_with_prefix(

        bucket, obj_key_prefix, zip_download_dir

    )



    for downloaded_zip in downloads:

                                                                     

        cache_dir_for_shard = (

            temp_dir / UNZIPPED_CACHES / os.urandom(16).hex() / PYTEST_CACHE_DIR_NAME

        )



        unzip_folder(downloaded_zip, cache_dir_for_shard)

        print(f"Merging cache from {downloaded_zip}")

        _merge_pytest_caches(cache_dir_for_shard, dest_cache_dir)





def _get_s3_key_prefix(

    pr_identifier: PRIdentifier,

    repo: GithubRepo,

    job_identifier: str,

    sha: str = "",

    test_config: str = "",

    shard: str = "",

) -> str:

    

    prefix = f"{PYTEST_CACHE_KEY_PREFIX}/{repo.owner}/{repo.name}/{pr_identifier}/{sanitize_for_s3(job_identifier)}"



    if sha:

        prefix += f"/{sha}"

    if test_config:

        prefix += f"/{sanitize_for_s3(test_config)}"

    if shard:

        prefix += f"/{shard}"



    return prefix





def _merge_pytest_caches(

    pytest_cache_dir_to_merge_from: Path, pytest_cache_dir_to_merge_into: Path

) -> None:

                                                                               

                                                  

     

                                                                                    

                                                                                   

                                                                                               

                                                                                       

                                                                                             

    static_files_to_copy = [

        ".gitignore",

        "CACHEDIR.TAG",

        "README.md",

    ]



                                                                             

                                                  

    for static_file in static_files_to_copy:

        source_file = pytest_cache_dir_to_merge_from / static_file

        if not source_file.is_file():

            continue



        dest_file = pytest_cache_dir_to_merge_into / static_file

        if not dest_file.exists():

            copy_file(source_file, dest_file)



                                        

    _merge_lastfailed_files(

        pytest_cache_dir_to_merge_from, pytest_cache_dir_to_merge_into

    )



    _merge_additional_failures_files(

        pytest_cache_dir_to_merge_from, pytest_cache_dir_to_merge_into

    )





def _merge_lastfailed_files(source_pytest_cache: Path, dest_pytest_cache: Path) -> None:

                                                       

    source_lastfailed_file = source_pytest_cache / LASTFAILED_FILE_PATH

    dest_lastfailed_file = dest_pytest_cache / LASTFAILED_FILE_PATH



    if not source_lastfailed_file.exists():

        return

    if not dest_lastfailed_file.exists():

        copy_file(source_lastfailed_file, dest_lastfailed_file)

        return



                                                

    from_lastfailed = load_json_file(source_lastfailed_file)

    to_lastfailed = load_json_file(dest_lastfailed_file)

    merged_content = _merged_lastfailed_content(from_lastfailed, to_lastfailed)



                      

    write_json_file(dest_lastfailed_file, merged_content)





def _merged_lastfailed_content(

    from_lastfailed: dict[str, bool], to_lastfailed: dict[str, bool]

) -> dict[str, bool]:

    



                                                                                          

    for key in from_lastfailed:

        if key not in to_lastfailed:

            to_lastfailed[key] = from_lastfailed[key]



    if len(to_lastfailed) > 1:

                                                                              

        if "" in to_lastfailed:

            del to_lastfailed[""]



    return to_lastfailed





def _merge_additional_failures_files(

    source_pytest_cache: Path, dest_pytest_cache: Path

) -> None:

                                                       

    source_lastfailed_file = (

        source_pytest_cache / TD_HEURISTIC_PREVIOUSLY_FAILED_ADDITIONAL

    )

    dest_lastfailed_file = dest_pytest_cache / TD_HEURISTIC_PREVIOUSLY_FAILED_ADDITIONAL



    if not source_lastfailed_file.exists():

        return

    if not dest_lastfailed_file.exists():

        copy_file(source_lastfailed_file, dest_lastfailed_file)

        return



                                                

    from_lastfailed = load_json_file(source_lastfailed_file)

    to_lastfailed = load_json_file(dest_lastfailed_file)

    merged_content = list(set(from_lastfailed + to_lastfailed))



                      

    write_json_file(dest_lastfailed_file, merged_content)

