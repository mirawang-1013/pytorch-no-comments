                      



import argparse

import os

import shutil

import subprocess

import sys

import tempfile

import urllib.request

from typing import cast, NoReturn, Optional





def parse_arguments() -> argparse.Namespace:

    

    parser = argparse.ArgumentParser(

        description=(

            "Download and apply a Pull Request (PR) patch from the PyTorch GitHub repository "

            "to your local PyTorch installation.\n\n"

            "Best Practice: Since this script involves hot-patching PyTorch, it's recommended to use "

            "a disposable environment like a Docker container or a dedicated Python virtual environment (venv). "

            "This ensures that if the patching fails, you can easily recover by resetting the environment."

        ),

        epilog=(

            "Example:\n"

            "  python nightly_hotpatch.py 12345\n"

            "  python nightly_hotpatch.py 12345 --directory /path/to/pytorch --strip 1\n\n"

            "These commands will download the patch for PR #12345 and apply it to your local "

            "PyTorch installation."

        ),

        formatter_class=argparse.RawDescriptionHelpFormatter,

    )



    parser.add_argument(

        "PR_NUMBER",

        type=int,

        help="The number of the Pull Request (PR) from the PyTorch GitHub repository to download and apply as a patch.",

    )



    parser.add_argument(

        "--directory",

        "-d",

        type=str,

        default=None,

        help="Optional. Specify the target directory to apply the patch. "

        "If not provided, the script will use the PyTorch installation path.",

    )



    parser.add_argument(

        "--strip",

        "-p",

        type=int,

        default=1,

        help="Optional. Specify the strip count to remove leading directories from file paths in the patch. Default is 1.",

    )



    return parser.parse_args()





def get_pytorch_path() -> str:

    

    try:

        import torch



        torch_paths: list[str] = cast(list[str], torch.__path__)

        torch_path: str = torch_paths[0]

        parent_path: str = os.path.dirname(torch_path)

        print(f"PyTorch is installed at: {torch_path}")

        print(f"Parent directory for patching: {parent_path}")

        return parent_path

    except ImportError:

        handle_import_error()





def handle_import_error() -> NoReturn:

    

    print("Error: PyTorch is not installed in the current Python environment.")

    sys.exit(1)





def download_patch(pr_number: int, repo_url: str, download_dir: str) -> str:

    

    patch_url = f"{repo_url}/pull/{pr_number}.diff"

    patch_file = os.path.join(download_dir, f"pr-{pr_number}.patch")

    print(f"Downloading PR #{pr_number} patch from {patch_url}...")

    try:

        with (

            urllib.request.urlopen(patch_url) as response,

            open(patch_file, "wb") as out_file,

        ):

            shutil.copyfileobj(response, out_file)

        if not os.path.isfile(patch_file):

            print(f"Failed to download patch for PR #{pr_number}")

            sys.exit(1)

        print(f"Patch downloaded to {patch_file}")

        return patch_file

    except urllib.error.HTTPError as e:

        print(f"HTTP Error: {e.code} when downloading patch for PR #{pr_number}")

        sys.exit(1)

    except Exception as e:

        print(f"An error occurred while downloading the patch: {e}")

        sys.exit(1)





def apply_patch(patch_file: str, target_dir: Optional[str], strip_count: int) -> None:

    

    if target_dir:

        print(f"Applying patch in directory: {target_dir}")

    else:

        print("No target directory specified. Using PyTorch installation path.")



    print(f"Applying patch with strip count: {strip_count}")

    try:

                                                            

        patch_command = ["patch", f"-p{strip_count}", "-i", patch_file]



        if target_dir:

            patch_command.insert(

                1, f"-d{target_dir}"

            )                                        

            print(f"Running command: {' '.join(patch_command)}")

            result = subprocess.run(patch_command, capture_output=True, text=True)

        else:

            patch_command.insert(1, f"-d{target_dir}")

            print(f"Running command: {' '.join(patch_command)}")

            result = subprocess.run(patch_command, capture_output=True, text=True)



                                                     

        if result.returncode != 0:

            print("Failed to apply patch.")

            print("Patch output:")

            print(result.stdout)

            print(result.stderr)

            sys.exit(1)

        else:

            print("Patch applied successfully.")

    except FileNotFoundError:

        print("Error: The 'patch' utility is not installed or not found in PATH.")

        sys.exit(1)

    except Exception as e:

        print(f"An error occurred while applying the patch: {e}")

        sys.exit(1)





def main() -> None:

    

    args = parse_arguments()

    pr_number = args.PR_NUMBER

    custom_target_dir = args.directory

    strip_count = args.strip



    if custom_target_dir:

        if not os.path.isdir(custom_target_dir):

            print(

                f"Error: The specified target directory '{custom_target_dir}' does not exist."

            )

            sys.exit(1)

        target_dir = custom_target_dir

        print(f"Using custom target directory: {target_dir}")

    else:

        target_dir = get_pytorch_path()



    repo_url = "https://github.com/pytorch/pytorch"



    with tempfile.TemporaryDirectory() as tmpdirname:

        patch_file = download_patch(pr_number, repo_url, tmpdirname)

        apply_patch(patch_file, target_dir, strip_count)





if __name__ == "__main__":

    main()

