                      

"""
Wrapper script to run the isolated hook version of lintrunner.

This allows developers to easily run lintrunner (including with -a for auto-fixes)
using the same isolated environment that the pre-push hook uses, without having
to manually activate/deactivate virtual environments.

Usage:
    python scripts/lintrunner.py          # Check mode (same as git push)
    python scripts/lintrunner.py -a       # Auto-fix mode
    python scripts/lintrunner.py --help   # Show lintrunner help

This module also provides shared functionality for lintrunner hash management.
"""



from __future__ import annotations



import hashlib

import os

import shlex

import shutil

import subprocess

import sys

from pathlib import Path





def find_repo_root() -> Path:

    

    try:

        result = subprocess.run(

            ["git", "rev-parse", "--show-toplevel"],

            capture_output=True,

            text=True,

            check=True,

        )

        return Path(result.stdout.strip())

    except subprocess.CalledProcessError:

        sys.exit("❌ Not in a git repository")





def compute_file_hash(path: Path) -> str:

    

    hasher = hashlib.sha256()

    with path.open("rb") as f:

        while chunk := f.read(8192):

            hasher.update(chunk)

    return hasher.hexdigest()





def read_stored_hash(path: Path) -> str | None:

    if not path.exists():

        return None

    try:

        return path.read_text().strip()

    except Exception:

        return None





                                                 

HOOK_VENV_PATH = ".git/hooks/linter/.venv"





def get_hook_venv_path() -> Path:

    

    repo_root = find_repo_root()

    return repo_root / HOOK_VENV_PATH





def find_hook_venv() -> Path:

    

    venv_dir = get_hook_venv_path()



    if not venv_dir.exists():

        sys.exit(

            f"❌ Hook virtual environment not found at {venv_dir}\n"

            "   Please set this up by running: python scripts/setup_hooks.py"

        )



    return venv_dir





def check_lintrunner_installed(venv_dir: Path) -> None:

    

    result = subprocess.run(

        [

            "uv",

            "pip",

            "show",

            "--python",

            str(venv_dir / "bin" / "python"),

            "lintrunner",

        ],

        stdout=subprocess.DEVNULL,

        stderr=subprocess.DEVNULL,

    )

    if result.returncode != 0:

        sys.exit(

            "❌ lintrunner is required but was not found in the hook environment. "

            "Please run `python scripts/setup_hooks.py` to reinstall."

        )

    print("✅ lintrunner is already installed")





def run_lintrunner(venv_dir: Path, args: list[str]) -> int:

    

                                                                                  

    lintrunner_exe = venv_dir / "bin" / "lintrunner"

    cmd = [str(lintrunner_exe)] + args

    env = os.environ.copy()



                                                                                        

    env["PATH"] = str(venv_dir / "bin") + os.pathsep + env.get("PATH", "")

                                                                                                  

    env["VIRTUAL_ENV"] = str(venv_dir)



                                                                                    

                                                         

    return subprocess.call(cmd, env=env)





def initialize_lintrunner_if_needed(venv_dir: Path) -> None:

    

    repo_root = find_repo_root()

    lintrunner_toml_path = repo_root / ".lintrunner.toml"

    initialized_hash_path = venv_dir / ".lintrunner_plugins_hash"



    if not lintrunner_toml_path.exists():

        print("⚠️ No .lintrunner.toml found. Skipping init.")

        return



    current_hash = compute_file_hash(lintrunner_toml_path)

    stored_hash = read_stored_hash(initialized_hash_path)



    if current_hash != stored_hash:

        print("🔁 Running `lintrunner init` …", file=sys.stderr)

        result = run_lintrunner(venv_dir, ["init"])

        if result != 0:

            sys.exit(f"❌ lintrunner init failed")

        initialized_hash_path.write_text(current_hash)

    else:

        print("✅ Lintrunner plugins already initialized and up to date.")





def main() -> None:

    

    venv_dir = find_hook_venv()

    python_exe = venv_dir / "bin" / "python"



    if not python_exe.exists():

        sys.exit(f"❌ Python executable not found at {python_exe}")



    try:

        print(f"🐍 Virtual env being used: {venv_dir}", file=sys.stderr)



                                                              

        check_lintrunner_installed(venv_dir)



                                                           

        initialize_lintrunner_if_needed(venv_dir)



                                                                                 

        args = sys.argv[1:]

        result = run_lintrunner(venv_dir, args)



                                                                                          

        if result != 0 and "-a" not in args:

            print(

                "\n💡 To auto-fix these issues, run: python scripts/lintrunner.py -a",

                file=sys.stderr,

            )



        sys.exit(result)



    except KeyboardInterrupt:

        print("\n  Lintrunner interrupted by user (KeyboardInterrupt)", file=sys.stderr)

        sys.exit(1)                         





if __name__ == "__main__":

    main()

