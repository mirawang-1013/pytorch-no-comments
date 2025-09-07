import argparse

import sys

from pathlib import Path





                                                                        

                                                                          

                                                                    

REPO_ROOT = Path(__file__).absolute().parent.parent

sys.path.append(str(REPO_ROOT))



from tools.build_pytorch_libs import build_pytorch

from tools.setup_helpers.cmake import CMake





if __name__ == "__main__":

                                                                     

    parser = argparse.ArgumentParser(description="Build libtorch")

    parser.add_argument("--rerun-cmake", action="store_true", help="rerun cmake")

    parser.add_argument(

        "--cmake-only",

        action="store_true",

        help="Stop once cmake terminates. Leave users a chance to adjust build options",

    )

    options = parser.parse_args()



    build_pytorch(

        version=None,

        cmake_python_library=None,

        build_python=False,

        rerun_cmake=options.rerun_cmake,

        cmake_only=options.cmake_only,

        cmake=CMake(),

    )

