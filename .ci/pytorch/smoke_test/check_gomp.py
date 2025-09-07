import ctypes

import os

import sys

from pathlib import Path





def get_gomp_thread():

    

    python_path = Path(sys.executable).resolve()

    python_prefix = (

        python_path.parent.parent

    )                                                  



                                                                       

    abiflags = getattr(sys, "abiflags", "")



                                                                          

    python_version = (

        f"python{sys.version_info.major}.{sys.version_info.minor}{abiflags}"

    )



    libtorch_cpu_path = (

        python_prefix

        / "lib"

        / python_version

        / "site-packages"

        / "torch"

        / "lib"

        / "libtorch_cpu.so"

    )



                                               

    libgomp_path = "/usr/lib64/libgomp.so.1"

                                           

    if not os.path.exists(libgomp_path):

        libgomp_path = f"/usr/lib/{os.uname().machine}-linux-gnu/libgomp.so.1"



    os.environ["GOMP_CPU_AFFINITY"] = "0-3"



    libgomp = ctypes.CDLL(libgomp_path)

    libgomp = ctypes.CDLL(libtorch_cpu_path)



    libgomp.omp_get_max_threads.restype = ctypes.c_int

    libgomp.omp_get_max_threads.argtypes = []



    omp_max_threads = libgomp.omp_get_max_threads()

    return omp_max_threads





def main():

    omp_max_threads = get_gomp_thread()

    print(

        f"omp_max_threads after loading libgomp.so and libtorch_cpu.so: {omp_max_threads}"

    )

    if omp_max_threads == 1:

        raise RuntimeError(

            "omp_max_threads is 1. Check whether libgomp.so is loaded twice."

        )





if __name__ == "__main__":

    main()

