                      



                                                  

                      

 

                                                                       

                                                         



import argparse

import ctypes

import os





if __name__ == "__main__":

    parser = argparse.ArgumentParser(

        description="test binary, triggers a segfault (SIGSEGV)"

    )

    parser.add_argument("--segfault", type=bool, default=False)

    parser.add_argument("msg", type=str)

    args = parser.parse_args()



    rank = int(os.environ["RANK"])



    if args.segfault:

        ctypes.string_at(0)

    else:

        print(f"{args.msg} from {rank}")

