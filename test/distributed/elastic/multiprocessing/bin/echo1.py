                      



                                                  

                      

 

                                                                       

                                                         



import argparse

import os

import sys





if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="test binary, exits with exitcode")

    parser.add_argument("--exitcode", type=int, default=0)

    parser.add_argument("msg", type=str)

    args = parser.parse_args()



    rank = int(os.environ["RANK"])

    exitcode = args.exitcode

    if exitcode != 0:

        print(f"exit {exitcode} from {rank}", file=sys.stderr)

        sys.exit(exitcode)

    else:

        print(f"{args.msg} stdout from {rank}")

        print(f"{args.msg} stderr from {rank}", file=sys.stderr)

