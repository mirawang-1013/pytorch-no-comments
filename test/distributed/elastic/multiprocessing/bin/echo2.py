                      



                                                  

                      

 

                                                                       

                                                         



import argparse

import os





if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="test binary, raises a RuntimeError")

    parser.add_argument("--raises", type=bool, default=False)

    parser.add_argument("msg", type=str)

    args = parser.parse_args()



    rank = int(os.environ["RANK"])



    if args.raises:

        raise RuntimeError(f"raised from {rank}")

    else:

        print(f"{args.msg} from {rank}")

