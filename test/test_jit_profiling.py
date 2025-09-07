                           



import sys

sys.argv.append("--jit-executor=profiling")

from test_jit import *              



if __name__ == '__main__':

    run_tests()

