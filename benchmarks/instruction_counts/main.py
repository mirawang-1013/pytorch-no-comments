



                     



import argparse

import sys



from applications import ci

from core.expand import materialize

from definitions.standard import BENCHMARKS

from execution.runner import Runner

from execution.work import WorkOrder





def main(argv: list[str]) -> None:

    work_orders = tuple(

        WorkOrder(label, autolabels, timer_args, timeout=600, retries=2)

        for label, autolabels, timer_args in materialize(BENCHMARKS)

    )



    results = Runner(work_orders).run()

    for work_order in work_orders:

        print(

            work_order.label,

            work_order.autolabels,

            work_order.timer_args.num_threads,

            results[work_order].instructions,

        )





if __name__ == "__main__":

    modes = {

        "debug": main,

        "ci": ci.main,

    }



    parser = argparse.ArgumentParser()

    parser.add_argument("--mode", type=str, choices=list(modes.keys()), default="debug")



    args, remaining_args = parser.parse_known_args(sys.argv)

    modes[args.mode](remaining_args[1:])

