import os

import unittest



from .common import parse_args, run

from .torchbench import setup_torchbench_cwd, TorchBenchmarkRunner





try:

                 

    from aiplatform.utils.sanitizer_status import is_asan_or_tsan

except ImportError:



    def is_asan_or_tsan():

        return False





class TestDynamoBenchmark(unittest.TestCase):

    @unittest.skipIf(is_asan_or_tsan(), "ASAN/TSAN not supported")

    def test_benchmark_infra_runs(self) -> None:

        

        original_dir = setup_torchbench_cwd()

        try:

            args = parse_args(

                [

                    "-dcpu",

                    "--inductor",

                    "--training",

                    "--performance",

                    "--only=BERT_pytorch",

                    "-n1",

                    "--batch-size=1",

                ]

            )

            run(TorchBenchmarkRunner(), args, original_dir)

        finally:

            os.chdir(original_dir)

