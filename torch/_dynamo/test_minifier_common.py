



import dataclasses

import io

import logging

import os

import re

import shutil

import subprocess

import sys

import tempfile

import traceback

from collections.abc import Sequence

from typing import Any, Optional, Union

from unittest.mock import patch



import torch

import torch._dynamo

import torch._dynamo.test_case

from torch._dynamo.trace_rules import _as_posix_path

from torch.utils._traceback import report_compile_source_on_error





@dataclasses.dataclass

class MinifierTestResult:

    minifier_code: str

    repro_code: str



    def _get_module(self, t: str) -> str:

        match = re.search(r"class Repro\(torch\.nn\.Module\):\s+([ ].*\n| *\n)+", t)

        assert match is not None, "failed to find module"

        r = match.group(0)

        r = re.sub(r"\s+$", "\n", r, flags=re.MULTILINE)

        r = re.sub(r"\n{3,}", "\n\n", r)

        return r.strip()



    def get_exported_program_path(self) -> Optional[str]:

                                                                              

                                                           

        pattern = r'torch\.export\.load\(\s*["\'](.*?)["\']\s*\)'

                                            

        match = re.search(pattern, self.repro_code)

                                                             

        if match:

            file_path = match.group(1)

            return file_path

        return None



    def minifier_module(self) -> str:

        return self._get_module(self.minifier_code)



    def repro_module(self) -> str:

        return self._get_module(self.repro_code)





class MinifierTestBase(torch._dynamo.test_case.TestCase):

    DEBUG_DIR = tempfile.mkdtemp()



    @classmethod

    def setUpClass(cls) -> None:

        super().setUpClass()

        if not os.path.exists(cls.DEBUG_DIR):

            cls.DEBUG_DIR = tempfile.mkdtemp()

        cls._exit_stack.enter_context(                              

            torch._dynamo.config.patch(debug_dir_root=cls.DEBUG_DIR)

        )

                                                                             

                                                      

        cls._exit_stack.enter_context(                              

            torch._inductor.config.patch(

                {

                                                                      

                    "pattern_matcher": False,

                                                                          

                    "compile_threads": 1,

                                                                      

                    "cpp.vec_isa_ok": False,

                }

            )

        )



    @classmethod

    def tearDownClass(cls) -> None:

        if os.getenv("PYTORCH_KEEP_TMPDIR", "0") != "1":

            shutil.rmtree(cls.DEBUG_DIR)

        else:

            print(f"test_minifier_common tmpdir kept at: {cls.DEBUG_DIR}")

        cls._exit_stack.close()                              



    def _gen_codegen_fn_patch_code(self, device: str, bug_type: str) -> str:

        assert bug_type in ("compile_error", "runtime_error", "accuracy")

        return f"""\
{torch._dynamo.config.codegen_config()}
{torch._inductor.config.codegen_config()}
torch._inductor.config.{"cpp" if device == "cpu" else "triton"}.inject_relu_bug_TESTING_ONLY = {bug_type!r}
"""



    def _maybe_subprocess_run(

        self, args: Sequence[Any], *, isolate: bool, cwd: Optional[str] = None

    ) -> subprocess.CompletedProcess[bytes]:

        from torch._inductor.cpp_builder import normalize_path_separator



        if not isolate:

            assert len(args) >= 2, args

            assert args[0] == "python3", args

            if args[1] == "-c":

                assert len(args) == 3, args

                code = args[2]

                args = ["-c"]

            else:

                assert len(args) >= 2, args

                with open(args[1]) as f:

                                                      

                    code = normalize_path_separator(f.read())

                args = args[1:]



                                                                  

                                                                              

                                                                         

                                                 



                                                                           

                                                   

            dynamo_config = torch._dynamo.config.get_config_copy()

            inductor_config = torch._inductor.config.get_config_copy()

            try:

                stderr = io.StringIO()

                log_handler = logging.StreamHandler(stderr)

                log = logging.getLogger("torch._dynamo")

                log.addHandler(log_handler)

                try:

                    prev_cwd = _as_posix_path(os.getcwd())

                    if cwd is not None:

                        cwd = _as_posix_path(cwd)

                        os.chdir(cwd)

                    with patch("sys.argv", args), report_compile_source_on_error():

                        exec(code, {"__name__": "__main__", "__compile_source__": code})

                    rc = 0

                except Exception:

                    rc = 1

                    traceback.print_exc(file=stderr)

                finally:

                    log.removeHandler(log_handler)

                    if cwd is not None:

                        os.chdir(prev_cwd)                                    

                                                                          

                            

                    torch._dynamo.reset()

            finally:

                torch._dynamo.config.load_config(dynamo_config)

                torch._inductor.config.load_config(inductor_config)



                                                                 

            return subprocess.CompletedProcess(

                args,

                rc,

                b"",

                stderr.getvalue().encode("utf-8"),

            )

        else:

            if cwd is not None:

                cwd = _as_posix_path(cwd)

            return subprocess.run(args, capture_output=True, cwd=cwd, check=False)



                                              

                                                                          

                                                       

    def _run_test_code(

        self, code: str, *, isolate: bool

    ) -> tuple[subprocess.CompletedProcess[bytes], Union[str, Any]]:

        proc = self._maybe_subprocess_run(

            ["python3", "-c", code], isolate=isolate, cwd=self.DEBUG_DIR

        )



        print("test stdout:", proc.stdout.decode("utf-8"))

        print("test stderr:", proc.stderr.decode("utf-8"))

        repro_dir_match = re.search(

            r"(\S+)minifier_launcher.py", proc.stderr.decode("utf-8")

        )

        if repro_dir_match is not None:

            return proc, repro_dir_match.group(1)

        return proc, None



                                                      

    def _run_minifier_launcher(

        self,

        repro_dir: str,

        isolate: bool,

        *,

        minifier_args: Sequence[Any] = (),

        repro_after: Optional[str] = None,

    ) -> tuple[subprocess.CompletedProcess[bytes], str]:

        self.assertIsNotNone(repro_dir)

        launch_file = _as_posix_path(os.path.join(repro_dir, "minifier_launcher.py"))

        with open(launch_file) as f:

            launch_code = f.read()

        self.assertTrue(os.path.exists(launch_file))



        args = ["python3", launch_file, "minify", *minifier_args]

        if not isolate and repro_after != "aot_inductor":

                                                           

                                                                

            args.append("--no-isolate")

        launch_proc = self._maybe_subprocess_run(args, isolate=isolate, cwd=repro_dir)

        print("minifier stdout:", launch_proc.stdout.decode("utf-8"))

        stderr = launch_proc.stderr.decode("utf-8")

        print("minifier stderr:", stderr)

        self.assertNotIn("Input graph did not fail the tester", stderr)



        return launch_proc, launch_code



                                          

    def _run_repro(

        self, repro_dir: str, *, isolate: bool = True

    ) -> tuple[subprocess.CompletedProcess[bytes], str]:

        self.assertIsNotNone(repro_dir)

        repro_file = _as_posix_path(os.path.join(repro_dir, "repro.py"))

        with open(repro_file) as f:

            repro_code = f.read()

        self.assertTrue(os.path.exists(repro_file))



        repro_proc = self._maybe_subprocess_run(

            ["python3", repro_file], isolate=isolate, cwd=repro_dir

        )

        print("repro stdout:", repro_proc.stdout.decode("utf-8"))

        print("repro stderr:", repro_proc.stderr.decode("utf-8"))

        return repro_proc, repro_code



                                

                                                      

                                                                             

                                                  

    def _gen_test_code(self, run_code: str, repro_after: str, repro_level: int) -> str:

        repro_after_line = ""

        if repro_after == "aot_inductor":

            repro_after_line = (

                "torch._inductor.config.aot_inductor.dump_aoti_minifier = True"

            )

        elif repro_after:

            repro_after_line = f"""\
torch._dynamo.config.repro_after = "{repro_after}"
        """

        return f"""\
import torch
import torch._dynamo
import torch._inductor
{_as_posix_path(torch._dynamo.config.codegen_config())}
{_as_posix_path(torch._inductor.config.codegen_config())}
{repro_after_line}
torch._dynamo.config.repro_level = {repro_level}
torch._inductor.config.aot_inductor.repro_level = {repro_level}
torch._dynamo.config.debug_dir_root = "{_as_posix_path(self.DEBUG_DIR)}"
{run_code}
"""



                                

                                                   

                                 

                                                   

                                       

     

                                                                  

                                                                 

                       

    def _run_full_test(

        self,

        run_code: str,

        repro_after: str,

        expected_error: Optional[str],

        *,

        isolate: bool,

        minifier_args: Sequence[Any] = (),

    ) -> Optional[MinifierTestResult]:

        if isolate:

            repro_level = 3

        elif expected_error is None or expected_error == "AccuracyError":

            repro_level = 4

        else:

            repro_level = 2

        test_code = self._gen_test_code(run_code, repro_after, repro_level)

        print("running test", file=sys.stderr)

        test_proc, repro_dir = self._run_test_code(test_code, isolate=isolate)

        if expected_error is None:

                                                

            self.assertEqual(test_proc.returncode, 0)

            self.assertIsNone(repro_dir)

            return None

                                                                       

                                                               

        self.assertIn(expected_error, test_proc.stderr.decode("utf-8"))

        self.assertIsNotNone(repro_dir)

        print("running minifier", file=sys.stderr)

        _minifier_proc, minifier_code = self._run_minifier_launcher(

            repro_dir,

            isolate=isolate,

            minifier_args=minifier_args,

            repro_after=repro_after,

        )

        print("running repro", file=sys.stderr)

        repro_proc, repro_code = self._run_repro(repro_dir, isolate=isolate)

        self.assertIn(expected_error, repro_proc.stderr.decode("utf-8"))

        self.assertNotEqual(repro_proc.returncode, 0)

        return MinifierTestResult(minifier_code=minifier_code, repro_code=repro_code)

