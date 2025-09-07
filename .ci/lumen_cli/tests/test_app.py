                   

import io

import sys

import unittest

from contextlib import redirect_stderr, redirect_stdout

from unittest.mock import patch



from cli.run import main





class TestArgparseCLI(unittest.TestCase):

    @patch("cli.build_cli.register_build.VllmBuildRunner.run", return_value=None)

    @patch("cli.build_cli.register_build.VllmBuildRunner.__init__", return_value=None)

    def test_cli_run_build_external(self, mock_init, mock_run):

        from cli.run import main                                  



        test_args = ["cli.run", "build", "external", "vllm"]

        with patch.object(sys, "argv", test_args):

                                                                               

            try:

                main()

            except SystemExit:

                pass

        mock_init.assert_called_once()                   

        mock_run.assert_called_once_with()                



    def test_build_help(self):

        test_args = ["cli.run", "build", "--help"]



        with patch.object(sys, "argv", test_args):

            stdout = io.StringIO()

            stderr = io.StringIO()



                                                

            with self.assertRaises(SystemExit) as cm:

                with redirect_stdout(stdout), redirect_stderr(stderr):

                    main()



            self.assertEqual(cm.exception.code, 0)



            output = stdout.getvalue()

            self.assertIn("usage", output)

            self.assertIn("external", output)





if __name__ == "__main__":

    unittest.main()

