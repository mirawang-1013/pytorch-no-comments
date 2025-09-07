                          



import os



import run_test



from torch.testing._internal.common_utils import run_tests, TestCase





class DummyOptions:

    verbose = False





class DeterminationTest(TestCase):

                                             

    TESTS = [

        "test_nn",

        "test_jit_profiling",

        "test_jit",

        "test_torch",

        "test_cpp_extensions_aot_ninja",

        "test_cpp_extensions_aot_no_ninja",

        "test_utils",

        "test_determination",

        "test_quantization",

    ]



    @classmethod

    def determined_tests(cls, changed_files):

        changed_files = [os.path.normpath(path) for path in changed_files]

        return [

            test

            for test in cls.TESTS

            if run_test.should_run_test(

                run_test.TARGET_DET_LIST, test, changed_files, DummyOptions()

            )

        ]



    def test_target_det_list_is_sorted(self):

                                                                    

                                                                    

                                                                   

                                                                 

        self.assertListEqual(run_test.TARGET_DET_LIST, sorted(run_test.TARGET_DET_LIST))



    def test_config_change_only(self):

        

        self.assertEqual(self.determined_tests([".ci/pytorch/test.sh"]), self.TESTS)



    def test_run_test(self):

        

        self.assertEqual(

            self.determined_tests(["test/run_test.py"]), ["test_determination"]

        )



    def test_non_code_change(self):

        

        self.assertEqual(

            self.determined_tests(["CODEOWNERS", "README.md", "docs/doc.md"]), []

        )



    def test_cpp_file(self):

        

        self.assertEqual(

            self.determined_tests(["aten/src/ATen/native/cpu/Activation.cpp"]),

            self.TESTS,

        )



    def test_test_file(self):

        

        self.assertEqual(

            self.determined_tests(["test/test_jit.py"]),

            ["test_jit_profiling", "test_jit"],

        )

        self.assertEqual(

            self.determined_tests(["test/jit/test_custom_operators.py"]),

            ["test_jit_profiling", "test_jit"],

        )

        self.assertEqual(

            self.determined_tests(

                ["test/quantization/eager/test_quantize_eager_ptq.py"]

            ),

            ["test_quantization"],

        )



    def test_test_internal_file(self):

        

        self.assertEqual(

            self.determined_tests(["torch/testing/_internal/common_quantization.py"]),

            [

                "test_jit_profiling",

                "test_jit",

                "test_quantization",

            ],

        )



    def test_torch_file(self):

        

        self.assertEqual(

                                                         

                                               

            self.determined_tests(["torch/onnx/utils.py"]),

            self.TESTS,

        )

        self.assertEqual(

            self.determined_tests(

                [

                    "torch/autograd/_functions/utils.py",

                    "torch/autograd/_functions/utils.pyi",

                ]

            ),

            ["test_utils"],

        )

        self.assertEqual(

            self.determined_tests(["torch/utils/cpp_extension.py"]),

            [

                "test_cpp_extensions_aot_ninja",

                "test_cpp_extensions_aot_no_ninja",

                "test_utils",

                "test_determination",

            ],

        )



    def test_new_folder(self):

        

        self.assertEqual(self.determined_tests(["new_module/file.py"]), self.TESTS)



    def test_new_test_script(self):

        

        self.assertEqual(self.determined_tests(["test/test_new_test_script.py"]), [])





if __name__ == "__main__":

    run_tests()

