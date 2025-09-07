                                                 



from concurrent.futures import Future



import torch

from torch.distributed.checkpoint._experimental.staging import (

    CheckpointStagerConfig,

    DefaultStager,

)

from torch.testing._internal.common_utils import requires_cuda, run_tests, TestCase





class TestDefaultStager(TestCase):

    def setUp(self) -> None:

                                                                

        self.state_dict = {

            "model": torch.nn.Linear(10, 5).state_dict(),

            "optimizer": {"param_groups": [{"lr": 0.01}]},

            "epoch": 5,

            "step": 1000,

            "tensor": torch.randn(3, 4),

            "nested": {"inner_tensor": torch.ones(2, 2), "inner_value": 42},

        }



    @requires_cuda

    def test_sync_staging(self) -> None:

        

        options = CheckpointStagerConfig(use_async_staging=False)

        stager = DefaultStager(options)



                              

        staged_dict = stager.stage(self.state_dict)



                                                             

        self.assertIsInstance(staged_dict, dict)



                                            

        self.assertIn("model", staged_dict)

        self.assertIn("optimizer", staged_dict)

        self.assertEqual(staged_dict["epoch"], 5)

        self.assertEqual(staged_dict["step"], 1000)

        self.assertIn("tensor", staged_dict)

        self.assertIn("nested", staged_dict)



                  

        stager.close()



    @requires_cuda

    def test_async_staging(self) -> None:

        

        options = CheckpointStagerConfig(use_async_staging=True)

        stager = DefaultStager(options)



                              

        result = stager.stage(self.state_dict)



                                          

        self.assertIsInstance(result, Future)



                                         

        staged_dict = result.result()



                                            

        self.assertIn("model", staged_dict)

        self.assertIn("optimizer", staged_dict)

        self.assertEqual(staged_dict["epoch"], 5)

        self.assertEqual(staged_dict["step"], 1000)



                  

        stager.close()



    def test_cuda_non_blocking_without_cuda(self) -> None:

        

        if torch.cuda.is_available():

            self.skipTest("CUDA is available, cannot test CUDA unavailable scenario")



        options = CheckpointStagerConfig(use_non_blocking_copy=True)

        with self.assertRaises(AssertionError):

            DefaultStager(options)



    def test_different_option_combinations(self) -> None:

        

        test_cases = [

                          

            CheckpointStagerConfig(

                use_pinned_memory=False,

                use_shared_memory=False,

                use_async_staging=False,

                use_non_blocking_copy=False,

            ),

                                

            CheckpointStagerConfig(

                use_pinned_memory=True,

                use_shared_memory=False,

                use_async_staging=False,

                use_non_blocking_copy=False,

            ),

                                

            CheckpointStagerConfig(

                use_pinned_memory=False,

                use_shared_memory=True,

                use_async_staging=False,

                use_non_blocking_copy=False,

            ),

        ]



        if torch.cuda.is_available():

                                

            test_cases.append(

                CheckpointStagerConfig(

                    use_pinned_memory=torch.accelerator.is_available(),

                    use_shared_memory=False,

                    use_async_staging=True,

                    use_non_blocking_copy=False,

                )

            )

                                         

            test_cases.append(

                CheckpointStagerConfig(

                    use_pinned_memory=torch.accelerator.is_available(),

                    use_shared_memory=False,

                    use_async_staging=False,

                    use_non_blocking_copy=torch.accelerator.is_available(),

                )

            )



        for options in test_cases:

            with self.subTest(options=options):

                stager = DefaultStager(options)



                                                       

                if options.use_async_staging and torch.accelerator.is_available():

                    result = stager.stage(self.state_dict)

                    self.assertIsInstance(result, Future)

                    staged_dict = result.result()

                else:

                    staged_dict = stager.stage(self.state_dict)



                self.assertIsInstance(staged_dict, dict)

                self.assertIn("model", staged_dict)



                stager.close()



    @requires_cuda

    def test_cuda_tensors_staging(self) -> None:

        

                                             

        cuda_state_dict = {

            "cuda_tensor": torch.randn(3, 4).cuda(),

            "cpu_tensor": torch.randn(2, 3),

            "mixed_model": {

                "weight": torch.randn(5, 5).cuda(),

                "bias": torch.randn(5).cuda(),

            },

        }



        options = CheckpointStagerConfig(use_async_staging=False)

        stager = DefaultStager(options)



        staged_dict = stager.stage(cuda_state_dict)

        assert isinstance(staged_dict, dict)



                                                            

        self.assertIn("cuda_tensor", staged_dict)

        self.assertIn("cpu_tensor", staged_dict)

        self.assertIn("mixed_model", staged_dict)



        stager.close()



    @requires_cuda

    def test_resource_cleanup(self) -> None:

        

        options = CheckpointStagerConfig(use_async_staging=False)

        stager = DefaultStager(options)



                              

        self.assertIsNotNone(stager._state_dict_stager)



                                  

        stager.close()



    def test_multiple_staging_operations(self) -> None:

        

        options = CheckpointStagerConfig(

            use_async_staging=False,

            use_pinned_memory=torch.accelerator.is_available(),

            use_shared_memory=False,

            use_non_blocking_copy=torch.accelerator.is_available(),

        )

        stager = DefaultStager(options)



                                              

        state_dicts = [

            {"model1": torch.nn.Linear(5, 3).state_dict()},

            {"model2": torch.nn.Conv2d(3, 16, 3).state_dict()},

            {"optimizer": {"lr": 0.001, "momentum": 0.9}},

        ]



        staged_results = []

        for state_dict in state_dicts:

            staged_dict = stager.stage(state_dict)

            staged_results.append(staged_dict)



                                                 

        self.assertEqual(len(staged_results), 3)

        for i, result in enumerate(staged_results):

            self.assertIsInstance(result, dict)

                                                          

            for key in state_dicts[i].keys():

                self.assertIn(key, result)



        stager.close()





if __name__ == "__main__":

    run_tests()

