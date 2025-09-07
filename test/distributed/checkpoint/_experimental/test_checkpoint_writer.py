                                                 



import os

import shutil

import tempfile

from typing import Any, Optional

from unittest.mock import MagicMock



import torch

from torch.distributed.checkpoint._experimental.checkpoint_writer import (

    CheckpointWriter,

    CheckpointWriterConfig,

    WriterHook,

)

from torch.distributed.checkpoint._experimental.types import RankInfo

from torch.testing._internal.common_utils import run_tests, TestCase





class MockWriterHook(WriterHook):

    



    def __init__(self):

        self.pre_commit_called = False

        self.commit_called = False

        self.pre_commit_path: Optional[str] = None

        self.commit_path: Optional[str] = None

        self.pre_commit_kwargs: Optional[dict[str, Any]] = None

        self.commit_kwargs: Optional[dict[str, Any]] = None



    def pre_commit(self, path: str, **kwargs: Any):

        self.pre_commit_called = True

        self.pre_commit_path = path

        self.pre_commit_kwargs = kwargs



    def post_commit(self, path: str, **kwargs: Any):

        self.commit_called = True

        self.commit_path = path

        self.commit_kwargs = kwargs





class TestCheckpointWriterConfig(TestCase):

    def test_default_values(self):

        

        options = CheckpointWriterConfig()

        self.assertEqual(options.write_barrier_timeout_secs, 600)



    def test_custom_values(self):

        

        options = CheckpointWriterConfig(write_barrier_timeout_secs=300)

        self.assertEqual(options.write_barrier_timeout_secs, 300)





class TestCheckpointWriter(TestCase):

    def setUp(self):

                                                           

        self.temp_dir = tempfile.mkdtemp()



                             

        self.rank_info = RankInfo(

            global_rank=0,

            global_world_size=1,

        )

        self.options = CheckpointWriterConfig()

        self.mock_barrier = MagicMock()

        self.mock_hook = MockWriterHook()



                                      

        self.writer = CheckpointWriter(

            config=self.options,

            rank_info=self.rank_info,

            barrier=self.mock_barrier,

            commit_hook=self.mock_hook,

        )



                                        

        self.state_dict = {

            "model": torch.nn.Linear(10, 5).state_dict(),

            "optimizer": {"param_groups": [{"lr": 0.01}]},

            "epoch": 5,

            "step": 1000,

        }



    def tearDown(self):

                                          

        shutil.rmtree(self.temp_dir)



    def test_write_creates_checkpoint_file(self):

        

                                    

        checkpoint_path = os.path.join(self.temp_dir, "checkpoint")



                    

        self.writer.write(checkpoint_path, self.state_dict)



                                                

        expected_file_path = os.path.join(

            checkpoint_path, f"checkpoint_{self.rank_info.global_rank}.pt"

        )

        self.assertTrue(os.path.exists(expected_file_path))



                                                     

        loaded_state_dict = torch.load(expected_file_path)

        self.assertIn("model", loaded_state_dict)

        self.assertIn("optimizer", loaded_state_dict)

        self.assertEqual(loaded_state_dict["epoch"], 5)

        self.assertEqual(loaded_state_dict["step"], 1000)



    def test_write_calls_barrier(self):

        

                                    

        checkpoint_path = os.path.join(self.temp_dir, "checkpoint")



                    

        self.writer.write(checkpoint_path, self.state_dict)



                                            

        self.mock_barrier.execute_barrier.assert_called_once()



    def test_write_calls_commit_hooks(self):

        

                                    

        checkpoint_path = os.path.join(self.temp_dir, "checkpoint")



                                           

        kwargs = {"extra": "value"}

        self.writer.write(checkpoint_path, self.state_dict, **kwargs)



                                                                                

        self.assertTrue(self.mock_hook.pre_commit_called)

        self.assertEqual(self.mock_hook.pre_commit_path, checkpoint_path)

        self.assertEqual(

            self.mock_hook.pre_commit_kwargs is not None

            and self.mock_hook.pre_commit_kwargs["extra"],

            "value",

        )



                                                                            

        self.assertTrue(self.mock_hook.commit_called)

        self.assertEqual(self.mock_hook.commit_path, checkpoint_path)

        self.assertEqual(

            self.mock_hook.commit_kwargs is not None

            and self.mock_hook.commit_kwargs["extra"],

            "value",

        )



    def test_write_without_barrier(self):

        

                                           

        writer = CheckpointWriter(

            config=self.options,

            rank_info=self.rank_info,

            barrier=None,

            commit_hook=self.mock_hook,

        )



                                    

        checkpoint_path = os.path.join(self.temp_dir, "checkpoint_no_barrier")



                    

        writer.write(checkpoint_path, self.state_dict)



                                                

        expected_file_path = os.path.join(

            checkpoint_path, f"checkpoint_{self.rank_info.global_rank}.pt"

        )

        self.assertTrue(os.path.exists(expected_file_path))



    def test_write_without_commit_hook(self):

        

                                               

        writer = CheckpointWriter(

            config=self.options,

            rank_info=self.rank_info,

            barrier=self.mock_barrier,

            commit_hook=None,

        )



                                    

        checkpoint_path = os.path.join(self.temp_dir, "checkpoint_no_hook")



                    

        writer.write(checkpoint_path, self.state_dict)



                                                

        expected_file_path = os.path.join(

            checkpoint_path, f"checkpoint_{self.rank_info.global_rank}.pt"

        )

        self.assertTrue(os.path.exists(expected_file_path))



                                                  

        self.mock_barrier.execute_barrier.assert_called_once()



    def test_close(self):

        

                                                                            

        self.writer.close()





if __name__ == "__main__":

    run_tests()

