                                                 



import os

import shutil

import tempfile



import torch

from torch.distributed.checkpoint._experimental.barriers import BarrierConfig

from torch.distributed.checkpoint._experimental.builder import (

    make_async_checkpointer,

    make_sync_checkpointer,

)

from torch.distributed.checkpoint._experimental.checkpointer import (

    AsyncCheckpointer,

    SyncCheckpointer,

)

from torch.distributed.checkpoint._experimental.config import CheckpointerConfig

from torch.distributed.checkpoint._experimental.staging import CheckpointStagerConfig

from torch.distributed.checkpoint._experimental.types import RankInfo

from torch.testing._internal.common_utils import run_tests, TestCase





class TestMakeCheckpointer(TestCase):

    def setUp(self) -> None:

                                                      

        self.temp_dir = tempfile.mkdtemp()



                                         

        self.rank_info = RankInfo(

            global_world_size=1,

            global_rank=0,

        )



                                        

        self.state_dict = {

            "model": torch.nn.Linear(10, 5).state_dict(),

            "optimizer": {"param_groups": [{"lr": 0.01}]},

            "epoch": 5,

            "step": 1000,

        }



    def tearDown(self) -> None:

                                          

        shutil.rmtree(self.temp_dir)



    def test_make_sync_checkpointer(self) -> None:

        



                                                                         

        config = CheckpointerConfig(barrier_config=BarrierConfig(barrier_type=None))

        checkpointer = make_sync_checkpointer(config=config, rank_info=self.rank_info)



                                                 

        self.assertIsInstance(checkpointer, SyncCheckpointer)



                                                

        checkpoint_path = os.path.join(self.temp_dir, "checkpoint_factory_sync")

        result = checkpointer.save(checkpoint_path, self.state_dict)

        self.assertIsNone(result)                          



                                       

        checkpoint_file = os.path.join(

            checkpoint_path, f"checkpoint_{self.rank_info.global_rank}.pt"

        )

        self.assertTrue(os.path.exists(checkpoint_file))



                      

        loaded_state_dict = checkpointer.load(checkpoint_path)

        self.assertEqual(loaded_state_dict["epoch"], 5)



    def test_make_sync_checkpointer_with_config_first(self) -> None:

        

                                                                 

        config = CheckpointerConfig(barrier_config=BarrierConfig(barrier_type=None))

        checkpointer = make_sync_checkpointer(config=config, rank_info=self.rank_info)



                                                 

        self.assertIsInstance(checkpointer, SyncCheckpointer)



                                                

        checkpoint_path = os.path.join(

            self.temp_dir, "checkpoint_factory_sync_config_first"

        )

        result = checkpointer.save(checkpoint_path, self.state_dict)

        self.assertIsNone(result)                          



                                       

        checkpoint_file = os.path.join(

            checkpoint_path, f"checkpoint_{self.rank_info.global_rank}.pt"

        )

        self.assertTrue(os.path.exists(checkpoint_file))



    def test_make_sync_checkpointer_with_custom_config(self) -> None:

        

                                                

        config = CheckpointerConfig(barrier_config=BarrierConfig(barrier_type=None))



                                                         

        checkpointer = make_sync_checkpointer(rank_info=self.rank_info, config=config)



                                                 

        self.assertIsInstance(checkpointer, SyncCheckpointer)



                                                

        checkpoint_path = os.path.join(

            self.temp_dir, "checkpoint_factory_sync_custom_config"

        )

        result = checkpointer.save(checkpoint_path, self.state_dict)

        self.assertIsNone(result)                          



                                       

        checkpoint_file = os.path.join(

            checkpoint_path, f"checkpoint_{self.rank_info.global_rank}.pt"

        )

        self.assertTrue(os.path.exists(checkpoint_file))



                      

        loaded_state_dict = checkpointer.load(checkpoint_path)

        self.assertEqual(loaded_state_dict["epoch"], 5)



    def test_make_async_checkpointer(self) -> None:

        

                                                                                  

        config: CheckpointerConfig = CheckpointerConfig()

        config.staging_config = CheckpointStagerConfig(

            use_non_blocking_copy=torch.accelerator.is_available(),

            use_pinned_memory=torch.accelerator.is_available(),

        )

        checkpointer = make_async_checkpointer(config=config, rank_info=self.rank_info)



        try:

                                                       

            self.assertIsInstance(checkpointer, AsyncCheckpointer)



                                                     

            checkpoint_path = os.path.join(self.temp_dir, "checkpoint_factory_async")

            stage_future, write_future = checkpointer.save(

                checkpoint_path, self.state_dict

            )



                                         

            self.assertIsNotNone(stage_future)

            self.assertIsNotNone(write_future)



                                 

            stage_future.result()

            write_future.result()



                                           

            checkpoint_file = os.path.join(

                checkpoint_path, f"checkpoint_{self.rank_info.global_rank}.pt"

            )

            self.assertTrue(os.path.exists(checkpoint_file))



                          

            loaded_state_dict = checkpointer.load(checkpoint_path)

            self.assertEqual(loaded_state_dict["epoch"], 5)



        finally:

                      

            checkpointer.close()





if __name__ == "__main__":

    run_tests()

