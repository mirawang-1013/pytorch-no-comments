                                                 



import os

import shutil

import tempfile

from concurrent.futures import Future

from unittest.mock import Mock



import torch

from torch.distributed.checkpoint._experimental.checkpoint_process import (

    CheckpointProcess,

    CheckpointProcessConfig,

)

from torch.distributed.checkpoint._experimental.checkpoint_reader import (

    CheckpointReader,

)

from torch.distributed.checkpoint._experimental.checkpoint_writer import (

    CheckpointWriter,

    CheckpointWriterConfig,

)

from torch.distributed.checkpoint._experimental.checkpointer import (

    AsyncCheckpointer,

    Checkpointer,

    SyncCheckpointer,

)

from torch.distributed.checkpoint._experimental.staging import (

    CheckpointStagerConfig,

    DefaultStager,

)

from torch.distributed.checkpoint._experimental.types import RankInfo

from torch.testing._internal.common_utils import run_tests, TestCase





def subprocess_init_fn(name: str, parent_pid: int) -> None:

    

    assert name == "test-async-checkpointer", f"Unexpected subprocess name: {name}"

    assert os.getpid() != parent_pid, "This was supposed to run in a different process"

    assert os.getppid() == parent_pid, (

        "This was supposed to run as a child to main process"

    )





def ckpt_writer_init_fn(**kwargs) -> CheckpointWriter:

    

    return CheckpointWriter(

        config=kwargs.get("config"),

        rank_info=kwargs.get("rank_info"),

    )





class TestCheckpointer(TestCase):

    



    def setUp(self):

                                                      

        self.temp_dir = tempfile.mkdtemp()



                                         

        self.rank_info = RankInfo(

            global_world_size=1,

            global_rank=0,

        )

        self.writer_config = CheckpointWriterConfig()



                                   

        self.reader = CheckpointReader(

            rank_info=self.rank_info,

        )



                                      

        self.state_dict = {

            "model": torch.nn.Linear(10, 5).state_dict(),

            "optimizer": {"param_groups": [{"lr": 0.01}]},

            "epoch": 5,

            "step": 1000,

        }



    def tearDown(self):

                                          

        shutil.rmtree(self.temp_dir)



    def _create_sync_checkpointer(self) -> SyncCheckpointer:

        

        writer = CheckpointWriter(

            config=self.writer_config,

            rank_info=self.rank_info,

        )

        return SyncCheckpointer(writer, self.reader)



    def _create_async_checkpointer(self) -> AsyncCheckpointer:

        

                                                    

                                                                            

        stager_config = CheckpointStagerConfig(

            use_async_staging=True,

            use_pinned_memory=False,                                       

            use_shared_memory=True,

            use_non_blocking_copy=False,                                

        )



                               

        process_config = CheckpointProcessConfig(

            subprocess_init_timeout_secs=30,

            subprocess_shutdown_timeout_secs=60,

        )



                       

        checkpoint_stager = DefaultStager(stager_config)



                                   

        checkpoint_process = CheckpointProcess(

            rank_info=self.rank_info,

            config=process_config,

            subprocess_init_fn=subprocess_init_fn,

            subprocess_init_args=(

                "test-async-checkpointer",

                os.getpid(),

            ),

            checkpoint_writer_init_fn=ckpt_writer_init_fn,

            checkpoint_writer_init_args={

                "config": self.writer_config,

                "rank_info": self.rank_info,

            },

        )



                                         

        checkpoint_process.process_creation_future.result()



        return AsyncCheckpointer(

            checkpoint_stager=checkpoint_stager,

            checkpoint_process=checkpoint_process,

            reader=self.reader,

        )



    def _get_checkpointers(self):

        

        return [

            ("sync", self._create_sync_checkpointer()),

            ("async", self._create_async_checkpointer()),

        ]



    def _save_checkpoint(self, checkpointer: Checkpointer, path, state_dict, **kwargs):

        

        result = checkpointer.save(path, state_dict, **kwargs)

        return (None, None) if result is None else result



    def _wait_for_save(self, stage_future, write_future):

        

        if write_future is not None:

            write_future.result()

        if stage_future is not None:

            stage_future.result()



    def test_save_and_load_basic(self):

        

        for checkpointer_type, checkpointer in self._get_checkpointers():

            with self.subTest(checkpointer_type=checkpointer_type):

                try:

                    checkpoint_path = os.path.join(

                        self.temp_dir, f"checkpoint_{checkpointer_type}"

                    )



                                         

                    stage_future, write_future = self._save_checkpoint(

                        checkpointer, checkpoint_path, self.state_dict

                    )

                    self._wait_for_save(stage_future, write_future)



                                                            

                    checkpoint_file = os.path.join(

                        checkpoint_path, f"checkpoint_{self.rank_info.global_rank}.pt"

                    )

                    self.assertTrue(os.path.exists(checkpoint_file))



                                                                

                    loaded_state_dict = checkpointer.load(checkpoint_path)



                                                        

                    self.assertIn("model", loaded_state_dict)

                    self.assertIn("optimizer", loaded_state_dict)

                    self.assertEqual(loaded_state_dict["epoch"], 5)

                    self.assertEqual(loaded_state_dict["step"], 1000)



                finally:

                    checkpointer.close()



    def test_load_with_map_location(self):

        

        for checkpointer_type, checkpointer in self._get_checkpointers():

            with self.subTest(checkpointer_type=checkpointer_type):

                try:

                    checkpoint_path = os.path.join(

                        self.temp_dir, f"checkpoint_map_{checkpointer_type}"

                    )



                                         

                    stage_future, write_future = self._save_checkpoint(

                        checkpointer, checkpoint_path, self.state_dict

                    )

                    self._wait_for_save(stage_future, write_future)



                                            

                    loaded_state_dict = checkpointer.load(

                        checkpoint_path, default_map_location="cpu"

                    )



                                                        

                    self.assertIn("model", loaded_state_dict)

                    self.assertEqual(loaded_state_dict["epoch"], 5)



                finally:

                    checkpointer.close()



    def test_partial_load(self):

        

        for checkpointer_type, checkpointer in self._get_checkpointers():

            with self.subTest(checkpointer_type=checkpointer_type):

                try:

                    checkpoint_path = os.path.join(

                        self.temp_dir, f"checkpoint_partial_{checkpointer_type}"

                    )



                                              

                    stage_future, write_future = self._save_checkpoint(

                        checkpointer, checkpoint_path, self.state_dict

                    )

                    self._wait_for_save(stage_future, write_future)



                                                       

                    partial_state_dict = {

                        "model": torch.nn.Linear(10, 5).state_dict(),

                        "epoch": None,

                    }



                                                              

                    loaded_state_dict = checkpointer.load(

                        checkpoint_path, state_dict=partial_state_dict

                    )



                                                   

                    self.assertIn("model", loaded_state_dict)

                    self.assertIn("epoch", loaded_state_dict)

                    self.assertEqual(loaded_state_dict["epoch"], 5)

                    self.assertNotIn("step", loaded_state_dict)

                    self.assertNotIn("optimizer", loaded_state_dict)



                finally:

                    checkpointer.close()



    def test_load_strict_mode(self):

        

        for checkpointer_type, checkpointer in self._get_checkpointers():

            with self.subTest(checkpointer_type=checkpointer_type):

                try:

                    checkpoint_path = os.path.join(

                        self.temp_dir, f"checkpoint_strict_{checkpointer_type}"

                    )



                                                         

                    limited_state_dict = {"model": torch.nn.Linear(10, 5).state_dict()}

                    stage_future, write_future = self._save_checkpoint(

                        checkpointer, checkpoint_path, limited_state_dict

                    )

                    self._wait_for_save(stage_future, write_future)



                                                                         

                    partial_state_dict = {

                        "model": torch.nn.Linear(10, 5).state_dict(),

                        "missing_key": None,

                    }



                                                       

                    with self.assertRaises(RuntimeError) as cm:

                        checkpointer.load(

                            checkpoint_path, state_dict=partial_state_dict, strict=True

                        )



                    self.assertIn("missing keys", str(cm.exception))



                                                     

                    loaded_state_dict = checkpointer.load(

                        checkpoint_path, state_dict=partial_state_dict, strict=False

                    )

                    self.assertIn("model", loaded_state_dict)



                finally:

                    checkpointer.close()



    def test_save_with_kwargs(self):

        

        for checkpointer_type, checkpointer in self._get_checkpointers():

            with self.subTest(checkpointer_type=checkpointer_type):

                try:

                    checkpoint_path = os.path.join(

                        self.temp_dir, f"checkpoint_kwargs_{checkpointer_type}"

                    )



                                                                                       

                                                                                       

                    if checkpointer_type == "sync":

                                                                                                        

                        stage_future, write_future = self._save_checkpoint(

                            checkpointer,

                            checkpoint_path,

                            self.state_dict,

                            custom_arg="test_value",

                            another_arg=42,

                        )

                    else:

                                                                                                  

                                                                                

                        stage_future, write_future = self._save_checkpoint(

                            checkpointer,

                            checkpoint_path,

                            self.state_dict,

                        )



                    self._wait_for_save(stage_future, write_future)



                                                   

                    checkpoint_file = os.path.join(

                        checkpoint_path, f"checkpoint_{self.rank_info.global_rank}.pt"

                    )

                    self.assertTrue(os.path.exists(checkpoint_file))



                finally:

                    checkpointer.close()



    def test_nested_dict_partial_load(self):

        

        for checkpointer_type, checkpointer in self._get_checkpointers():

            with self.subTest(checkpointer_type=checkpointer_type):

                try:

                                                                  

                    nested_state_dict = {

                        "model": {

                            "layer1": {

                                "weight": torch.randn(5, 10),

                                "bias": torch.randn(5),

                            },

                            "layer2": {

                                "weight": torch.randn(2, 5),

                                "bias": torch.randn(2),

                            },

                        },

                        "metadata": {"epoch": 10, "step": 2000},

                    }



                    checkpoint_path = os.path.join(

                        self.temp_dir, f"checkpoint_nested_{checkpointer_type}"

                    )



                                                

                    stage_future, write_future = self._save_checkpoint(

                        checkpointer, checkpoint_path, nested_state_dict

                    )

                    self._wait_for_save(stage_future, write_future)



                                                                             

                    partial_state_dict = {

                        "model": {

                            "layer1": {"weight": None},                              

                        },

                        "metadata": {"epoch": None},                               

                    }



                                                              

                    loaded_state_dict = checkpointer.load(

                        checkpoint_path, state_dict=partial_state_dict

                    )



                                                                       

                    self.assertIn("model", loaded_state_dict)

                    self.assertIn("layer1", loaded_state_dict["model"])

                    self.assertIn("weight", loaded_state_dict["model"]["layer1"])

                    self.assertIn("metadata", loaded_state_dict)

                    self.assertIn("epoch", loaded_state_dict["metadata"])



                                                         

                    self.assertTrue(

                        torch.allclose(

                            loaded_state_dict["model"]["layer1"]["weight"],

                            nested_state_dict["model"]["layer1"]["weight"],

                        )

                    )

                    self.assertEqual(loaded_state_dict["metadata"]["epoch"], 10)



                                                                                   

                    self.assertNotIn("layer2", loaded_state_dict["model"])

                    self.assertNotIn("step", loaded_state_dict["metadata"])



                finally:

                    checkpointer.close()





class TestAsyncCheckpointerSpecific(TestCase):

    



    def setUp(self):

                                                      

        self.temp_dir = tempfile.mkdtemp()



                                         

        self.rank_info = RankInfo(

            global_world_size=1,

            global_rank=0,

        )

        self.writer_config = CheckpointWriterConfig()



                                   

        self.reader = CheckpointReader(

            rank_info=self.rank_info,

        )



                                      

        self.state_dict = {

            "model": torch.nn.Linear(10, 5).state_dict(),

            "optimizer": {"param_groups": [{"lr": 0.01}]},

            "epoch": 5,

            "step": 1000,

        }



    def tearDown(self):

                                          

        shutil.rmtree(self.temp_dir)



    def _create_async_checkpointer(self) -> AsyncCheckpointer:

        

                                                    

                                                                            

        stager_config = CheckpointStagerConfig(

            use_async_staging=True,

            use_pinned_memory=False,                                       

            use_shared_memory=True,

            use_non_blocking_copy=False,                                

        )



                               

        process_config = CheckpointProcessConfig(

            subprocess_init_timeout_secs=30,

            subprocess_shutdown_timeout_secs=60,

        )



                       

        checkpoint_stager = DefaultStager(stager_config)



                                   

        checkpoint_process = CheckpointProcess(

            rank_info=self.rank_info,

            config=process_config,

            subprocess_init_fn=subprocess_init_fn,

            subprocess_init_args=(

                "test-async-checkpointer",

                os.getpid(),

            ),

            checkpoint_writer_init_fn=ckpt_writer_init_fn,

            checkpoint_writer_init_args={

                "config": self.writer_config,

                "rank_info": self.rank_info,

            },

        )



                                         

        checkpoint_process.process_creation_future.result()



        return AsyncCheckpointer(

            checkpoint_stager=checkpoint_stager,

            checkpoint_process=checkpoint_process,

            reader=self.reader,

        )



    def test_async_returns_futures(self):

        

        checkpointer = self._create_async_checkpointer()

        checkpoint_path = os.path.join(self.temp_dir, "checkpoint_futures")



        try:

                                                

            result = checkpointer.save(checkpoint_path, self.state_dict)



                                              

            self.assertIsInstance(result, tuple)

            self.assertEqual(len(result), 2)

            stage_future, write_future = result

            self.assertIsInstance(stage_future, Future)

            self.assertIsInstance(write_future, Future)



                                 

            stage_future.result()

            write_future.result()



        finally:

            checkpointer.close()



    def test_async_sequential_saves_wait(self):

        

        checkpointer = self._create_async_checkpointer()



        try:

                        

            checkpoint_path1 = os.path.join(self.temp_dir, "checkpoint_seq_1")

            stage_future1, write_future1 = checkpointer.save(

                checkpoint_path1, self.state_dict

            )



                                                             

            checkpoint_path2 = os.path.join(self.temp_dir, "checkpoint_seq_2")

            modified_state_dict = self.state_dict.copy()

            modified_state_dict["epoch"] = 10

            stage_future2, write_future2 = checkpointer.save(

                checkpoint_path2, modified_state_dict

            )



                                       

            write_future1.result()

            write_future2.result()



                                                                       

            checkpoint_file1 = os.path.join(

                checkpoint_path1, f"checkpoint_{self.rank_info.global_rank}.pt"

            )

            checkpoint_file2 = os.path.join(

                checkpoint_path2, f"checkpoint_{self.rank_info.global_rank}.pt"

            )



            self.assertTrue(os.path.exists(checkpoint_file1))

            self.assertTrue(os.path.exists(checkpoint_file2))



            loaded1 = torch.load(checkpoint_file1)

            loaded2 = torch.load(checkpoint_file2)



            self.assertEqual(loaded1["epoch"], 5)

            self.assertEqual(loaded2["epoch"], 10)



        finally:

            checkpointer.close()



    def test_async_multiple_saves_ordering(self):

        

        checkpointer = self._create_async_checkpointer()



        try:

                                         

            state_dicts = [

                {"epoch": 1, "model": torch.nn.Linear(5, 3).state_dict()},

                {"epoch": 2, "model": torch.nn.Linear(5, 3).state_dict()},

                {"epoch": 3, "model": torch.nn.Linear(5, 3).state_dict()},

            ]



                                       

            futures = []

            checkpoint_paths = []

            for i, state_dict in enumerate(state_dicts, 1):

                checkpoint_path = os.path.join(self.temp_dir, f"multi_{i}")

                checkpoint_paths.append(checkpoint_path)

                stage_future, write_future = checkpointer.save(

                    checkpoint_path, state_dict

                )

                futures.append((stage_future, write_future))



                                      

            for stage_future, write_future in futures:

                write_future.result()



                                                                   

            for i, checkpoint_path in enumerate(checkpoint_paths, 1):

                checkpoint_file = os.path.join(

                    checkpoint_path, f"checkpoint_{self.rank_info.global_rank}.pt"

                )

                self.assertTrue(os.path.exists(checkpoint_file))



                loaded = torch.load(checkpoint_file)

                self.assertEqual(loaded["epoch"], i)



        finally:

            checkpointer.close()



    def test_async_error_handling(self):

        

                                                                       

        mock_stager = Mock()

        mock_process = Mock()

        mock_reader = Mock()



                                                   

        mock_staging_future = Future()

        mock_staging_future.set_result({"staged": "data"})

        mock_stager.stage.return_value = mock_staging_future



                                              

        mock_write_future = Future()

        mock_write_future.set_exception(RuntimeError("Write failed"))

        mock_process.write.return_value = mock_write_future



        checkpointer = AsyncCheckpointer(

            checkpoint_stager=mock_stager,

            checkpoint_process=mock_process,

            reader=mock_reader,

        )



        try:

                                               

            stage_future, write_future = checkpointer.save("/tmp/test", self.state_dict)



                                                                     

            with self.assertRaises(RuntimeError) as cm:

                write_future.result()



            self.assertIn("Write failed", str(cm.exception))



        finally:

            checkpointer.close()



    def test_async_future_results(self):

        

        checkpointer = self._create_async_checkpointer()

        checkpoint_path = os.path.join(self.temp_dir, "checkpoint_results")



        try:

                             

            stage_future, write_future = checkpointer.save(

                checkpoint_path, self.state_dict

            )



                                                       

            stage_result = stage_future.result()

            write_result = write_future.result()



                                                                                    

                                                                                          

            self.assertIsNone(stage_result)



                                                             

            self.assertIsNone(write_result)



        finally:

            checkpointer.close()





if __name__ == "__main__":

    run_tests()

