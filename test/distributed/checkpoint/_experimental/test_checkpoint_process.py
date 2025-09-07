                                                 





import os

import tempfile

import time

from concurrent.futures import Future

from typing import Any



import torch

from torch.distributed.checkpoint._experimental.checkpoint_process import (

    CheckpointProcess,

    CheckpointProcessConfig,

    RequestType,

    WorkerRequest,

    WorkerResponse,

)

from torch.distributed.checkpoint._experimental.checkpoint_writer import (

    CheckpointWriter,

    CheckpointWriterConfig,

)

from torch.distributed.checkpoint._experimental.types import RankInfo

from torch.testing._internal.common_utils import run_tests, TestCase





def subprocess_init_fn(name: str, parent_pid: int) -> None:

    

    assert name == "test-checkpointer", f"Unexpected subprocess name: {name}"

    assert os.getpid() != parent_pid, "This was supposed to run in a different process"

    assert os.getppid() == parent_pid, (

        "This was supposed to run as a child to main process"

    )





def failing_subprocess_init_fn(name: str, parent_pid: int) -> None:

    

                                                              

    _ = name

    _ = parent_pid

    raise RuntimeError("Subprocess initialization failed")





def timedout_subprocess_init_fn(**kwargs: Any) -> None:

                                                              

    _ = kwargs

    time.sleep(3)                                  





def ckpt_writer_init_fn(**kwargs: Any) -> CheckpointWriter:

    

    return CheckpointWriter(

        config=kwargs.get("config"),

        rank_info=kwargs.get("rank_info"),

    )





def failing_ckpt_writer_init_fn(**kwargs: Any) -> CheckpointWriter:

    

                                                              

    _ = kwargs

    raise RuntimeError("CheckpointWriter initialization failed")





def shared_tensor_verifier_init_fn(**kwargs: Any) -> CheckpointWriter:

    



    class SharedTensorVerifier(CheckpointWriter):

        def __init__(self, config=None, rank_info=None, **init_kwargs):

                                                                 

            _ = init_kwargs

            super().__init__(

                config=config or CheckpointWriterConfig(),

                rank_info=rank_info,

                barrier=None,

                commit_hook=None,

            )



        def write(self, state_dict, path, **__):

                                                                      

            _ = path



                                                                           

            if "shared_tensor" in state_dict:

                shared_tensor = state_dict["shared_tensor"]

                                                                                                

                assert shared_tensor.is_shared(), (

                    "Shared tensor should be in shared memory in subprocess"

                )



                shared_tensor[0] = 42.0



            if "regular_tensor" in state_dict:

                                                                                                             

                assert state_dict["regular_tensor"].is_shared(), (

                    "Regular tensor should also be in shared memory in subprocess"

                )



            return None



    verifier = SharedTensorVerifier(

        config=kwargs.get("config"),

        rank_info=kwargs.get("rank_info"),

    )

    return verifier





class TestRequestTypes(TestCase):

    



    def test_request_type_enum(self) -> None:

        

        self.assertEqual(RequestType.PING.value, "ping")

        self.assertEqual(RequestType.WRITE_CHECKPOINT.value, "write_checkpoint")

        self.assertEqual(RequestType.TERMINATE_PROCESS.value, "exit")



    def test_worker_request(self) -> None:

        

        request = WorkerRequest(request_type=RequestType.PING, payload={"test": "data"})

        self.assertEqual(request.request_type, RequestType.PING)

        self.assertEqual(request.payload["test"], "data")



    def test_worker_response(self) -> None:

        

        response = WorkerResponse(

            request_type=RequestType.PING,

            success=True,

            error_msg=None,

            payload={"result": "success"},

        )

        self.assertEqual(response.request_type, RequestType.PING)

        self.assertTrue(response.success)

        self.assertIsNone(response.error_msg)

        self.assertEqual(response.payload["result"], "success")





class TestCheckpointProcessConfig(TestCase):

    



    def test_default_options(self) -> None:

        

        options = CheckpointProcessConfig()

                             

        self.assertEqual(options.subprocess_init_timeout_secs, 30)

        self.assertEqual(options.subprocess_shutdown_timeout_secs, 60)



    def test_custom_options(self) -> None:

        

        options = CheckpointProcessConfig(

            subprocess_init_timeout_secs=10, subprocess_shutdown_timeout_secs=30

        )

        self.assertEqual(options.subprocess_init_timeout_secs, 10)

        self.assertEqual(options.subprocess_shutdown_timeout_secs, 30)





class TestCheckpointProcess(TestCase):

    def setUp(self) -> None:

        

        self.rank_info = RankInfo(

            global_world_size=1,

            global_rank=0,

        )

        self.writer_config = CheckpointWriterConfig()

        self.test_state_dict = {

            "model": torch.nn.Linear(10, 5).state_dict(),

            "optimizer": {"param_groups": [{"lr": 0.01}]},

            "epoch": 5,

            "step": 1000,

        }



    def _create_checkpoint_process(

        self,

        subprocess_init_fn_override=None,

        subprocess_init_args_override=None,

        writer_init_fn_override=None,

        subprocess_init_timeout_secs=30,

    ):

        

        config = CheckpointProcessConfig(

            subprocess_init_timeout_secs=subprocess_init_timeout_secs,

        )



        return CheckpointProcess(

            rank_info=self.rank_info,

            config=config,

            subprocess_init_fn=subprocess_init_fn_override or subprocess_init_fn,

            subprocess_init_args=subprocess_init_args_override

            or (

                "test-checkpointer",

                os.getpid(),

            ),

            checkpoint_writer_init_fn=writer_init_fn_override or ckpt_writer_init_fn,

            checkpoint_writer_init_args={

                "config": self.writer_config,

                "rank_info": self.rank_info,

            },

        )



    def test_checkpoint_process_initialization(self) -> None:

        

        checkpoint_process = self._create_checkpoint_process()



                                                          

        checkpoint_process.process_creation_future.result()



                                 

        self.assertTrue(checkpoint_process.process.processes[0].is_alive())



        checkpoint_process.close()



                                      

        self.assertFalse(checkpoint_process.process.processes[0].is_alive())



    def test_checkpoint_write_sync_state_dict(self) -> None:

        

        checkpoint_process = self._create_checkpoint_process()



                                 

        checkpoint_process.process_creation_future.result()



                                                         

        with tempfile.TemporaryDirectory() as temp_dir:

            checkpoint_path = os.path.join(temp_dir, "test_checkpoint")



                              

            future = checkpoint_process.write(self.test_state_dict, checkpoint_path)



                                       

            self.assertIsInstance(future, Future)



                                 

            future.result()



                                                

            expected_file = os.path.join(

                checkpoint_path, f"checkpoint_{self.rank_info.global_rank}.pt"

            )

            self.assertTrue(os.path.exists(expected_file))



                                       

            loaded_state_dict = torch.load(expected_file)

            self.assertIn("model", loaded_state_dict)

            self.assertIn("optimizer", loaded_state_dict)

            self.assertEqual(loaded_state_dict["epoch"], 5)

            self.assertEqual(loaded_state_dict["step"], 1000)



        checkpoint_process.close()



    def test_checkpoint_write_future_state_dict(self) -> None:

        

        checkpoint_process = self._create_checkpoint_process()



                                 

        checkpoint_process.process_creation_future.result()



                                                         

        from concurrent.futures import ThreadPoolExecutor



        executor = ThreadPoolExecutor(max_workers=1)



        def get_state_dict():

            time.sleep(0.1)                                 

            return self.test_state_dict



        future_state_dict = executor.submit(get_state_dict)



                                                         

        with tempfile.TemporaryDirectory() as temp_dir:

            checkpoint_path = os.path.join(temp_dir, "test_checkpoint")



                                                     

            write_future = checkpoint_process.write(future_state_dict, checkpoint_path)



                                 

            write_future.result()



                                                

            expected_file = os.path.join(

                checkpoint_path, f"checkpoint_{self.rank_info.global_rank}.pt"

            )

            self.assertTrue(os.path.exists(expected_file))



        executor.shutdown(wait=True)

        checkpoint_process.close()



    def test_checkpoint_write_with_kwargs(self) -> None:

        

        checkpoint_process = self._create_checkpoint_process()



                                 

        checkpoint_process.process_creation_future.result()



        with tempfile.TemporaryDirectory() as temp_dir:

            checkpoint_path = os.path.join(temp_dir, "test_checkpoint")



                                          

            future = checkpoint_process.write(

                self.test_state_dict,

                checkpoint_path,

                custom_arg="test_value",

                another_arg=42,

            )



                                 

            future.result()



                                           

            expected_file = os.path.join(

                checkpoint_path, f"checkpoint_{self.rank_info.global_rank}.pt"

            )

            self.assertTrue(os.path.exists(expected_file))



        checkpoint_process.close()



    def test_subprocess_initialization_timeout(self) -> None:

        



                                                                                           

        checkpoint_process = self._create_checkpoint_process(

            subprocess_init_fn_override=timedout_subprocess_init_fn,

            subprocess_init_timeout_secs=1,

        )



                             

        with self.assertRaises(TimeoutError) as cm:

            checkpoint_process.process_creation_future.result()



        self.assertIn("Timed out", str(cm.exception))



    def test_subprocess_initialization_failure(self) -> None:

        

        checkpoint_process = self._create_checkpoint_process(

            subprocess_init_fn_override=failing_subprocess_init_fn

        )



                                                  

                                                                    

        with self.assertRaises(RuntimeError):

            checkpoint_process.process_creation_future.result()



    def test_graceful_termination(self) -> None:

        

        checkpoint_process = self._create_checkpoint_process()



        checkpoint_process.process_creation_future.result()

        self.assertTrue(checkpoint_process.process.processes[0].is_alive())

        checkpoint_process.close()

        self.assertFalse(checkpoint_process.process.processes[0].is_alive())



    def test_forced_termination(self) -> None:

        

        checkpoint_process = self._create_checkpoint_process()



                                 

        checkpoint_process.process_creation_future.result()



                                                  

        def mock_join(timeout=None):

                                                                            

            _ = timeout

            return False                    



        checkpoint_process.process.join = mock_join



                                                

        checkpoint_process.close()



                                                     

                                                            



    def test_communication_error_handling(self):

        

        checkpoint_process = self._create_checkpoint_process()



                                 

        checkpoint_process.process_creation_future.result()



                                                          

        checkpoint_process._parent_end.close()



                                                   

        with self.assertRaises(RuntimeError) as cm:

            future = checkpoint_process.write(self.test_state_dict, "/tmp/test")

            future.result()



        self.assertIn("Child process terminated unexpectedly", str(cm.exception))



    def test_shared_memory_tensor_ipc(self):

        



        checkpoint_process = self._create_checkpoint_process(

            writer_init_fn_override=shared_tensor_verifier_init_fn,

        )



        checkpoint_process.process_creation_future.result()



                                                      

        shared_tensor = torch.randn(100, 100)

        shared_tensor.share_memory_()



        shared_tensor_data_ptr = shared_tensor.data_ptr()



        regular_tensor = torch.randn(50, 50)

                                                                  



                                             

        self.assertTrue(

            shared_tensor.is_shared(), "Shared tensor should be in shared memory"

        )

        self.assertFalse(

            regular_tensor.is_shared(), "Regular tensor should not be in shared memory"

        )



                                                   

        test_state_dict = {

            "shared_tensor": shared_tensor,

            "regular_tensor": regular_tensor,

        }



                                                              

                                                        

                                                                 

                                                                  

        future = checkpoint_process.write(test_state_dict, "")



        try:

            result = (

                future.result()

            )                                                                  

            self.assertIsNone(result)                                                

        except Exception as e:

            self.fail(f"Subprocess assertions failed: {e}")



                                                             

        self.assertEqual(

            shared_tensor_data_ptr,

            shared_tensor.data_ptr(),

            "Shared tensor should still be in same shared memory",

        )

        self.assertTrue(

            shared_tensor.is_shared(), "Shared tensor should still be in shared memory"

        )



                                                                                                 

                                                                             



        self.assertAlmostEqual(

            shared_tensor[0][0],

            42.0,

            places=6,

            msg=f"Expected subprocess signature 42.0, got {shared_tensor[0]}. "

            f"Shared memory not working - subprocess modifications not visible!",

        )



        checkpoint_process.close()





if __name__ == "__main__":

    run_tests()

