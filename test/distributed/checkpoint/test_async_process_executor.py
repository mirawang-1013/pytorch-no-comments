                                                 



import sys

from unittest.mock import patch



import torch

from torch import distributed as dist

from torch.distributed.checkpoint._async_process_executor import (

    _ProcessBasedAsyncCheckpointExecutor,

)

from torch.distributed.checkpoint.storage import StorageWriter

from torch.distributed.elastic.utils.distributed import get_free_port

from torch.testing._internal.common_utils import run_tests, TEST_WITH_DEV_DBG_ASAN

from torch.testing._internal.distributed._tensor.common_dtensor import (

    DTensorTestBase,

    with_comms,

)





if TEST_WITH_DEV_DBG_ASAN:

    print(

        "Skip dev-asan as torch + multiprocessing spawn have known issues",

        file=sys.stderr,

    )

    sys.exit(0)





class TestStorageWriter(StorageWriter):

    



    def __init__(

        self,

        behavior="success",

    ):

        

        self.behavior = behavior

        self.call_count = 0



    def _should_fail(self):

        

        self.call_count += 1



        if self.behavior == "success":

            return False

        elif self.behavior == "fail_once":

            return self.call_count == 1



        return False



                                                           

    def reset(self, checkpoint_id=None):

        



    def set_up_storage_writer(self, is_coordinator):

        



    def prepare_local_plan(self, plan):

        

        return plan



    def prepare_global_plan(self, plans):

        

        return plans



    def write_data(self, plan, planner):

        

        from torch.futures import Future



                                                 

        if self._should_fail():

            raise RuntimeError(

                f"TestStorageWriter: {self.behavior} policy triggered failure on call {self.call_count}"

            )



                                                                           

        future = Future()

        result = [{"success": True, "bytes_written": 100}]

        future.set_result(result)

        return future



    def finish(self, metadata, results):

        

        return None



    def storage_meta(self):

        

        return None



    @classmethod

    def validate_checkpoint_id(cls, checkpoint_id):

        

        return True





class TestAsyncProcessExecutor(DTensorTestBase):

    



    @with_comms

    def test_checkpoint_save_failure_continues_serving(self) -> None:

        



        test_state_dict = {

            "model": {"weight": torch.randn(4, 4), "bias": torch.randn(4)},

            "optimizer": {"param_groups": [{"lr": 0.01}]},

            "epoch": 5,

        }



                                                                     

        with patch(

            "torch.distributed.checkpoint._async_process_executor.get_free_port",

            return_value=-1,

        ):

            with self.assertRaises(ValueError) as _:

                proc_executor = _ProcessBasedAsyncCheckpointExecutor()

                fut = proc_executor.execute_save(

                    staging_future_or_state_dict=test_state_dict,

                )

                fut.result()



                                                     

        with patch(

            "torch.distributed.checkpoint._async_process_executor.get_free_port",

            return_value=get_free_port(),

        ) as mock_get_free_port:

            proc_executor = _ProcessBasedAsyncCheckpointExecutor()

            fut = proc_executor.execute_save(

                staging_future_or_state_dict=test_state_dict,

                storage_writer=TestStorageWriter(behavior="fail_once"),

            )

            self.assertIn("fail_once policy triggered failure", str(fut.exception()))

                                                             

            if dist.get_rank() == 0:

                mock_get_free_port.assert_called_once()



                                                                                               

        with patch(

            "torch.distributed.checkpoint._async_process_executor.get_free_port",

        ) as mock_get_free_port:

            proc_executor = _ProcessBasedAsyncCheckpointExecutor()

            fut = proc_executor.execute_save(

                staging_future_or_state_dict=test_state_dict,

                storage_writer=TestStorageWriter(behavior="success"),

            )

            result = fut.result()

                                           

            mock_get_free_port.assert_not_called()

                                    

            self.assertIsNotNone(result)





if __name__ == "__main__":

    run_tests()

