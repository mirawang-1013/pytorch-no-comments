                          



import os

import sys

import unittest



from torch.testing._internal.common_distributed import MultiProcessTestCase

from torch.testing._internal.common_utils import (

    find_free_port,

    IS_SANDCASTLE,

    TEST_WITH_DEV_DBG_ASAN,

)

from torch.testing._internal.distributed.ddp_under_dist_autograd_test import (

    CudaDdpComparisonTest,

    DdpComparisonTest,

    DdpUnderDistAutogradTest,

)

from torch.testing._internal.distributed.nn.api.remote_module_test import (

    CudaRemoteModuleTest,

    RemoteModuleTest,

    ThreeWorkersRemoteModuleTest,

)

from torch.testing._internal.distributed.rpc.dist_autograd_test import (

    CudaDistAutogradTest,

    DistAutogradTest,

    FaultyAgentDistAutogradTest,

    TensorPipeAgentDistAutogradTest,

    TensorPipeCudaDistAutogradTest,

)

from torch.testing._internal.distributed.rpc.dist_optimizer_test import (

    DistOptimizerTest,

)

from torch.testing._internal.distributed.rpc.examples.parameter_server_test import (

    ParameterServerTest,

)

from torch.testing._internal.distributed.rpc.examples.reinforcement_learning_rpc_test import (

    ReinforcementLearningRpcTest,

)

from torch.testing._internal.distributed.rpc.faulty_agent_rpc_test import (

    FaultyAgentRpcTest,

)

from torch.testing._internal.distributed.rpc.jit.dist_autograd_test import (

    JitDistAutogradTest,

)

from torch.testing._internal.distributed.rpc.jit.rpc_test import JitRpcTest

from torch.testing._internal.distributed.rpc.jit.rpc_test_faulty import (

    JitFaultyAgentRpcTest,

)

from torch.testing._internal.distributed.rpc.rpc_agent_test_fixture import (

    RpcAgentTestFixture,

)

from torch.testing._internal.distributed.rpc.rpc_test import (

    CudaRpcTest,

    RpcTest,

    TensorPipeAgentCudaRpcTest,

    TensorPipeAgentRpcTest,

)





def _check_and_set_tcp_init():

                                                                

                                                                        

                      

    use_tcp_init = os.environ.get("RPC_INIT_WITH_TCP", None)

    if use_tcp_init == "1":

        os.environ["MASTER_ADDR"] = "127.0.0.1"

        os.environ["MASTER_PORT"] = str(find_free_port())





def _check_and_unset_tcp_init():

    use_tcp_init = os.environ.get("RPC_INIT_WITH_TCP", None)

    if use_tcp_init == "1":

        del os.environ["MASTER_ADDR"]

        del os.environ["MASTER_PORT"]





                                                                            

                                                                         

                                                     

                                                                               

                                                                                

                                                             

                                                           

                                                                               

                                                           





@unittest.skipIf(

    TEST_WITH_DEV_DBG_ASAN,

    "Skip ASAN as torch + multiprocessing spawn have known issues",

)

class SpawnHelper(MultiProcessTestCase):

    def setUp(self):

        super().setUp()

        _check_and_set_tcp_init()

        self._spawn_processes()



    def tearDown(self):

        _check_and_unset_tcp_init()

        super().tearDown()





                                                                             

                                                                             

                                                                        

                                                                               

                                                             

GENERIC_TESTS = [

    RpcTest,

    ParameterServerTest,

    DistAutogradTest,

    DistOptimizerTest,

    JitRpcTest,

    JitDistAutogradTest,

    RemoteModuleTest,

    ThreeWorkersRemoteModuleTest,

    DdpUnderDistAutogradTest,

    DdpComparisonTest,

    ReinforcementLearningRpcTest,

]

GENERIC_CUDA_TESTS = [

    CudaRpcTest,

    CudaDistAutogradTest,

    CudaRemoteModuleTest,

    CudaDdpComparisonTest,

]





                                                                              

                                                                              

                                  

TENSORPIPE_TESTS = [

    TensorPipeAgentRpcTest,

    TensorPipeAgentDistAutogradTest,

]

TENSORPIPE_CUDA_TESTS = [

    TensorPipeAgentCudaRpcTest,

    TensorPipeCudaDistAutogradTest,

]





                                                                               

                                                                                

                                                                             

                                                                              

                           

FAULTY_AGENT_TESTS = [

    FaultyAgentRpcTest,

    FaultyAgentDistAutogradTest,

    JitFaultyAgentRpcTest,

]





def generate_tests(

    prefix: str,

    mixin: type[RpcAgentTestFixture],

    tests: list[type[RpcAgentTestFixture]],

    module_name: str,

) -> dict[str, type[RpcAgentTestFixture]]:

    

    ret: dict[str, type[RpcAgentTestFixture]] = {}

    for test_class in tests:

        if IS_SANDCASTLE and TEST_WITH_DEV_DBG_ASAN:

            print(

                f"Skipping test {test_class} on sandcastle for the following reason: "

                "Skip dev-asan as torch + multiprocessing spawn have known issues",

                file=sys.stderr,

            )

            continue



        name = f"{prefix}{test_class.__name__}"

        class_ = type(name, (test_class, mixin, SpawnHelper), {})

        class_.__module__ = module_name

        ret[name] = class_

    return ret

