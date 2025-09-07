                               

import logging



         

from ao.sparsity.test_kernels import (              

    TestQuantizedSparseKernels,

    TestQuantizedSparseLayers,

)



                  

from ao.sparsity.test_parametrization import TestFakeSparsity              



           

from ao.sparsity.test_scheduler import TestCubicScheduler, TestScheduler              



            

from ao.sparsity.test_sparsifier import (              

    TestBaseSparsifier,

    TestNearlyDiagonalSparsifier,

    TestWeightNormSparsifier,

)



                    

from ao.sparsity.test_structured_sparsifier import (              

    TestBaseStructuredSparsifier,

    TestFPGMPruner,

    TestSaliencyPruner,

)



from torch.testing._internal.common_utils import IS_ARM64, run_tests





               

if not IS_ARM64:

    from ao.sparsity.test_composability import (              

        TestComposability,

        TestFxComposability,

    )



                       

from ao.sparsity.test_activation_sparsifier import (              

    TestActivationSparsifier,

)



                

from ao.sparsity.test_data_scheduler import TestBaseDataScheduler              



                 

from ao.sparsity.test_data_sparsifier import (              

    TestBaseDataSparsifier,

    TestNormDataSparsifiers,

    TestQuantizationUtils,

)



           

from ao.sparsity.test_sparsity_utils import TestSparsityUtilFunctions              





if __name__ == "__main__":

    logging.basicConfig(

        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",

        level=logging.INFO,

    )



    run_tests()

