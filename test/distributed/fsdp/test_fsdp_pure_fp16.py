                                   



import sys



import torch

import torch.distributed.fsdp._traversal_utils as traversal_utils

from torch import distributed as dist

from torch.distributed.fsdp import (

    CPUOffload,

    FullyShardedDataParallel as FSDP,

    MixedPrecision,

)

from torch.testing._internal.common_device_type import instantiate_device_type_tests

from torch.testing._internal.common_distributed import skip_if_lt_x_gpu

from torch.testing._internal.common_fsdp import (

    DEVICEInitMode,

    FSDPInitMode,

    FSDPTest,

    get_devtype,

    NestedWrappedModule,

)

from torch.testing._internal.common_utils import run_tests, TEST_WITH_DEV_DBG_ASAN





device_type = torch.device(get_devtype())



if not dist.is_available():

    print("Distributed not available, skipping tests", file=sys.stderr)

    sys.exit(0)



if TEST_WITH_DEV_DBG_ASAN:

    print(

        "Skip dev-asan as torch + multiprocessing spawn have known issues",

        file=sys.stderr,

    )

    sys.exit(0)





class TestPureFP16(FSDPTest):

    @skip_if_lt_x_gpu(2)

    def test_pure_fp16_training(self):

        

        self.run_subtests(

            {

                "cpu_offload": [

                    CPUOffload(offload_params=True),

                    CPUOffload(offload_params=False),

                ]

            },

            self._test_pure_fp16_training,

        )



    def _test_pure_fp16_training(self, cpu_offload: CPUOffload):

        self._test_fsdp_parity(

            NestedWrappedModule,

            FSDPInitMode.RECURSIVE,

            device_init_mode=DEVICEInitMode.DEVICE_BEFORE,

                                                                      

            num_iters=1,

            cpu_offload=cpu_offload,

            use_pure_fp16=True,

        )



    @skip_if_lt_x_gpu(2)

    def test_fp16_dtypes(self):

        

        self.run_subtests(

            {

                "to_half_before_fsdp_init": [False, True],

                "use_orig_params": [False, True],

                "mixed_precision": [

                    MixedPrecision(),

                    MixedPrecision(

                        param_dtype=torch.float16,

                        reduce_dtype=torch.float32,

                    ),

                    MixedPrecision(

                        param_dtype=torch.float32,

                    ),

                ],

            },

            self._test_fp16_dtypes,

        )



    def _test_fp16_dtypes(

        self,

        to_half_before_fsdp_init: bool,

        use_orig_params: bool,

        mixed_precision: MixedPrecision,

    ):

        model = NestedWrappedModule.init(

            self.process_group,

            FSDPInitMode.NO_FSDP,

            DEVICEInitMode.DEVICE_NEVER,

            {

                "device_id": device_type,

            },

        )

        fsdp_kwargs = {

            "use_orig_params": use_orig_params,

            "device_id": device_type,

            "mixed_precision": mixed_precision,

        }

        if to_half_before_fsdp_init:

            model = model.half()

        fsdp_model = FSDP(model, **fsdp_kwargs)

        if not to_half_before_fsdp_init:

            fsdp_model = fsdp_model.half()

        for param in fsdp_model.parameters():

            self.assertEqual(param.dtype, torch.float16)

        inp = tuple(

            t.half() if torch.is_tensor(t) else t

            for t in fsdp_model.module.get_input(self.device_type)

        )

        out = fsdp_model(*inp)

        out.sum().backward()



                                       

        for handle in traversal_utils._get_fsdp_handles(fsdp_model):

            self.assertEqual(handle.flat_param.dtype, torch.float16)

            self.assertEqual(handle.flat_param.grad.dtype, torch.float16)

            self.assertEqual(handle._orig_param_dtype, torch.float16)

                                                                          

                                                             

            if mixed_precision.param_dtype is not None:

                self.assertEqual(

                    handle._fwd_bwd_param_dtype, mixed_precision.param_dtype

                )

            else:

                self.assertEqual(handle._fwd_bwd_param_dtype, torch.float16)

            if mixed_precision.reduce_dtype is not None:

                self.assertEqual(handle._reduce_dtype, mixed_precision.reduce_dtype)

            elif (

                mixed_precision.reduce_dtype is None

                and mixed_precision.param_dtype is not None

            ):

                                                                       

                self.assertEqual(handle._reduce_dtype, mixed_precision.param_dtype)

            else:

                self.assertEqual(handle._reduce_dtype, torch.float16)



                                         

        for param in fsdp_model.parameters():

            self.assertEqual(param.dtype, torch.float16)

            if param.grad is not None:

                self.assertEqual(param.grad.dtype, torch.float16)





devices = ("cuda", "hpu", "xpu")

instantiate_device_type_tests(TestPureFP16, globals(), only_for=devices)

if __name__ == "__main__":

    run_tests()

