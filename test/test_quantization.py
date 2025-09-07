                                    



import logging

from torch.testing._internal.common_utils import run_tests



                                                  

                     

                                  

                              

                                

                    



                      

                                                                  

from quantization.core.test_quantized_op import TestQuantizedOps              

from quantization.core.test_quantized_op import TestQNNPackOps              

from quantization.core.test_quantized_op import TestQuantizedLinear              

from quantization.core.test_quantized_op import TestQuantizedConv              

from quantization.core.test_quantized_op import TestDynamicQuantizedOps              

from quantization.core.test_quantized_op import TestComparatorOps              

from quantization.core.test_quantized_op import TestPadding              

from quantization.core.test_quantized_op import TestQuantizedEmbeddingOps              

                                      

from quantization.core.test_quantized_functional import TestQuantizedFunctionalOps              

from quantization.core.test_workflow_ops import TestFakeQuantizeOps              

from quantization.core.test_workflow_ops import TestFusedObsFakeQuant              

                     

from quantization.core.test_quantized_tensor import TestQuantizedTensor              

            

from quantization.core.test_workflow_module import TestFakeQuantize              

from quantization.core.test_workflow_module import TestObserver              

from quantization.core.test_quantized_module import TestStaticQuantizedModule              

from quantization.core.test_quantized_module import TestDynamicQuantizedModule              

from quantization.core.test_quantized_module import TestReferenceQuantizedModule              

from quantization.core.test_workflow_module import TestRecordHistogramObserver              

from quantization.core.test_workflow_module import TestHistogramObserver              

from quantization.core.test_workflow_module import TestDistributed              

from quantization.core.test_workflow_module import TestFusedObsFakeQuantModule              

from quantization.core.test_backend_config import TestBackendConfig              

from quantization.core.test_utils import TestUtils              



                                                                                             

                   



                                          

from quantization.eager.test_quantize_eager_ptq import TestQuantizeEagerPTQStatic              

from quantization.eager.test_quantize_eager_ptq import TestQuantizeEagerPTQDynamic              

from quantization.eager.test_quantize_eager_ptq import TestQuantizeEagerOps              

                                           

from quantization.eager.test_quantize_eager_qat import TestQuantizeEagerQAT              

from quantization.eager.test_quantize_eager_qat import TestQuantizeEagerQATNumerics              

                             

from quantization.eager.test_fuse_eager import TestFuseEager              

                                                             

from quantization.eager.test_model_numerics import TestModelNumericsEager              

                           

from quantization.eager.test_numeric_suite_eager import TestNumericSuiteEager              

                                     

from quantization.eager.test_equalize_eager import TestEqualizeEager              

from quantization.eager.test_bias_correction_eager import TestBiasCorrectionEager              





log = logging.getLogger(__name__)

                                                                                                                

                        

try:

    from quantization.fx.test_quantize_fx import TestFuseFx              

    from quantization.fx.test_quantize_fx import TestQuantizeFx              

    from quantization.fx.test_quantize_fx import TestQuantizeFxOps              

    from quantization.fx.test_quantize_fx import TestQuantizeFxModels              

    from quantization.fx.test_subgraph_rewriter import TestSubgraphRewriter              

except ImportError as e:

                                                                             

                                                                             

    log.warning(e)



                               

try:

                                        

    from quantization.pt2e.test_graph_utils import TestGraphUtils              

    from quantization.pt2e.test_duplicate_dq import TestDuplicateDQPass              

    from quantization.pt2e.test_metadata_porting import TestMetaDataPorting              

    from quantization.pt2e.test_numeric_debugger import TestNumericDebugger              

    from quantization.pt2e.test_quantize_pt2e import TestQuantizePT2E              

    from quantization.pt2e.test_quantize_pt2e import TestQuantizePT2EAffineQuantization              

    from quantization.pt2e.test_representation import TestPT2ERepresentation              

    from quantization.pt2e.test_xnnpack_quantizer import TestXNNPACKQuantizer              

    from quantization.pt2e.test_xnnpack_quantizer import TestXNNPACKQuantizerModels              

    from quantization.pt2e.test_x86inductor_quantizer import TestQuantizePT2EX86Inductor              

                                                                   

    from quantization.pt2e.test_quantize_pt2e_qat import TestQuantizePT2EQAT_ConvBn1d              

    from quantization.pt2e.test_quantize_pt2e_qat import TestQuantizePT2EQAT_ConvBn2d              

    from quantization.pt2e.test_quantize_pt2e_qat import TestQuantizePT2EQATModels              

except ImportError as e:

                                                                              

                                                                               

    log.warning(e)



try:

    from quantization.fx.test_numeric_suite_fx import TestFXGraphMatcher              

    from quantization.fx.test_numeric_suite_fx import TestFXGraphMatcherModels              

    from quantization.fx.test_numeric_suite_fx import TestFXNumericSuiteCoreAPIs              

    from quantization.fx.test_numeric_suite_fx import TestFXNumericSuiteNShadows              

    from quantization.fx.test_numeric_suite_fx import TestFXNumericSuiteCoreAPIsModels              

except ImportError as e:

    log.warning(e)



                              

try:

    from quantization.fx.test_model_report_fx import TestFxModelReportDetector              

    from quantization.fx.test_model_report_fx import TestFxModelReportObserver                  

    from quantization.fx.test_model_report_fx import TestFxModelReportDetectDynamicStatic              

    from quantization.fx.test_model_report_fx import TestFxModelReportClass              

    from quantization.fx.test_model_report_fx import TestFxDetectInputWeightEqualization              

    from quantization.fx.test_model_report_fx import TestFxDetectOutliers              

    from quantization.fx.test_model_report_fx import TestFxModelReportVisualizer              

except ImportError as e:

    log.warning(e)



                          

try:

    from quantization.fx.test_equalize_fx import TestEqualizeFx              

except ImportError as e:

    log.warning(e)



                                                                           

try:

    from quantization.bc.test_backward_compatibility import TestSerialization              

except ImportError as e:

    log.warning(e)



                             

from quantization.jit.test_quantize_jit import TestQuantizeJit              

from quantization.jit.test_quantize_jit import TestQuantizeJitPasses              

from quantization.jit.test_quantize_jit import TestQuantizeJitOps              

from quantization.jit.test_quantize_jit import TestQuantizeDynamicJitPasses              

from quantization.jit.test_quantize_jit import TestQuantizeDynamicJitOps              

                                     

from quantization.jit.test_fusion_passes import TestFusionPasses              

from quantization.jit.test_deprecated_jit_quant import TestDeprecatedJitQuantized              



                    

from quantization.ao_migration.test_quantization import TestAOMigrationQuantization              

from quantization.ao_migration.test_ao_migration import TestAOMigrationNNQuantized              

from quantization.ao_migration.test_ao_migration import TestAOMigrationNNIntrinsic              

try:

    from quantization.ao_migration.test_quantization_fx import TestAOMigrationQuantizationFx              

except ImportError as e:

    log.warning(e)



                            

try:

    from quantization.core.experimental.test_bits import TestBitsCPU              

except ImportError as e:

    log.warning(e)

try:

    from quantization.core.experimental.test_bits import TestBitsCUDA              

except ImportError as e:

    log.warning(e)

try:

    from quantization.core.experimental.test_floatx import TestFloat8DtypeCPU              

except ImportError as e:

    log.warning(e)

try:

    from quantization.core.experimental.test_floatx import TestFloat8DtypeCUDA              

except ImportError as e:

    log.warning(e)

try:

    from quantization.core.experimental.test_floatx import TestFloat8DtypeCPUOnlyCPU              

except ImportError as e:

    log.warning(e)



if __name__ == '__main__':

    run_tests()

