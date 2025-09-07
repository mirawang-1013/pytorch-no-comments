                                

from torch._inductor.template_heuristics.base import TemplateConfigHeuristics

from torch._inductor.template_heuristics.registry import (

    _TEMPLATE_HEURISTIC_REGISTRY,

    clear_registry,

    get_template_heuristic,

    register_template_heuristic,

)

from torch._inductor.test_case import run_tests, TestCase





class TestTemplateHeuristicsRegistry(TestCase):

    def setUp(self):

        super().setUp()

                                      

        self.original_registry = _TEMPLATE_HEURISTIC_REGISTRY.copy()

        clear_registry()                                                           



    def tearDown(self):

                                   

        clear_registry()

        _TEMPLATE_HEURISTIC_REGISTRY.update(self.original_registry)

        super().tearDown()



    def test_register_class(self):

        

                                               

        clear_registry()



        @register_template_heuristic("test_mm", "cuda")

        class TestHeuristic(TemplateConfigHeuristics):

            pass



                             

        key = ("test_mm", "cuda", None)

        self.assertIn(key, _TEMPLATE_HEURISTIC_REGISTRY)

        self.assertEqual(_TEMPLATE_HEURISTIC_REGISTRY[key], TestHeuristic)



    def test_assertion_existing_class(self):

        @register_template_heuristic("triton::mm", "cuda")

        class _CrossOpHeuristic(TemplateConfigHeuristics):

            



        """Test that registered class can be retrieved."""

                                                                                      

                                                                    

        heuristic = get_template_heuristic("triton::mm", "cuda", "bmm")

        self.assertIsInstance(heuristic, _CrossOpHeuristic)



    def test_hierarchy_lookup(self):

        



        @register_template_heuristic("triton::mm", "cuda", op_name="scaled_mm")

        class _MostSpecificHeuristic(TemplateConfigHeuristics):

            



        @register_template_heuristic("triton::mm", None, op_name="scaled_mm")

        class _CrossDeviceHeuristic(TemplateConfigHeuristics):

            



        @register_template_heuristic("triton::mm", "cuda")

        class _CrossOpHeuristic(TemplateConfigHeuristics):

            



        @register_template_heuristic("triton::mm", None)

        class _MostGeneralHeuristic(TemplateConfigHeuristics):

            



                                                            

                                                                             

                                                                                         

                                                                                

                                                                  



                                                        

        heuristic = get_template_heuristic("triton::mm", "cuda", "scaled_mm")

        self.assertIsInstance(heuristic, _MostSpecificHeuristic)



                                                                     

        heuristic = get_template_heuristic("triton::mm", "xpu", "scaled_mm")

        self.assertIsInstance(heuristic, _CrossDeviceHeuristic)



                                                                 

        heuristic = get_template_heuristic("triton::mm", "cuda", "bmm")

        self.assertIsInstance(heuristic, _CrossOpHeuristic)



                                                                   

        heuristic = get_template_heuristic("triton::mm", "xpu", "bmm")

        self.assertIsInstance(heuristic, _MostGeneralHeuristic)



    def test_partial_hierarchy_scenarios(self):

        



                                                                 

        @register_template_heuristic("triton::tma", None, op_name="scaled_tma")

        class _TestCrossDeviceHeuristic(TemplateConfigHeuristics):

            pass



        @register_template_heuristic("triton::tma", None)

        class _TestGeneralHeuristic(TemplateConfigHeuristics):

            pass



                                                                       

        heuristic = get_template_heuristic("triton::tma", "cuda", "scaled_tma")

        self.assertIsInstance(heuristic, _TestCrossDeviceHeuristic)



                                                     

        heuristic = get_template_heuristic("triton::tma", "cuda", "scaled_mm")

        self.assertIsInstance(heuristic, _TestGeneralHeuristic)



                                                 

        @register_template_heuristic("triton::bmm", "cuda")

        class _TestDeviceSpecificHeuristic(TemplateConfigHeuristics):

            pass



                                             

        heuristic = get_template_heuristic("triton::bmm", "cuda", "any_op")

        self.assertIsInstance(heuristic, _TestDeviceSpecificHeuristic)



                                                                                              

        heuristic = get_template_heuristic("triton::bmm", "xpu", "any_op")

        self.assertIsInstance(heuristic, TemplateConfigHeuristics)

                                                              

        self.assertNotIsInstance(heuristic, _TestDeviceSpecificHeuristic)



                                              

        @register_template_heuristic("triton::mm", None)

        class _TestMostGeneralHeuristic(TemplateConfigHeuristics):

            pass



                                                           

        heuristic = get_template_heuristic("triton::mm", "cuda", "scaled_addmm")

        self.assertIsInstance(heuristic, _TestMostGeneralHeuristic)



        heuristic = get_template_heuristic("triton::mm", "xpu", "regular_addmm")

        self.assertIsInstance(heuristic, _TestMostGeneralHeuristic)



    def test_fallback_behavior(self):

        



                                                        

        heuristic = get_template_heuristic("unknown_template", "cuda", "unknown_op")

        self.assertIsInstance(heuristic, TemplateConfigHeuristics)

                                                          

        self.assertEqual(type(heuristic), TemplateConfigHeuristics)



                                                                                   

        heuristic2 = get_template_heuristic("unknown_template", "cuda", "unknown_op")

        self.assertIsInstance(heuristic2, TemplateConfigHeuristics)

        self.assertEqual(type(heuristic2), TemplateConfigHeuristics)

                                                    

        self.assertIsNot(heuristic, heuristic2)



                                                                                      

        @register_template_heuristic("unknown_template", "cuda", op_name="unknown_op")

        class _NewlyRegisteredHeuristic(TemplateConfigHeuristics):

            pass



                                                                   

        heuristic3 = get_template_heuristic("unknown_template", "cuda", "unknown_op")

        self.assertIsInstance(heuristic3, _NewlyRegisteredHeuristic)

        self.assertNotEqual(type(heuristic3), TemplateConfigHeuristics)



                                                                                  

        heuristic4 = get_template_heuristic("unknown_template", "cuda", "unknown_op")

        self.assertIsInstance(heuristic4, _NewlyRegisteredHeuristic)

        self.assertIs(heuristic3, heuristic4)                                  





if __name__ == "__main__":

    run_tests()

