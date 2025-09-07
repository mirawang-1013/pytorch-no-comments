                               





import logging



import torch

from torch.ao.pruning.sparsifier.utils import (

    fqn_to_module,

    get_arg_info_from_tensor_fqn,

    module_to_fqn,

)

from torch.testing._internal.common_quantization import (

    ConvBnReLUModel,

    ConvModel,

    FunctionalLinear,

    LinearAddModel,

    ManualEmbeddingBagLinear,

    SingleLayerLinearModel,

    TwoLayerLinearModel,

)

from torch.testing._internal.common_utils import raise_on_run_directly, TestCase





logging.basicConfig(

    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", level=logging.INFO

)



model_list = [

    ConvModel,

    SingleLayerLinearModel,

    TwoLayerLinearModel,

    LinearAddModel,

    ConvBnReLUModel,

    ManualEmbeddingBagLinear,

    FunctionalLinear,

]





class TestSparsityUtilFunctions(TestCase):

    def test_module_to_fqn(self):

        

        for model_class in model_list:

            model = model_class()

            list_of_modules = [m for _, m in model.named_modules()] + [model]

            for module in list_of_modules:

                fqn = module_to_fqn(model, module)

                check_module = model.get_submodule(fqn)

                self.assertEqual(module, check_module)



    def test_module_to_fqn_fail(self):

        

        for model_class in model_list:

            model = model_class()

            fqn = module_to_fqn(model, torch.nn.Linear(3, 3))

            self.assertEqual(fqn, None)



    def test_module_to_fqn_root(self):

        

        for model_class in model_list:

            model = model_class()

            fqn = module_to_fqn(model, model)

            self.assertEqual(fqn, "")



    def test_fqn_to_module(self):

        

        for model_class in model_list:

            model = model_class()

            list_of_modules = [m for _, m in model.named_modules()] + [model]

            for module in list_of_modules:

                fqn = module_to_fqn(model, module)

                check_module = fqn_to_module(model, fqn)

                self.assertEqual(module, check_module)



    def test_fqn_to_module_fail(self):

        

        for model_class in model_list:

            model = model_class()

            fqn = "foo.bar.baz"

            check_module = fqn_to_module(model, fqn)

            self.assertEqual(check_module, None)



    def test_fqn_to_module_for_tensors(self):

        

        for model_class in model_list:

            model = model_class()

            list_of_modules = [m for _, m in model.named_modules()] + [model]

            for module in list_of_modules:

                module_fqn = module_to_fqn(model, module)

                for tensor_name, tensor in module.named_parameters(recurse=False):

                    tensor_fqn = (                                          

                        module_fqn + ("." if module_fqn != "" else "") + tensor_name

                    )

                    check_tensor = fqn_to_module(model, tensor_fqn)

                    self.assertEqual(tensor, check_tensor)



    def test_get_arg_info_from_tensor_fqn(self):

        

        for model_class in model_list:

            model = model_class()

            list_of_modules = [m for _, m in model.named_modules()] + [model]

            for module in list_of_modules:

                module_fqn = module_to_fqn(model, module)

                for tensor_name, _ in module.named_parameters(recurse=False):

                    tensor_fqn = (

                        module_fqn + ("." if module_fqn != "" else "") + tensor_name

                    )

                    arg_info = get_arg_info_from_tensor_fqn(model, tensor_fqn)

                    self.assertEqual(arg_info["module"], module)

                    self.assertEqual(arg_info["module_fqn"], module_fqn)

                    self.assertEqual(arg_info["tensor_name"], tensor_name)

                    self.assertEqual(arg_info["tensor_fqn"], tensor_fqn)



    def test_get_arg_info_from_tensor_fqn_fail(self):

        

        for model_class in model_list:

            model = model_class()

            tensor_fqn = "foo.bar.baz"

            arg_info = get_arg_info_from_tensor_fqn(model, tensor_fqn)

            self.assertEqual(arg_info["module"], None)

            self.assertEqual(arg_info["module_fqn"], "foo.bar")

            self.assertEqual(arg_info["tensor_name"], "baz")

            self.assertEqual(arg_info["tensor_fqn"], "foo.bar.baz")





if __name__ == "__main__":

    raise_on_run_directly("test/test_ao_sparsity.py")

