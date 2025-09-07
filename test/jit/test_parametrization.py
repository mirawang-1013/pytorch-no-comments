                           





import torch

import torch.nn.utils.parametrize as parametrize

from torch import nn

from torch.testing._internal.common_utils import raise_on_run_directly

from torch.testing._internal.jit_utils import JitTestCase





class TestParametrization(JitTestCase):

                                 

    class Symmetric(nn.Module):

        def forward(self, X):

            return X.triu() + X.triu(1).mT



    def test_traceable(self):

        

        model = nn.Linear(5, 5)

        parametrize.register_parametrization(model, "weight", self.Symmetric())



        x = torch.randn(3, 5)

        y = model(x)



                                                                            

                                                             

        traced_model = torch.jit.trace_module(model, {"forward": x})

        y_hat = traced_model(x)

        self.assertEqual(y, y_hat)



                                               

        with parametrize.cached():

            y_hat = traced_model(x)

            self.assertEqual(y, y_hat)



                                                        

        with self.assertRaisesRegex(RuntimeError, "Cannot trace a model while caching"):

            with parametrize.cached():

                traced_model = torch.jit.trace_module(model, {"forward": x})



    def test_scriptable(self):

                                                             

                                                                         

        model = nn.Linear(5, 5)

        parametrize.register_parametrization(model, "weight", self.Symmetric())



        x = torch.randn(3, 5)

        y = model(x)



        with self.assertRaises(torch.jit.Error):

                                   

            scripted_model = torch.jit.script(model)

            y_hat = scripted_model(x)

            self.assertEqual(y, y_hat)



            with parametrize.cached():

                                                         

                y_hat = scripted_model(x)

                self.assertEqual(y, y_hat)



                                                                          

                with self.assertRaisesRegex(RuntimeError, "Caching is not implemented"):

                    scripted_model = torch.jit.trace_module(model)





if __name__ == "__main__":

    raise_on_run_directly("test/test_jit.py")

