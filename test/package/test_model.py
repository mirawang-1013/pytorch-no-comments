                                      



from io import BytesIO

from textwrap import dedent

from unittest import skipIf



import torch

from torch.package import PackageExporter, PackageImporter, sys_importer

from torch.testing._internal.common_utils import IS_FBCODE, IS_SANDCASTLE, run_tests





try:

    from torchvision.models import resnet18



    HAS_TORCHVISION = True

except ImportError:

    HAS_TORCHVISION = False

skipIfNoTorchVision = skipIf(not HAS_TORCHVISION, "no torchvision")



try:

    from .common import PackageTestCase

except ImportError:

                                                       

    from common import PackageTestCase





@skipIf(

    True,

    "Does not work with recent torchvision, see https://github.com/pytorch/pytorch/issues/81115",

)

@skipIfNoTorchVision

class ModelTest(PackageTestCase):

    



    @skipIf(

        IS_FBCODE or IS_SANDCASTLE,

        "Tests that use temporary files are disabled in fbcode",

    )

    def test_resnet(self):

        resnet = resnet18()



        f1 = self.temp()



                                                                

        with PackageExporter(f1) as e:

                                                               

                                                                  

                                       

            e.intern("**")

            e.save_pickle("model", "model.pkl", resnet)



                                         

        i = PackageImporter(f1)

        r2 = i.load_pickle("model", "model.pkl")



                            

        input = torch.rand(1, 3, 224, 224)

        ref = resnet(input)

        self.assertEqual(r2(input), ref)



                                                                            

        torchvision = i.import_module("torchvision")              



        f2 = BytesIO()

                                                                    

                                                 

                                                             

                                                            

                                                           

                               

        with PackageExporter(f2, importer=(i, sys_importer)) as e:

                                                                 

                                                               

                                                                 

                                                                       

                                                                             

                                                                          

                                                                                    

                                                                             

                                                                          

                                                                                          

                                                                                        

                                          

            e.intern("**")

            e.save_pickle("model", "model.pkl", r2)



        f2.seek(0)



        i2 = PackageImporter(f2)

        r3 = i2.load_pickle("model", "model.pkl")

        self.assertEqual(r3(input), ref)



    @skipIfNoTorchVision

    def test_model_save(self):

                                                          

                                                                

                                                              

                                               



                                                       

                                                            

                                             



                                                           

                       



                                           

        resnet = resnet18()



        f1 = BytesIO()

                                                    

                                                  

                                                                      

        with PackageExporter(f1) as e:

            e.intern("**")

            e.save_pickle("model", "pickled", resnet)

                                                                               

                                                                            

                                           

            src = dedent(

                """\
                import importlib
                import torch_package_importer as resources

                # server knows to call model.load() to get the model,
                # maybe in the future it passes options as arguments by convension
                def load():
                    return resources.load_pickle('model', 'pickled')
                """

            )

            e.save_source_string("model", src, is_package=True)



        f2 = BytesIO()

                                        

                                                     

                                                                             

        with PackageExporter(f2) as e:

            e.intern("**")

            e.save_pickle("model", "state_dict", resnet.state_dict())

            src = dedent(

                """\
                import importlib
                import torch_package_importer as resources

                from torchvision.models.resnet import resnet18
                def load():
                    # if you want, you can later edit how resnet is constructed here
                    # to edit the model in the package, while still loading the original
                    # state dict weights
                    r = resnet18()
                    state_dict = resources.load_pickle('model', 'state_dict')
                    r.load_state_dict(state_dict)
                    return r
                """

            )

            e.save_source_string("model", src, is_package=True)



                                                                                                     

        input = torch.rand(1, 3, 224, 224)

        results = []

        for m in [f1, f2]:

            m.seek(0)

            importer = PackageImporter(m)

            the_model = importer.import_module("model").load()

            r = the_model(input)

            results.append(r)



        self.assertEqual(*results)



    @skipIfNoTorchVision

    def test_script_resnet(self):

        resnet = resnet18()



        f1 = BytesIO()

                                                    

                                                  

                                                                      

        with PackageExporter(f1) as e:

            e.intern("**")

            e.save_pickle("model", "pickled", resnet)



        f1.seek(0)



        i = PackageImporter(f1)

        loaded = i.load_pickle("model", "pickled")



                                           

        scripted = torch.jit.script(loaded)



                                                           

        f2 = BytesIO()

        torch.jit.save(scripted, f2)

        f2.seek(0)

        loaded = torch.jit.load(f2)



        input = torch.rand(1, 3, 224, 224)

        self.assertEqual(loaded(input), resnet(input))





if __name__ == "__main__":

    run_tests()

