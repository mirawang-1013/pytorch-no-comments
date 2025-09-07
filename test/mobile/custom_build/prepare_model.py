



import yaml

from torchvision import models



import torch





                               

model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)

model.eval()

example = torch.rand(1, 3, 224, 224)

traced_script_module = torch.jit.trace(model, example)



                                

traced_script_module.save("MobileNetV2.pt")



                                                                  

ops = torch.jit.export_opnames(traced_script_module)



                                                                                

                                                                                

                                                                              

                                  

 

                                                                              

                                                                              

                                                                              

                                                                                

                                                                               

 

                                                       

EXTRA_CI_ROOT_OPS = ["aten::ones"]



ops.extend(EXTRA_CI_ROOT_OPS)

with open("MobileNetV2.yaml", "w") as output:

    yaml.dump(ops, output)

