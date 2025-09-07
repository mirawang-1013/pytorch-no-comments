



import torch

import torch.nn as nn

import torch.nn.functional as F





torch.manual_seed(0)





                     

class SimpleCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.conv1 = nn.Conv2d(1, 32, 3, 1)

        self.conv2 = nn.Conv2d(32, 64, 3, 1)

        self.fc1 = nn.Linear(9216, 128)

        self.fc2 = nn.Linear(128, 10)



    def forward(self, x):

        x = self.conv1(x)

        x = F.relu(x)

        x = self.conv2(x)

        x = F.relu(x)

        x = F.max_pool2d(x, 2)

        x = torch.flatten(x, 1)

        x = self.fc1(x)

        x = F.relu(x)

        x = self.fc2(x)

        output = F.log_softmax(x, dim=1)

        output = x

        return output





                                                                                  

                                

                                                                             

         

device = "cuda"

num_models = 10

data = torch.randn(100, 64, 1, 28, 28, device=device)

targets = torch.randint(10, (6400,), device=device)

models = [SimpleCNN().to(device) for _ in range(num_models)]



                                                                       

                                                                          

                                                                            

                                                         



                                              

minibatches = data[:num_models]

predictions1 = [model(minibatch) for model, minibatch in zip(models, minibatches)]



                          

minibatch = data[0]

predictions2 = [model(minibatch) for model in models]





                                                                      

                                      

                                                                      

                                                                               

                        

 

                                                                                   

                                                                                   

                                                                                        

 

                                                                              

                                                                             

from functorch import combine_state_for_ensemble





fmodel, params, buffers = combine_state_for_ensemble(models)

[p.requires_grad_() for p in params]



                                                                       

                                                                                  

                                                                                

                                                                               

                                                             

print([p.size(0) for p in params])

assert minibatches.shape == (num_models, 64, 1, 28, 28)

from functorch import vmap





predictions1_vmap = vmap(fmodel)(params, buffers, minibatches)

assert torch.allclose(

    predictions1_vmap, torch.stack(predictions1), atol=1e-6, rtol=1e-6

)



                                                            

                                                                    

                                                                             

                

predictions2_vmap = vmap(fmodel, in_dims=(0, 0, None))(params, buffers, minibatch)

assert torch.allclose(

    predictions2_vmap, torch.stack(predictions2), atol=1e-6, rtol=1e-6

)



                                                                           

                                                                        

                                                                                

                                                                                 

                                                                          

                     

