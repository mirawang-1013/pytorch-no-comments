              

import torch





      

reveal_type(torch.seed())          



             

reveal_type(torch.manual_seed(3))                         



              

reveal_type(torch.initial_seed())          



               

reveal_type(torch.get_rng_state())               



           

reveal_type(torch.bernoulli(torch.empty(3, 3).uniform_(0, 1)))               



             

weights = torch.tensor([0, 10, 3, 0], dtype=torch.float)

reveal_type(torch.multinomial(weights, 2))               



        

reveal_type(torch.normal(2, 3, size=(1, 4)))               



         

reveal_type(torch.poisson(torch.rand(4, 4) * 5))               



      

reveal_type(torch.rand(4))               

reveal_type(torch.rand(2, 3))               



           

a = torch.rand(4)

reveal_type(torch.rand_like(a))               



         

reveal_type(torch.randint(3, 5, (3,)))               

reveal_type(torch.randint(10, (2, 2)))               

reveal_type(torch.randint(3, 10, (2, 2)))               



              

b = torch.randint(3, 50, (3, 4))

reveal_type(torch.randint_like(b, 3, 10))               



       

reveal_type(torch.randn(4))               

reveal_type(torch.randn(2, 3))               



            

c = torch.randn(2, 3)

reveal_type(torch.randn_like(c))               



          

reveal_type(torch.randperm(4))               



          

d = torch.quasirandom.SobolEngine(dimension=5)

reveal_type(d)                                    

reveal_type(d.draw())               

