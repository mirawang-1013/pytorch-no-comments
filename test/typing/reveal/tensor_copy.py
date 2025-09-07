import torch





t = torch.randn(2, 3)

reveal_type(t)               

u = torch.randn(2, 3)

reveal_type(u)               

t.copy_(u)

reveal_type(t)               

r = (t == u).all()

reveal_type(r)               

