



import torch

import torch.nn as nn





rnn = nn.RNN(10, 20, 2)

inputs = torch.randn(5, 3, 10)

h0 = torch.randn(2, 3, 20)

output, hn = rnn(inputs, h0)

