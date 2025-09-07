import os              

import os.path              

import typing              



import torch





class Module(torch.nn.Module):

    def forward(self):

        return os.path.abspath("test")

