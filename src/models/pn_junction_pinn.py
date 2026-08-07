from .base_pinn import BasePINN
import torch
#import torch.nn as nn

class PNPINN(BasePINN):
    def __init__(self):
        super(PNPINN, self).__init__(layers=[1, 50, 50, 50, 3])  # Input: (x, t), Output: u

    def forward(self, x):
        #input normalization
        x_norm = x
        for layer in self.layers[:-1]:
            x_norm = torch.tanh(layer(x_norm))
        out = self.layers[-1](x_norm)
        phi = out[:, 0:1]
        n = torch.exp(out[:,1:2])
        p = torch.exp(out[:,2:3])
        #n = torch.nn.functional.softplus(out[:, 1:2])
        #p = torch.nn.functional.softplus(out[:, 2:3])

        return torch.cat([phi, n, p], dim=1)

    def predict(self, x):
        return self.forward(x)
    
    