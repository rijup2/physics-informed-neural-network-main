from .base_pinn import BasePINN
import torch
#import torch.nn as nn

class PNPINN(BasePINN):
    def __init__(self):
        super(PNPINN, self).__init__(layers=[1, 50, 50, 50, 3])  # Input: (x, t), Output: u

    def forward(self, x):
        #input normalization
        x_norm = x /1e-6
        for layer in self.layers[:-1]:
            x_norm = torch.tanh(layer(x_norm))
        return self.layers[-1](x_norm)

    def predict(self, x):
        return self.forward(x)
    
    