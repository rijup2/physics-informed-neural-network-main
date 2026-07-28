from .base_pinn import BasePINN
import torch
#import torch.nn as nn

class PNPINN(BasePINN):
    def __init__(self):
        super(PNPINN, self).__init__(layers=[1, 50, 50, 50, 3])  # Input: (x, t), Output: u

    def forward(self, x):
        for layer in self.layers:
            x = torch.tanh(layer(x))
        return x

    def predict(self, x):
        return self.forward(x)
    
    