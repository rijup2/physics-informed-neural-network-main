from .base_pinn import BasePINN
import torch

class WavePINN(BasePINN):
    def __init__(self, c=1.0):
        """
        Initialize wave equation PINN
        Args:
            c: wave speed
        """
        super(WavePINN, self).__init__(layers=[2, 20, 20, 1])  # Input: (x, t), Output: u
        self.c = c

    def predict(self, x, t):
        """
        Predict solution u(x,t)
        Args:
            x: spatial coordinate
            t: temporal coordinate
        Returns:
            u: predicted solution
        """
        inputs = torch.cat([x, t], dim=1)
        return self.forward(inputs)

    