from .base_pinn import BasePINN
import torch

class BurgersPINN(BasePINN):
    def __init__(self, nu=0.01):
        """
        Initialize Burgers' equation PINN
        Args:
            nu: viscosity coefficient
        """
        super(BurgersPINN, self).__init__(layers=[2, 20, 20, 1])  # Input: (x, t), Output: u
        self.nu = nu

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

