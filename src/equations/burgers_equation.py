import torch
from .base_equation import BaseEquation

class BurgersEquation(BaseEquation):
    """
    Implementation of Burgers' equation:
    u_t + u*u_x - nu*u_xx = 0
    """
    def __init__(self, nu=0.01):
        """
        Initialize Burgers' equation
        Args:
            nu: viscosity coefficient
        """
        super().__init__()
        self.nu = nu

    def pde_residual(self, u, u_x, u_xx, u_t):
        """
        Compute Burgers' equation residual
        Args:
            x: spatial coordinate
            t: temporal coordinate
            u: solution
            u_x: first spatial derivative
            u_xx: second spatial derivative
            u_t: temporal derivative
        Returns:
            residual: PDE residual
        """
        # Burgers' equation: u_t + u*u_x - nu*u_xx = 0
        return u_t + u*u_x - self.nu*u_xx

    def compute_pde_loss(self, model, points):
        """
        Compute the PDE loss for Burgers' equation.
        
        Args:
            x (torch.Tensor): Spatial coordinates
            t (torch.Tensor): Time coordinates
            u (torch.Tensor): Predicted solution
            
        Returns:
            torch.Tensor: PDE loss
        """
        # Ensure x and t require gradients
        points = points.clone().detach().requires_grad_(True)
        u = model(points)

        #base equation
        u_x, u_xx, u_t, u_tt = self.compute_derivatives(points, u)
       
        # Burgers' equation: u_t + u*u_x = ν*u_xx
        pde_residual = self.pde_residual(u, u_x, u_xx, u_t)
        
        return torch.mean(pde_residual ** 2)
