import torch
from .base_equation import BaseEquation

class WaveEquation(BaseEquation):
    """
    Implementation of the wave equation:
    u_tt - c^2*u_xx = 0
    """
    def __init__(self, c=1.0):
        """
        Initialize wave equation
        Args:
            c: wave speed
        """
        #print("USING MY NEW WAVE EQUATION FILE")
        super().__init__()
        self.c = c

    def pde_residual(self, x, t, u, u_x, u_xx, u_t, u_tt):
        """
        Compute wave equation residual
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
        # Wave equation: u_tt - c^2*u_xx = 0
        
        return u_tt - (self.c**2)*u_xx

    def compute_pde_loss(self, model, points):
        """
        Compute the PDE loss for the Wave equation.
        
        Args:
            x (torch.Tensor): Spatial coordinates
            t (torch.Tensor): Time coordinates
            u (torch.Tensor): Predicted solution
            
        Returns:
            torch.Tensor: PDE loss
        """
        # Ensure x and t require gradients
        points = points.clone().detach().requires_grad_(True)
        x = points[:, 0:1]
        t = points[:, 1:2]
        u = model(points)
        
        # Compute derivatives with allow_unused=True
        #uses base equation
        u_x, u_xx, u_t, u_tt = self.compute_derivatives(points, u)
        
        # Wave equation: u_tt = c^2 * u_xx
        residual = self.pde_residual(x, t, u, u_x, u_xx, u_t, u_tt)
        
        return torch.mean(residual ** 2)
