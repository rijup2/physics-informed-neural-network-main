import torch
from .base_equation import BaseEquation

class HeatEquation(BaseEquation):
    def __init__(self, alpha=1.0):
        self.alpha = alpha  # Thermal diffusivity

    def pde_residual(self, u_xx, u_t):
        # Heat equation: u_t = alpha * u_xx
        return u_t - self.alpha * u_xx
        
    def compute_pde_loss(self, model, points):
        """
        Compute the PDE loss for the Heat equation.
        
        Args:
            points (torch.Tensor): Input points (x, t)
            u (torch.Tensor): Predicted solution
            
        Returns:
            torch.Tensor: PDE loss
        """
        
        # Ensure points require gradients and are detached from previous computation
        points = points.clone().detach().requires_grad_(True)
        u = model(points)

        #uses base equation
        u_x, u_xx, u_t, u_tt = self.compute_derivatives(points, u)

        # Compute PDE residual
        residual = self.pde_residual(u_xx, u_t)
        
        return residual.pow(2).mean()

    def compute_bc_loss(self, points, u):
        """
        Compute the boundary condition loss for the Heat equation.
        For this example, we use Dirichlet boundary conditions:
        u(0,t) = u(1,t) = 0
        
        Args:
            points (torch.Tensor): Input points (x, t)
            u (torch.Tensor): Predicted solution
            
        Returns:
            torch.Tensor: Boundary condition loss
        """
        x = points[:, 0:1]
        
        # Find points at boundaries (x=0 and x=1)
        left_boundary = torch.abs(x) < 1e-6
        right_boundary = torch.abs(x - 1.0) < 1e-6
        
        # Get predictions at boundaries
        u_left = u[left_boundary]
        u_right = u[right_boundary]

        loss = 0.0

        # Compute boundary condition loss
        if u_left.numel()> 0:
            loss += torch.mean(u_left**2)

        if u_right.numel()> 0:
            loss += torch.mean(u_right**2)

        return loss

    def compute_ic_loss(self, points, u):
        """
        Compute the initial condition loss for the Heat equation.
        For this example, we use u(x,0) = sin(πx)
        
        Args:
            points (torch.Tensor): Input points (x, t)
            u (torch.Tensor): Predicted solution
            
        Returns:
            torch.Tensor: Initial condition loss
        """
        x = points[:, 0:1]
        t = points[:, 1:2]
        
        # Find points at initial time (t=0)
        initial_time = torch.abs(t) < 1e-6
        
        if not torch.any(initial_time):
            return torch.tensor(0.0, device=u.device)
        
        # Get predictions at initial time
        u_initial = u[initial_time]
        x_initial = x[initial_time]
        
        # Compute exact initial condition
        u_exact = torch.sin(torch.pi * x_initial)
        
        # Compute initial condition loss
        ic_loss = torch.mean((u_initial - u_exact) ** 2)
        
        return ic_loss