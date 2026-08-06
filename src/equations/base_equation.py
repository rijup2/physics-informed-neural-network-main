import torch

class BaseEquation:
    """
    Base class for defining partial differential equations (PDEs)
    All specific PDE implementations should inherit from this class
    """
    def __init__(self):
        pass

    def pde_residual(self, x, t, u, u_x, u_xx, u_t, u_tt):
        """
        Compute the PDE residual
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
        raise NotImplementedError("Subclasses must implement pde_residual")

    def compute_derivatives(self, points, u):
        """
        Compute necessary derivatives for the PDE
        Args:
            x: spatial coordinate
            t: temporal coordinate
            u: solution
        Returns:
            u_x: first spatial derivative
            u_xx: second spatial derivative
            u_t: temporal derivative
        """
        grad = torch.autograd.grad(
            u.sum(),
            points,
            create_graph=True
        )[0]

        u_x = grad[:, 0:1]
        u_t = grad[:, 1:2]

        grad2_x = torch.autograd.grad(
            u_x.sum(),
            points,
            create_graph=True
        )[0]

        u_xx = grad2_x[:, 0:1]

        grad_t = torch.autograd.grad(
            u_t.sum(),
            points,
            create_graph=True
        )[0]

        u_tt = grad_t[:,1:2]

        return u_x, u_xx, u_t, u_tt

    def compute_spatial_derivatives(self, points, u):
        grad_u = torch.autograd.grad(
            u.sum(),
            points,
            create_graph=True
        )[0]

        u_x = grad_u[:,0:1]

        grad2 = torch.autograd.grad(
            u_x.sum(),
            points,
            create_graph=True
        )[0]

        u_xx = grad2[:,0:1]

        return u_x, u_xx

    def compute_time_derivatives(self, points, u):
        grad_u = torch.autograd.grad(
            u.sum(),
            points,
            create_graph=True
        )[0]

        u_t = grad_u

        u_tt = torch.autograd.grad(
            u_t.sum(),
            points,
            create_graph=True
        )[0]

        return u_t, u_tt

    def compute_pde_loss(self, model, points):
        """
        Compute the PDE loss
        Args:
            points: input points (x, t)
            u: predicted solution
        Returns:
            loss: PDE loss
        """
        # Split points into x and t
        points = points.clone().detach().requires_grad_(True)
        x = points[:, 0:1]
        t = points[:, 1:2]

        u = model(points)
        
        # Compute derivatives
        u_x, u_xx, u_t, u_tt = self.compute_derivatives(points, u)
        
        # Compute residual
        residual = self.pde_residual(x, t, u, u_x, u_xx, u_t, u_tt)
        
        # Return mean squared residual
        return torch.mean(residual ** 2)
