import torch
from .base_equation import BaseEquation
from src.data.boundary_conditions.bc_pn_junction import pn_boundary_condition

class PNJunctionEquation(BaseEquation):
    def __init__(self, epsilon):
        super().__init__()
        #permitivity
        self.epsilon = epsilon
        #self.q = 1.602E-19
        self.mu_n = 1350 
        self.D_n = 35

    def compute_pde_loss(self, x, u):

        phi = u[:,0:1]
        n = u[:,1:2]
        p = u[:,2:3]

        #donor concentration
        #acceptor concentration
        NA = torch.where(
            x < self.L / 2,
        torch.ones_like(x),
        torch.zeros_like(x)
        )

        ND = torch.where(
            x >= self.L / 2,
            torch.ones_like(x),
            torch.zeros_like(x)
        )
        
        #non-dimensionalized charge density
        rho = (p - n + ND - NA)

        phi_x = torch.autograd.grad(
            phi.sum(),
            x,
            create_graph=True
        )[0]

        #print(phi_x)
        if phi_x is None:
            phi_x = torch.zeros_like(x, requires_grad=True)
            
        phi_xx = torch.autograd.grad(phi_x.sum(), x, create_graph=True)[0]
        if phi_xx is None:
            phi_xx = torch.zeros_like(x, requires_grad=True)

        residual = phi_xx + rho
        loss = torch.mean(residual**2)
        return loss
        

    def compute_bc_loss(self, x, u):
        #based on heat_equation.py

        left = torch.abs(x + 1.0) < 1e-6
        right = torch.abs(x - 1.0) < 1e-6

        phi = u[:, 0:1]
        n   = u[:, 1:2]
        p   = u[:, 2:3]

        loss = torch.tensor(0.0, device=x.device)

        bc = pn_boundary_condition(x)
        if left.any():
            loss += torch.mean((phi[left] - bc["phi_left"])**2)
            loss += torch.mean((n[left]  - bc["n_left"])**2)
            loss += torch.mean((p[left]  - bc["p_left"])**2)

        if right.any():
            loss += torch.mean((phi[right] - bc["phi_right"])**2)
            loss += torch.mean((n[right] - bc["n_right"])**2)
            loss += torch.mean((p[right] - bc["p_right"])**2)

        return loss

    def compute_electron_loss(self, x, u):
        #placeholder
        n = u[:,1:2]

        n_x = torch.autograd.grad(
            n.sum(), x, create_graph=True
        )[0]

        phi = u[:,0:1]
        phi_x = torch.autograd.grad(phi.sum(),x,create_graph=True)[0]
        
        if phi_x is None:
                    phi_x = torch.zeros_like(x, requires_grad=True)
        E = -phi_x
        Jn = self.q * self.mu_n * n * E + self.q * self.D_n * n_x
        Jn_x = torch.autograd.grad(Jn.sum(), x, create_graph=True)[0]
        return torch.mean(Jn_x**2)     



    def compute_hole_loss(self, x, u):
        #placeholder
        p = u[:,2:3]
        
        p_x = torch.autograd.grad(p.sum(), x, create_graph=True)[0]
        
        phi = u[:,0:1]
        phi_x = torch.autograd.grad(phi.sum(),x,create_graph=True)[0]
                
        if phi_x is None:
            phi_x = torch.zeros_like(x, requires_grad=True)
        E = -phi_x
        Jp = self.q * self.mu_n * p * E + self.q * self.D_n * p_x
        Jp_x = torch.autograd.grad(Jp.sum(), x, create_graph=True)[0]

        return torch.mean(Jp_x**2)