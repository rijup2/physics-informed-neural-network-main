import torch
from .base_equation import BaseEquation
from src.data.boundary_conditions.bc_pn_junction import pn_boundary_condition

class PNJunctionEquation(BaseEquation):
    def __init__(self, epsilon):
        super().__init__()
        #permitivity
        self.epsilon = epsilon
        self.q = 1.602E-19
        self.L = 1e-6
        self.mu_n = 1350 
        self.mu_p = 480
        self.D_n = 35       
        self.D_p = 12  

    def pde_residual(self, rho, phi_xx):
            # Heat equation: u_t = alpha * u_xx
            return rho + phi_xx

    def compute_pde_loss(self, model, points):

        points = points.clone().detach().requires_grad_(True)
        x = points[:, 0:1]

        u = model(points)

        phi = u[:,0:1]
        n = u[:,1:2]
        p = u[:,2:3]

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

        phi_x, phi_xx = self.compute_spatial_derivatives(points, phi)
        
        residual = self.pde_residual(rho, phi_xx)

        loss = torch.mean((residual)**2)
        return loss
        

    def compute_bc_loss(self, points, u):
        #based on heat_equation.py
        L = 1e-6
        x = points[:,0:1]

        left = torch.abs(x - 0.0) < 1e-12
        right = torch.abs(x - L) < 1e-12

        bc = pn_boundary_condition(x)
     
        phi = u[:, 0:1]
        n   = u[:, 1:2]
        p   = u[:, 2:3]

        loss = torch.tensor(0.0, device=x.device)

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
        #electron concentration
        n = u[:,1:2]

        #electron gradient 
        #n.sum() is used because autograd wants scalar output
        n_x = torch.autograd.grad(
            n.sum(), x, create_graph=True
        )[0]

        #potential
        phi = u[:,0:1]
        #electric field
        phi_x = torch.autograd.grad(phi.sum(),x,create_graph=True)[0]
        
        if phi_x is None:
                    phi_x = torch.zeros_like(x, requires_grad=True)
        E = -phi_x
        #Jn = self.q * self.mu_n * n * E + self.q * self.D_n * n_x
        #electron drift diffusion equation
        Jn = self.mu_n * n * E + self.D_n * n_x
        #for equilibrium, this should equal 0
        Jn_x = torch.autograd.grad(Jn.sum(), x, create_graph=True)[0]

        #if current is constant, then this value goes to 0
        return torch.mean((Jn_x/1e25)**2)     


    def compute_hole_loss(self, x, u):
        #holes
        p = u[:,2:3]

        #hole gradient
        p_x = torch.autograd.grad(p.sum(), x, create_graph=True)[0]
        
        phi = u[:,0:1]
        phi_x = torch.autograd.grad(phi.sum(),x,create_graph=True)[0]
                
        if phi_x is None:
            phi_x = torch.zeros_like(x, requires_grad=True)
        E = -phi_x
        #Jp = self.q * self.mu_p * p * E - self.q * self.D_p * p_x
        #hole current
        Jp = self.mu_p * p * E - self.D_p * p_x
        Jp_x = torch.autograd.grad(Jp.sum(), x, create_graph=True)[0]

        return torch.mean((Jp_x/1e25)**2)