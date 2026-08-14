import torch
from .base_equation import BaseEquation
from src.data.boundary_conditions.bc_pn_junction import pn_boundary_condition

#deepseek app
#2 slides of code
#process
#detailed as possible
#assume not many people have physics background
class PNJunctionEquation(BaseEquation):
    def __init__(self, epsilon):
        super().__init__()
        self.epsilon = epsilon
        self.q = 1.602E-19
        self.L = 1e-6
        self.mu_n = 0.135
        self.mu_p = 0.048
        self.D_n = 0.0035
        self.D_p = 0.0012 

    def pde_residual(self, rho, phi_xx):
            # Heat equation: u_t = alpha * u_xx
            L = 1e-6
            Nref = 1e16
            Vref = 1.0
            #print("rho mean:", rho.abs().mean())
            #print("rho min:", rho.min())
            #print("rho max:", rho.max())
            coefficient = (self.q * Nref * L**2) / (self.epsilon * Vref)
            return phi_xx + coefficient*rho

    def compute_pde_loss(self, model, points):

        points = points.clone().detach().requires_grad_(True)
        x = points[:, 0:1]
        points_norm = (points / self.L).requires_grad_(True)
        u = model(points_norm)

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
        rho = p - n + ND - NA

        phi_x, phi_xx = self.compute_spatial_derivatives(points_norm, phi)

        residual = self.pde_residual(rho, phi_xx)

        Nref = 1e16
        #print("charge term:", ((self.q*Nref/self.epsilon)*rho).abs().mean())
        coefficient = (self.q * Nref * self.L**2) / self.epsilon

        loss = torch.mean((residual)**2)
        return loss

    def compute_bc_loss(self, model, points, u):
        #based on heat_equation.py
        L = 1e-6
        points = points.clone().detach().requires_grad_(True)
        x = points[:,0:1]
        points_norm = points / self.L
        u = model(points_norm)

        bc = pn_boundary_condition(x)

        left = torch.abs(x - 0.0) < 1e-8
        right = torch.abs(x - L) < 1e-8

        #print("bc x min:", x.min().item())
        #print("bc x max:", x.max().item())
        #print("left points:", left.sum().item())
        #print("right points:", right.sum().item())

        phi = u[:,0:1]
        n = u[:,1:2]
        p = u[:,2:3]


        #if left.any():
        #    print("left prediction")
        #    print(phi[left].mean(), n[left].mean(),p[left].mean())
        #    print("left target")
        #    print(bc["phi_left"],bc["n_left"], bc["p_left"])

        #if right.any():
        #    print("right prediction")
        #    print(phi[right].mean(), n[right].mean(), p[right].mean())
        #    print("right target")
        #    print(bc["phi_right"], bc["n_right"],bc["p_right"])

        loss = torch.tensor(0.0, device=x.device)

        if left.any():
            loss += torch.mean((phi[left]- bc["phi_left"])**2)
            loss += torch.mean((n[left] - bc["n_left"])**2) 
            loss += torch.mean((p[left] - bc["p_left"])**2) 

        if right.any():
            loss += torch.mean((phi[right]- bc["phi_right"])**2)
            loss += torch.mean((n[right]- bc["n_right"])**2) 
            loss += torch.mean((p[right]- bc["p_right"])**2) 
     
        return loss

    def compute_electron_loss(self, x, u):
        #electron concentration
        n = u[:,1:2]

        #electron gradient 
        #n.sum() is used because autograd wants scalar output
        n_x_norm = torch.autograd.grad(
            n.sum(), x, create_graph=True
        )[0]

        n_x = n_x_norm / self.L

        #potential
        phi = u[:,0:1]
        #electric field
        phi_x_norm = torch.autograd.grad(phi.sum(),x,create_graph=True)[0]
        phi_x = phi_x_norm/ self.L
        
        E = -phi_x
        #electron drift diffusion equation
        Jn = self.mu_n * n * E + self.D_n * n_x
        #for equilibrium, this should equal 0
        Jn_x_norm = torch.autograd.grad(
            Jn.sum(), 
            x, 
            create_graph=True
        )[0]

        Jn_x = Jn_x_norm / self.L
        
        #if current is constant, then this value goes to 0
        return torch.mean((Jn_x/1e25)**2)  
        #Jn_x_scale = self.mu_n * 1.0 / (self.L ** 2)

        #return torch.mean((Jn_x / Jn_x_scale) ** 2)
        #return torch.mean(Jn_x_norm**2) + torch.mean(Jn**2) 
        


    def compute_hole_loss(self, x, u):
        #holes
        p = u[:,2:3]

        #hole gradient
        p_x_norm = torch.autograd.grad(p.sum(), x, create_graph=True)[0]
        p_x = p_x_norm / self.L
        
        phi = u[:,0:1]
        phi_x_norm = torch.autograd.grad(phi.sum(),x,create_graph=True)[0]
        phi_x = phi_x_norm /self.L
        
        E = -phi_x
        #hole current
        Jp = self.mu_p * p * E - self.D_p * p_x
        Jp_x_norm = torch.autograd.grad(
            Jp.sum(), 
            x, 
            create_graph=True
        )[0]

        Jp_x = Jp_x_norm / self.L

        #print("Jp_x mean:", Jp_x.abs().mean().item())
        #print("Jp_x max:", Jp_x.abs().max().item())

        #Jp_x_scale = self.mu_p * 1.0 / (self.L ** 2)

        #return torch.mean((Jp_x / Jp_x_scale) ** 2)
        return torch.mean((Jp_x/1e25)**2)