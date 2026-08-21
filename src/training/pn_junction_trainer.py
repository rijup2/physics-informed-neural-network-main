import torch
import os
import numpy as np
import matplotlib.pyplot as plt
from src.training.trainer import BaseTrainer
from src.models.pn_junction_pinn import PNPINN
from src.equations.pn_junction_eqn import PNJunctionEquation
from src.data.generators.pn_junction_data import PNDataGenerator
from src.data.boundary_conditions.bc_pn_junction import pn_boundary_condition
import time


class PNJunctionTrainer(BaseTrainer):

    def __init__(self, epsilon=11.7*8.854e-14):
        """Initialize the PN equation trainer."""
        super().__init__(
                            model=PNPINN(),
                            equation=PNJunctionEquation(epsilon),
                            data_generator=PNDataGenerator()
                        )
        self.log_progress = None  # Custom logging function
        
        # Create necessary directories
        self.data_dir = "data/PN"
        self.results_dir = "results/PN"
        self.models_dir = os.path.join(self.results_dir, "models")
        self.plots_dir = os.path.join(self.results_dir, "plots")
        self.metrics_dir = os.path.join(self.results_dir, "metrics")

        #use same set of boundary points for all epochs
        self.x_bc = self.data_generator.generate_boundary_points().to(self.device)

        for dir_path in [self.data_dir, self.results_dir, self.models_dir, self.plots_dir, self.metrics_dir]:
            os.makedirs(dir_path, exist_ok=True)
        

    def compute_loss(self, x, t=None, u_true=None):
        points = self.data_generator.generate_collocation_points().to(self.device)

        x_norm = points / self.equation.L   # normalized coordinates
        x_norm.requires_grad_(True)

        u_pred = self.model(x_norm)

        x_bc = self.x_bc
        u_bc = self.model(x_bc/self.equation.L)

        bc_loss = self.equation.compute_bc_loss(self.model, x_bc, u_bc)
        pde_loss = self.equation.compute_pde_loss(self.model, points)
        electron_loss = self.equation.compute_electron_loss(x_norm, u_pred)
        hole_loss = self.equation.compute_hole_loss(x_norm, u_pred)

        total_loss = pde_loss + bc_loss + 1e-10 * electron_loss + 1e-10 * hole_loss

        if self.epoch % 100 == 0:
            print("PDE:", pde_loss.item())
            print("BC:", bc_loss.item())
            print("electron:", electron_loss.item())
            print("hole:", hole_loss.item())
            
        return total_loss

    def train(self, epochs=1000, lr=0.001, batch_size=32):
        """Train the model."""
        final_loss, training_time = super().train(epochs)
        
        self.save_model()
                
        return final_loss, training_time

    def save_model(self):
        save_dir = os.path.join("results", "PN", "models")
        os.makedirs(save_dir, exist_ok=True)
        
        model_path = os.path.join(save_dir, "model.pth")
        torch.save(self.model.state_dict(), model_path)
 
        loss_path = os.path.join(self.metrics_dir, "loss_history.npy")
        np.save(loss_path, np.array(self.loss_history))
        
        #data_path = os.path.join(self.data_dir, "training_data.pt")
        #torch.save({
        #    'x': torch.load(os.path.join(self.data_dir, "x.pt")),
        #    'loss_history': self.loss_history
        #}, data_path)
        
        self._plot_loss_curve()
        self._plot_solution()

    def _plot_loss_curve(self):
        plt.figure(figsize=(10, 6))
        plt.plot(self.loss_history)
        plt.yscale('log')
        plt.title('Training Loss Curve')
        plt.xlabel('Epoch')
        plt.ylabel('Loss (log scale)')
        plt.grid(True)
        plt.savefig(os.path.join(self.plots_dir, 'loss_curve.png'))
        plt.close()

    """def _plot_solution(self):
        print("generating PN solution plot")

        x = torch.linspace(0,self.equation.L,200).view(-1,1).to(self.device)

        with torch.enable_grad():
            x_norm = (x / self.equation.L).requires_grad_(True)

            pred = self.model.predict(x_norm)

            phi_grad = pred[:,0:1]

            phi_x_norm = torch.autograd.grad(
                        phi_grad.sum(),
                        x_norm,
                        create_graph=False
            )[0]
            
            E = -phi_x_norm / self.equation.L

            
        phi = pred[:,0:1].detach().cpu()
        n = pred[:,1].detach().cpu()
        p = pred[:,2].detach().cpu()

        x_plot = x.detach().cpu() * 1e6

        plt.figure(figsize=(10,6))
        plt.plot(x_plot.numpy(), phi.numpy(), label="Potential")
        plt.plot(x_plot.numpy(), n.numpy(), label="Electrons")
        plt.plot(x_plot.numpy(), p.numpy(), label="Holes")

        plt.xlabel("Position x (µm)")
        plt.ylabel("Value")
        plt.legend()
        plt.grid(True)

        plt.savefig(os.path.join(self.plots_dir, "solution.png"))
        plt.close()

        plt.figure(figsize=(10,6))
        plt.plot(x.detach().cpu().numpy()*1e6, E.detach().cpu().numpy())
        plt.xlabel("Position x (µm)")
        plt.ylabel("Electric Field")
        plt.grid(True)
        plt.savefig(os.path.join(self.plots_dir, "electric_field.png"))
        plt.close()"""

    def _plot_solution(self):
        print("generating PN solution plot")

        x = torch.linspace(
            0,
            self.equation.L,
            200
        ).view(-1, 1).to(self.device)

        with torch.enable_grad():
            x_norm = (x / self.equation.L).requires_grad_(True)

            pred = self.model.predict(x_norm)

            # Network outputs
            phi = pred[:, 0:1]
            n = pred[:, 1:2]
            p = pred[:, 2:3]

            phi_x_norm = torch.autograd.grad(
                phi.sum(),
                x_norm,
                create_graph=True
            )[0]

            phi_x = phi_x_norm / self.equation.L

            # Electric field
            E = -phi_x

            phi_xx_norm = torch.autograd.grad(
                phi_x_norm.sum(),
                x_norm,
                create_graph=False
            )[0]

            phi_xx = phi_xx_norm / (self.equation.L ** 2)

            NA = torch.where(
                x < self.equation.L / 2,
                torch.ones_like(x),
                torch.zeros_like(x)
            )

            ND = torch.where(
                x >= self.equation.L / 2,
                torch.ones_like(x),
                torch.zeros_like(x)
            )

            rho = p - n + ND - NA

            Nref = 1e16
            Vref = 1.0

            coefficient = (
                self.equation.q
                * Nref
                * self.equation.L**2
                / (self.equation.epsilon * Vref)
            )

            phi_xx_expected = -coefficient * rho

        x_plot = x.detach().cpu() * 1e6

        phi = phi.detach().cpu()
        n = n.detach().cpu()
        p = p.detach().cpu()

        E = E.detach().cpu()

        # Use dimensionless second derivative for comparison
        phi_xx_norm = phi_xx_norm.detach().cpu()
        rho = rho.detach().cpu()
        phi_xx_expected = phi_xx_expected.detach().cpu()

        NA = NA.detach().cpu()
        ND = ND.detach().cpu()
    
        plt.figure(figsize=(10, 6))

        plt.plot(
            x_plot.numpy(),
            phi.numpy(),
            label="Potential"
        )

        plt.plot(
            x_plot.numpy(),
           n.numpy(),
            label="Electrons"
        )

        plt.plot(
            x_plot.numpy(),
            p.numpy(),
            label="Holes"
        )

        plt.xlabel("Position x (µm)")
        plt.ylabel("Value")
        plt.legend()
        plt.grid(True)

        plt.savefig(
            os.path.join(self.plots_dir, "solution.png")
        )
        plt.close()

        plt.figure(figsize=(10, 6))

        plt.plot(
            x_plot.numpy(),
            E.numpy()
        )

        plt.xlabel("Position x (µm)")
        plt.ylabel("Electric Field")
        plt.grid(True)

        plt.savefig(
            os.path.join(self.plots_dir, "electric_field.png")
        )
        plt.close()

        plt.figure(figsize=(10, 6))

        plt.plot(
            x_plot.numpy(),
            rho.numpy(),
            label=r"$\rho = p-n+N_D-N_A$"
        )

        plt.plot(
            x_plot.numpy(),
            (ND - NA).numpy(),
            "--",
            label=r"$N_D-N_A$"
        )

        plt.plot(
            x_plot.numpy(),
            (p - n).numpy(),
            "--",
            label=r"$p-n$"
        )

        plt.axvline(
            self.equation.L / 2 * 1e6,
            linestyle=":",
            label="PN junction"
        )

        plt.xlabel("Position x (µm)")
        plt.ylabel("Normalized charge density")
        plt.legend()
        plt.grid(True)

        plt.savefig(
            os.path.join(self.plots_dir, "charge_density.png")
        )
        plt.close()

        plt.figure(figsize=(10, 6))

        plt.plot(
            x_plot.numpy(),
            phi_xx_norm.numpy(),
            label=r"Learned $\phi_{xx}$"
        )

        plt.plot(
            x_plot.numpy(),
            phi_xx_expected.numpy(),
            "--",
            label=r"Poisson $-C\rho$"
        )

        plt.axvline(
            self.equation.L / 2 * 1e6,
            linestyle=":",
            label="PN junction"
        )

        plt.xlabel("Position x (µm)")
        plt.ylabel(r"Dimensionless $\phi_{xx}$")
        plt.legend()
        plt.grid(True)

        plt.savefig(
            os.path.join(self.plots_dir, "potential_curvature.png")
        )
        plt.close()

        plt.figure(figsize=(10, 6))

        poisson_residual = phi_xx_norm + coefficient * rho

        plt.plot(
            x_plot.numpy(),
            poisson_residual.detach().cpu().numpy(),
            label="Poisson residual"
        )   

        plt.axhline(0, linestyle="--")
        plt.axvline(
            self.equation.L / 2 * 1e6,
            linestyle=":",
            label="PN junction"
        )

        plt.xlabel("Position x (µm)")
        plt.ylabel("Poisson residual")
        plt.legend()
        plt.grid(True)

        plt.savefig(
            os.path.join(self.plots_dir, "poisson_residual.png")
        )
        plt.close()




