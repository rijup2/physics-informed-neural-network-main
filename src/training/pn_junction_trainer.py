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
        pde_loss = self.equation.compute_pde_loss(self.model, points)

        x = x.clone().detach().requires_grad_(True)
        x_norm = x / self.equation.L

        u_pred = self.model(x)

        electron_loss = self.equation.compute_electron_loss(x, u_pred)
        hole_loss = self.equation.compute_hole_loss(x, u_pred)

        x_bc = self.x_bc
        u_bc = self.model(x_bc)
        bc_loss = self.equation.compute_bc_loss(self.model, x_bc, u_bc)

        total_loss = 10*pde_loss + bc_loss + electron_loss + hole_loss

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

    def _plot_solution(self):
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
        plt.close()




