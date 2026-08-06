import torch
import torch.optim as optim
from src.models.shm_pinn import SHMPINN
from src.equations.shm_equation import SHMEquation
from src.data.generators.shm_data import SHMDataGenerator
import os
import numpy as np
import time
from src.training.trainer import BaseTrainer
from src.training.trainer import Trainer
import matplotlib.pyplot as plt

class SHMTrainer(BaseTrainer):
    """Trainer for Simple Harmonic Motion PINN."""
    
    def __init__(self, omega=1.0):
        """Initialize the SHM equation trainer."""
        super().__init__(
                            model=SHMPINN(),
                            equation=SHMEquation(omega=omega),
                            data_generator=SHMDataGenerator()
                        )
        self.log_progress = None  
        
        self.data_dir = "data/shm"
        self.results_dir = "results/shm"
        self.models_dir = os.path.join(self.results_dir, "models")
        self.plots_dir = os.path.join(self.results_dir, "plots")
        self.metrics_dir = os.path.join(self.results_dir, "metrics")
        
        for dir_path in [self.data_dir, self.results_dir, self.models_dir, self.plots_dir, self.metrics_dir]:
            os.makedirs(dir_path, exist_ok=True)

    def log_progress(self, epoch: int, loss: float):
        """Callback for logging training progress."""
        print(f"Epoch {epoch}: Loss = {loss:.6f}")
        
    def save_loss_history(self, epoch: int, loss: float):
        """Save loss history to file."""
        if not hasattr(self, '_loss_history'):
            self._loss_history = []
        self._loss_history.append((epoch, loss))
        np.save("results/shm/metrics/loss_history.npy", np.array(self._loss_history))
        
    def train(self, epochs=1000, lr=0.001, batch_size=32):
        """Train the model."""
        
        final_loss, training_time = super().train(epochs)
                
        self.save_model()
                        
        return final_loss, training_time

    def save_model(self):
        # Ensure directory exists
        save_dir = os.path.join("results", "shm", "models")
        os.makedirs(save_dir, exist_ok=True)
        
        model_path = os.path.join(save_dir, "model.pth")
        torch.save(self.model.state_dict(), model_path)
     
        loss_path = os.path.join(self.metrics_dir, "loss_history.npy")
        np.save(loss_path, np.array(self.loss_history))
        
        # Save training data
        #data_path = os.path.join(self.data_dir, "training_data.pt")
        #torch.save({
        #    't': torch.load(os.path.join(self.data_dir, "t.pt")),
        #    'loss_history': self.loss_history
        #}, data_path)
        
        Trainer._plot_loss_curve(self)
        self._plot_solution()

        #ADD THIS FUNCTION
        #self._plot_comparison()

    def _exact_solution(self, t):
        """Calculate the exact solution for simple harmonic motion."""
    
        #convert to numpy for calculation
        t_np = t.detach().cpu().numpy()

        A = 1.0
        B = 0.0
        omega = 1.0
        u_exact = A * np.cos(omega * t_np) + B * np.sin(omega * t_np)

        #convert back to torch tensor
        return torch.tensor(u_exact, dtype=torch.float32)

    def _plot_solution(self):
        t = torch.linspace(0, 10, 200).view(-1, 1).to(self.device)

        with torch.no_grad():
            u_pred = self.model(t)

        u_exact = self._exact_solution(t)

        t = t.cpu()
        u_pred = u_pred.cpu()
        u_exact = u_exact.cpu()

        plt.figure(figsize=(10, 6))
        plt.plot(t.numpy(), u_pred.numpy(), label="PINN Prediction")
        plt.plot(t.numpy(), u_exact.numpy(), label="Exact Solution")

        plt.xlabel("Time")
        plt.ylabel("Displacement")
        plt.title("Simple Harmonic Motion Solution")
        plt.legend()

        plt.savefig(os.path.join(self.plots_dir, "solution_comparison.png"))
        plt.close()

    def generate_plots(self):
        """Generate and save plots for visualization."""
        import matplotlib.pyplot as plt
        
        self.model.load_state_dict(torch.load("results/shm/models/model.pth"))
        self.model.eval()
        
        t_plot = self.data_generator.generate_time_points(n_points=200)
        t_tensor = torch.tensor(t_plot, dtype=torch.float32).to(self.device).view(-1, 1)
        
        with torch.no_grad():
            x_pred = self.model(t_tensor).cpu().numpy()
        
        x_exact = self.data_generator.generate_exact_solution(t_plot)
        
        plt.figure(figsize=(10, 6))
        plt.plot(t_plot, x_pred, 'b-', label='PINN Prediction')
        plt.plot(t_plot, x_exact, 'r--', label='Exact Solution')
        plt.xlabel('Time')
        plt.ylabel('Displacement')
        plt.title('SHM: PINN vs Exact Solution')
        plt.legend()
        plt.grid(True)
        plt.savefig("results/shm/plots/solution_comparison.png")
        plt.close()
        
        loss_history = np.load("results/shm/metrics/loss_history.npy")
        plt.figure(figsize=(10, 6))
        plt.semilogy(loss_history)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Loss History')
        plt.grid(True)
        plt.savefig("results/shm/plots/loss_curve.png")
        plt.close() 