"""from src.training.pn_junction_trainer import PNJunctionTrainer
from src.data.boundary_conditions.bc_pn_junction import pn_boundary_condition
import torch

trainer = PNJunctionTrainer()

loss, training_time = trainer.train(
    epochs=2000,
    lr=0.0001,
    batch_size=32
)

print(loss)
print(training_time)

x = torch.linspace(0, trainer.equation.L, 200).view(-1,1)
x.requires_grad_(True)

u = trainer.model(x)

bc = pn_boundary_condition(x)

print("Left boundary predicted:")
print("phi = ", u[0,0].item())
print("n = ", u[0,1].item())
print("p = ", u[0,2].item())
print("Expected: ")
print("phi = ", bc["phi_left"])
print("n = ", bc["n_left"])
print("p = ", bc["p_left"])


print("Righ boundary predicted:")
print("phi = ", u[-1,0].item())
print("n = ", u[-1,1].item())
print("p = ", u[-1,2].item())
print("Expected: ")
print("phi = ", bc["phi_right"])
print("n = ", bc["n_right"])
print("p = ", bc["p_right"])

phi = u[:,0:1]
phi_x = torch.autograd.grad(phi.sum(), x)[0]

E = -phi_x

print("E(0)= ", E[0].item())
print("E(L)=", E[-1].item())"""
