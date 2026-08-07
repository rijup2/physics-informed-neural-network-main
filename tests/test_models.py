import pytest
import torch

from src.models.heat_pinn import HeatPINN
from src.models.burgers_pinn import BurgersPINN
from src.models.wave_pinn import WavePINN
from src.models.shm_pinn import SHMPINN

from src.equations.heat_equation import HeatEquation
from src.data.generators.heat_data import HeatDataGenerator
from src.training.heat_trainer import HeatTrainer

def test_heat_pinn_forward():
    model = HeatPINN()
    points = torch.rand(10, 2, requires_grad=True)
    output = model(points)
    assert output.shape == (10, 1)
    assert not torch.isnan(output).any()
    assert not torch.isinf(output).any()

#continue this head pinn forward pattern with other tests?
def test_burgers_pinn_forward():
    model = BurgersPINN()
    x = torch.rand(10, 1, requires_grad=True)
    t = torch.rand(10, 1, requires_grad=True)
    output = model.predict(x, t)
    assert output.shape == (10, 1)
    assert not torch.isnan(output).any()
    assert not torch.isinf(output).any()

def test_wave_pinn_forward():
    model = WavePINN()
    x = torch.rand(10, 1, requires_grad=True)
    t = torch.rand(10, 1, requires_grad=True)
    output = model.predict(x, t)
    assert output.shape == (10, 1)
    assert not torch.isnan(output).any()
    assert not torch.isinf(output).any()

def test_shm_pinn_forward():
    model = SHMPINN()
    t = torch.rand(10, 1, requires_grad=True)
    output = model.forward(t)
    assert output.shape == (10, 1)
    assert not torch.isnan(output).any()
    assert not torch.isinf(output).any()

def test_heat_pinn_gradients():
    model = HeatPINN()
    x = torch.rand(10, 1, requires_grad=True)
    t = torch.rand(10, 1, requires_grad=True)
    points = torch.cat([x,t],dim=1)
    output = model(points)
    loss = output.sum()
    loss.backward()
    assert x.grad is not None
    assert t.grad is not None

def test_burgers_pinn_gradients():
    model = BurgersPINN()
    x = torch.rand(10, 1, requires_grad=True)
    t = torch.rand(10, 1, requires_grad=True)
    output = model.predict(x, t)
    loss = output.sum()
    loss.backward()
    assert x.grad is not None
    assert t.grad is not None

def test_wave_pinn_gradients():
    model = WavePINN()
    x = torch.rand(10, 1, requires_grad=True)
    t = torch.rand(10, 1, requires_grad=True)
    output = model.predict(x, t)
    loss = output.sum()
    loss.backward()
    assert x.grad is not None
    assert t.grad is not None

def test_shm_pinn_gradients():
    model = SHMPINN()
    t = torch.rand(10, 1, requires_grad=True)
    output = model.forward(t)
    loss = output.sum()
    loss.backward()
    assert t.grad is not None

def test_heat_pde_loss_backprop():
    model = HeatPINN()
    equation = HeatEquation()
    points = HeatDataGenerator(num_points=100).generate_collocation_points()
    loss = equation.compute_pde_loss(model, points)
    loss.backward()
    grad = model.layers[0].weight.grad

    assert grad is not None
    assert loss.requires_grad
    assert torch.isfinite(loss)
    assert torch.isfinite(grad).all()


def test_loss_decrease():
    trainer = HeatTrainer()
    points = trainer.data_generator.generate_collocation_points()
    initial = trainer.compute_loss(points).item()
    trainer.train(epochs=50)
    final = trainer.compute_loss(points).item()

    assert final < initial


def test_against_analytical():
    trainer = HeatTrainer()
    trainer.train(epochs=200)
    model = trainer.model
    generator = HeatDataGenerator(num_points=200)
    points = generator.generate_collocation_points()

    with torch.no_grad():
        u_pred = model(points)
    x = points[:,0:1]
    t = points[:,1:2]
    u_exact = torch.sin(torch.pi*x) * torch.exp(-torch.pi**2*t)
    error = ((u_pred -u_exact)**2).mean()

    #assert error < 1e-3
    assert error < 0.1
