import torch

class PNDataGenerator:

    def __init__(self, x_range=(0, 1e-6), num_points=1000):
        self.x_range = x_range
        self.num_points = num_points

    def generate_collocation_points(self, n_points=1000):
        #based on wave_data.py
        x = (
            torch.rand(self.num_points, 1)
            * (self.x_range[1] - self.x_range[0])
            + self.x_range[0]
        )

        return x.requires_grad_(True) #makes sure derivative is taken wrt x

    def generate_boundary_points(self, num_points=100):
        #based on data_generator.py
        x_left = torch.ones(num_points, 1) * self.x_range[0]
        x_right = torch.ones(num_points, 1) * self.x_range[1]

        x = torch.cat([x_left, x_right], dim=0)

        return x.requires_grad_(True)