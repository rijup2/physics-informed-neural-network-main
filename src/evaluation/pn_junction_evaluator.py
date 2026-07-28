import torch

class PNEvaluator:

    def __init__(self, model):
        self.model = model

    def evaluate(self, x):
        self.model.eval()
        with torch.no_grad():
            return self.model.predict(x)