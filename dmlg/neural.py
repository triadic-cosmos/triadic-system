# neural.py
import torch
import torch.nn as nn
import torch.nn.functional as F

# Predictor MLP
class NeuralNetwork(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

        self.opt = torch.optim.Adam(self.parameters(), lr=1e-3)

    def forward(self, x):
        return self.fc2(F.silu(self.fc1(x)))        

    # ------------------------------------------------------------
    # Network Merging
    # ------------------------------------------------------------
    
    @staticmethod
    def merge(
        models: list["NeuralNetwork"],
        weights: list[float]
    ) -> "NeuralNetwork":

        if len(models) < 2:
            raise ValueError("At least two models are needed")

        if len(models) != len(weights):
            raise ValueError("Number of models and weights must match")

        total = sum(weights)
        if total == 0:
            raise ValueError("Weights sum to zero")

        # Normalize weights
        weights = [w / total for w in weights]

        # Architecture check
        first = models[0]

        for m in models[1:]:
            if (
                m.input_size != first.input_size
                or m.hidden_size != first.hidden_size
                or m.output_size != first.output_size
            ):
                raise ValueError(
                    "All models must have identical architecture"
                )

        merged = NeuralNetwork(
            first.input_size,
            first.hidden_size,
            first.output_size
        )

        with torch.no_grad():

            merged_state = merged.state_dict()

            for key in merged_state.keys():

                merged_state[key] = sum(
                    w * model.state_dict()[key]
                    for w, model in zip(weights, models)
                )

            merged.load_state_dict(merged_state)

        return merged
