"""Feed-forward neural network for binary churn classification."""
import torch.nn as nn


class ChurnNet(nn.Module):
    def __init__(self, input_dim, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        layers = []
        width = input_dim
        for _ in range(num_layers):
            layers.extend([nn.Linear(width, hidden_size), nn.ReLU(), nn.Dropout(dropout)])
            width = hidden_size
        layers.append(nn.Linear(width, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        # Return logits, not probabilities, for BCEWithLogitsLoss.
        return self.network(x)
