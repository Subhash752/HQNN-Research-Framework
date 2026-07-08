import torch
import torch.nn as nn
class HQNN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, 128)
        self.q_layer = nn.Linear(128, 128)
        self.fc_out = nn.Linear(128, action_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        z = torch.sigmoid(self.q_layer(x))
        x = torch.sin(z * x)  # quantum-inspired modulation
        return self.fc_out(x)