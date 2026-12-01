"""Fixed CNN architecture exposed to the manual editor. No training code."""
import torch
from torch import nn


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 3)
        self.conv2 = nn.Conv2d(8, 16, 3)
        self.head = nn.Linear(400, 10)

    def activations(self, x):
        a = nn.functional.max_pool2d(torch.relu(self.conv1(x)), 2)
        b = nn.functional.max_pool2d(torch.relu(self.conv2(a)), 2)
        return a, b, self.head(b.flatten(1))

    def forward(self, x):
        return self.activations(x)[-1]


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = SmallCNN()
    reference = model.state_dict()
    if state.keys() != reference.keys():
        raise ValueError("Wrong checkpoint keys")
    for k, v in state.items():
        if v.shape != reference[k].shape or v.dtype != torch.float32 or not torch.isfinite(v).all():
            raise ValueError(f"Invalid checkpoint tensor {k}")
    model.load_state_dict(state)
    model.requires_grad_(False)
    return model.eval()
