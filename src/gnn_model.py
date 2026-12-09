"""A small EGNN-style network that moves the hidden residues of one protein graph."""
import torch
from torch import nn

from gnn_data import EDGE_FEATURES, NODE_FEATURES

SPACING = 3.8
RBF_COUNT, RBF_MAX = 16, 20.0


def rbf(distance):
    """Describe a distance by how close it is to each of 16 reference distances."""
    centers = torch.linspace(0, RBF_MAX, RBF_COUNT, device=distance.device)
    width = RBF_MAX / (RBF_COUNT - 1)
    return torch.exp(-(((distance - centers) / width) ** 2))


def two_layers(inputs, width, outputs):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, outputs))


class Layer(nn.Module):
    """One round of message passing."""

    def __init__(self, width):
        super().__init__()
        self.message = nn.Sequential(                   # phi_e
            two_layers(2 * width + RBF_COUNT + EDGE_FEATURES, width, width), nn.SiLU())
        self.push = two_layers(width, width, 1)         # phi_x
        self.update = two_layers(2 * width, width, width)   # phi_h
        # zero output at the start: the untrained model does not move anything
        nn.init.zeros_(self.push[-1].weight)
        nn.init.zeros_(self.push[-1].bias)

    def forward(self, h, x, edge, source, target, movable):
        i, j = target, source                           # j sends a message to i
        offset = x[i] - x[j]
        distance = torch.sqrt((offset ** 2).sum(-1, keepdim=True) + 1e-8)
        m = self.message(torch.cat([h[i], h[j], rbf(distance), edge], dim=-1))

        # index_add adds each edge's value onto the row of the residue receiving it
        steps = self.push(m) * offset / (distance + 1)
        moved = torch.zeros_like(x).index_add_(0, i, steps)
        count = torch.zeros(len(x), 1, device=x.device)
        count.index_add_(0, i, torch.ones_like(distance))
        x = x + movable * moved / count.clamp(min=1)    # known residues stay put

        summed = torch.zeros_like(h).index_add_(0, i, m)
        h = h + self.update(torch.cat([h, summed], dim=-1))
        return h, x


class GapModel(nn.Module):
    def __init__(self, width=64, layers=6):
        super().__init__()
        self.embed = nn.Linear(NODE_FEATURES, width)
        self.layers = nn.ModuleList(Layer(width) for _ in range(layers))

    def forward(self, inputs):
        """Return predicted positions of all residues (centred frame)."""
        h, x = self.embed(inputs["node"]), inputs["pos"]
        movable = inputs["hidden"].unsqueeze(-1).float()
        for layer in self.layers:
            h, x = layer(h, x, inputs["edge"], inputs["source"], inputs["target"],
                         movable)
        return x


def rmsd(predicted, answer):
    return torch.sqrt(((predicted - answer) ** 2).sum(-1).mean())


def spacing_steps(x, hidden):
    """Lengths of the chain steps touching the gap, including both anchor steps."""
    idx = hidden.nonzero().squeeze(-1)
    chain = x[int(idx[0]) - 1: int(idx[-1]) + 2]
    return torch.sqrt(((chain[1:] - chain[:-1]) ** 2).sum(-1) + 1e-8)


def loss_function(x, answer, hidden, weight=1.0):
    position = ((x[hidden] - answer) ** 2).sum(-1).mean()
    spacing = ((spacing_steps(x, hidden) - SPACING) ** 2).mean()
    return position + weight * spacing
