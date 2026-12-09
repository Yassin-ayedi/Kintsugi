"""Turn a protein and a gap into what the GNN is allowed to see, plus the answer."""
import numpy as np
import torch

from build_graph import CUTOFF, GUESSED, SEQUENCE, SPATIAL, mask_and_guess
from load_neo4j import PROTEINS

AMINO_ACIDS = ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
               "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"]
NODE_FEATURES = len(AMINO_ACIDS) + 3
EDGE_FEATURES = 6                     # 3 for chain separation + 3 for edge type
MAX_SEPARATION, LONGEST_GAP = 32, 12


def load_protein(entry):
    """Coordinates (N x 3) and amino-acid numbers (N) of one processed protein."""
    data = np.load(PROTEINS / f"{entry}.npz")
    types = np.array([AMINO_ACIDS.index(name) for name in data["residues"]])
    return data["xyz"].astype(float), types


def fast_graph(pos, hidden, cutoff=CUTOFF):
    """The same rules as build_graph, computed on whole arrays instead of loops."""
    i, j = np.triu_indices(len(pos), k=1)              # each pair once, i < j
    dist = np.linalg.norm(pos[i] - pos[j], axis=1)
    keep = (j == i + 1) | (dist < cutoff)
    i, j, dist = i[keep], j[keep], dist[keep]
    kinds = np.where(hidden[i] | hidden[j], GUESSED, SPATIAL)
    kinds[j == i + 1] = SEQUENCE
    return np.stack([i, j], axis=1), kinds, dist


def build_inputs(known, types, hidden):
    """Everything the model receives.

    `known` holds NaN at the hidden residues: the answer is not available here.
    """
    assert np.isnan(known[hidden]).all(), "hidden coordinates were not erased"
    pos = mask_and_guess(known, hidden)                # straight-line start
    edges, kinds, _ = fast_graph(pos, hidden)
    center = pos[~hidden].mean(axis=0)                 # known residues only

    n, idx = len(pos), np.flatnonzero(hidden)
    length = len(idx)
    node = np.zeros((n, NODE_FEATURES), dtype=np.float32)
    node[np.arange(n), types] = 1                      # which amino acid
    node[:, 20] = hidden
    node[idx, 21] = np.arange(1, length + 1) / (length + 1)    # place in the gap
    node[idx, 22] = length / LONGEST_GAP

    # messages travel both ways, so every edge appears in both directions
    source = np.r_[edges[:, 0], edges[:, 1]]
    target = np.r_[edges[:, 1], edges[:, 0]]
    kind = np.r_[kinds, kinds]
    sep = np.clip(source - target, -MAX_SEPARATION, MAX_SEPARATION)
    edge = np.zeros((len(source), EDGE_FEATURES), dtype=np.float32)
    edge[:, 0] = np.sign(sep)                          # earlier or later in chain
    edge[:, 1] = np.abs(sep) / MAX_SEPARATION
    edge[:, 2] = 1 / np.abs(sep)                       # large for close neighbours
    edge[np.arange(len(source)), 3 + kind] = 1

    return {"node": torch.from_numpy(node),
            "edge": torch.from_numpy(edge),
            "source": torch.from_numpy(source),
            "target": torch.from_numpy(target),
            "pos": torch.from_numpy((pos - center).astype(np.float32)),
            "hidden": torch.from_numpy(hidden.copy()),
            "center": torch.from_numpy(center.astype(np.float32))}


def make_example(xyz, types, start, length):
    """Hide a gap. Returns (model inputs, true hidden positions in the same frame)."""
    hidden = np.zeros(len(xyz), dtype=bool)
    hidden[start:start + length] = True
    known = xyz.copy()
    known[hidden] = np.nan
    inputs = build_inputs(known, types, hidden)
    answer = torch.from_numpy(xyz[hidden].astype(np.float32)) - inputs["center"]
    return inputs, answer


def to_device(inputs, device):
    return {name: value.to(device) for name, value in inputs.items()}
