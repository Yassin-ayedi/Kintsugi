"""Score two non-AI ways of filling a gap in ubiquitin."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from build_graph import mask_and_guess
from measure_ca import PDB_FILE, read_ca

SPACING = 3.8          # expected neighbour C-alpha distance, angstrom
MIN_APART = 4.0        # non-neighbours should not come closer than this
OUT_FILE = Path(__file__).resolve().parent.parent / "outputs" / "baselines.png"


def geometry_repair(line_guess, hidden, iterations=500, seed=0):
    """Nudge the hidden points until the chain geometry is plausible.

    It receives the straight-line guess, so it never sees a hidden true position.
    """
    pos = line_guess.copy()
    idx = np.flatnonzero(hidden)
    # A perfectly straight line has no direction to bend in, so add small noise.
    pos[idx] += np.random.default_rng(seed).normal(scale=1.0, size=(len(idx), 3))
    pairs = range(idx[0] - 1, idx[-1] + 1)         # chain steps touching the gap

    for step in range(iterations):
        # Rule 1: neighbours are SPACING apart.
        for i in pairs:
            j = i + 1
            d = pos[j] - pos[i]
            length = np.linalg.norm(d)
            fix = d * (length - SPACING) / length
            if hidden[i] and hidden[j]:            # both move half the way
                pos[i] += fix / 2
                pos[j] -= fix / 2
            elif hidden[i]:                        # only the hidden one moves
                pos[i] += fix
            else:
                pos[j] -= fix
        # Rule 2: no overlaps. Switched off at the end so rule 1 can settle.
        if step < iterations - 100:
            for i in idx:
                d = pos[i] - pos
                length = np.linalg.norm(d, axis=1)
                near = (length < MIN_APART) & (np.abs(np.arange(len(pos)) - i) > 1)
                if near.any():
                    push = d[near] * ((MIN_APART - length[near]) / length[near])[:, None]
                    pos[i] += 0.3 * push.sum(axis=0)
    return pos


def rmsd(pred, true, hidden):
    """Root mean square deviation over the hidden residues, with no re-alignment."""
    squared = np.sum((pred[hidden] - true[hidden]) ** 2, axis=1)
    return np.sqrt(squared.mean())


def run_one(xyz, start, length):
    """Hide `length` residues from array index `start`; return both predictions."""
    hidden = np.zeros(len(xyz), dtype=bool)
    hidden[start:start + length] = True
    line = mask_and_guess(xyz, hidden)
    return hidden, {"straight line": line,
                    "geometry repair": geometry_repair(line, hidden)}


def step_range(pos, hidden):
    idx = np.flatnonzero(hidden)
    steps = np.linalg.norm(np.diff(pos[idx[0] - 1: idx[-1] + 2], axis=0), axis=1)
    return steps.min(), steps.max()


def main():
    _, numbers, xyz = read_ca(PDB_FILE)

    # 1. The gap used so far: residues 41-48.
    hidden, preds = run_one(xyz, numbers.index(41), 8)
    print("residues 41-48 hidden")
    for name, pred in preds.items():
        low, high = step_range(pred, hidden)
        print(f"  {name:16s} RMSD {rmsd(pred, xyz, hidden):5.2f} A   "
              f"spacing {low:.2f} to {high:.2f} A")

    # 2. One gap proves little. Try every position, for three gap lengths.
    print("\nevery possible gap position")
    results = {}
    for length in (4, 8, 12):
        scores = {"straight line": [], "geometry repair": []}
        starts = range(1, len(xyz) - length)       # keep a known residue each side
        for start in starts:
            hidden, preds = run_one(xyz, start, length)
            for name, pred in preds.items():
                scores[name].append(rmsd(pred, xyz, hidden))
        results[length] = (np.array(numbers)[list(starts)], scores)
        line, geo = (np.array(scores[k]) for k in scores)
        print(f"  length {length:2d} ({len(line)} gaps)")
        for name, s in (("straight line", line), ("geometry repair", geo)):
            print(f"    {name:16s} mean {s.mean():5.2f}  median {np.median(s):5.2f}  "
                  f"min {s.min():5.2f}  max {s.max():5.2f}")
        print(f"    geometry repair is better on {np.sum(geo < line)} of {len(line)}")

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for ax, (length, (first, scores)) in zip(axes, results.items()):
        for name, s in scores.items():
            ax.plot(first, s, label=name)
        ax.set(title=f"gap length {length}", ylabel="RMSD (A)")
        ax.grid(alpha=0.3)
    axes[0].legend()
    axes[-1].set_xlabel("first hidden residue")
    fig.tight_layout()
    OUT_FILE.parent.mkdir(exist_ok=True)
    fig.savefig(OUT_FILE, dpi=120)
    print("\nsaved", OUT_FILE)


if __name__ == "__main__":
    main()
