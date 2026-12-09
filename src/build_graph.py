"""Hide part of ubiquitin, build the residue graph without leaking, and draw it."""
import sys
from pathlib import Path

import matplotlib

if "--show" not in sys.argv:
    matplotlib.use("Agg")              # draw straight to a file, no window
import matplotlib.pyplot as plt
import numpy as np

from measure_ca import PDB_FILE, read_ca

GAP_START, GAP_END = 41, 48            # residue numbers hidden, both included
CUTOFF = 8.0                           # angstrom
OUT_FILE = Path(__file__).resolve().parent.parent / "outputs" / "ubiquitin_graph.png"

# edge types
SEQUENCE, SPATIAL, GUESSED = 0, 1, 2
STYLE = {SEQUENCE: ("black", 2.0, "sequence"),
         SPATIAL: ("tab:blue", 0.6, "spatial (known positions)"),
         GUESSED: ("tab:orange", 0.8, "spatial (from guessed positions)")}


def mask_and_guess(xyz, hidden):
    """Erase the hidden coordinates, then place them on a straight line."""
    guess = xyz.copy()
    guess[hidden] = np.nan             # the true values are gone from here on
    idx = np.flatnonzero(hidden)
    before, after = idx[0] - 1, idx[-1] + 1
    t = (idx - before) / (after - before)          # 0..1 along the gap
    guess[idx] = (1 - t)[:, None] * guess[before] + t[:, None] * guess[after]
    return guess


def build_graph(pos, hidden, cutoff):
    """pos holds known coordinates and guesses only, never hidden true ones.

    Returns edges (E x 2), edge types (E) and edge lengths (E).
    """
    n = len(pos)
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    edges, kinds, lengths = [], [], []
    for i in range(n):
        for j in range(i + 1, n):      # each pair once
            if j == i + 1:
                kind = SEQUENCE
            elif dist[i, j] < cutoff:
                kind = GUESSED if hidden[i] or hidden[j] else SPATIAL
            else:
                continue
            edges.append((i, j))
            kinds.append(kind)
            lengths.append(dist[i, j])
    return np.array(edges), np.array(kinds), np.array(lengths)


def draw(xyz, pos, hidden, edges, kinds):
    fig = plt.figure(figsize=(13, 6))

    # left: the graph in 3D
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    for kind, (colour, width, label) in STYLE.items():
        for k, (i, j) in enumerate(edges[kinds == kind]):
            ax.plot(*pos[[i, j]].T, color=colour, linewidth=width,
                    label=label if k == 0 else None)
    ax.scatter(*pos[~hidden].T, color="tab:blue", s=25, label="known residue")
    ax.scatter(*pos[hidden].T, color="tab:orange", s=45, label="hidden (guessed)")
    idx = np.flatnonzero(hidden)
    ax.plot(*xyz[idx[0] - 1: idx[-1] + 2].T, color="tab:red", linestyle=":",
            label="true shape (not in graph)")
    for i in (0, len(pos) - 1, idx[0] - 1, idx[-1] + 1):
        ax.text(*pos[i], str(i + 1))
    ax.set_title(f"Graph with residues {GAP_START}-{GAP_END} hidden")
    ax.set_box_aspect(np.ptp(pos, axis=0))     # same scale on all three axes
    ax.legend(loc="upper left", fontsize=8)

    # right: the same edges as a 76 x 76 table
    ax2 = fig.add_subplot(1, 2, 2)
    for kind, (colour, _, label) in STYLE.items():
        e = edges[kinds == kind] + 1           # residue numbers start at 1
        ax2.scatter(np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]],
                    color=colour, s=7, marker="s", label=label)
    ax2.axvspan(GAP_START - 0.5, GAP_END + 0.5, color="tab:orange", alpha=0.12)
    ax2.axhspan(GAP_START - 0.5, GAP_END + 0.5, color="tab:orange", alpha=0.12)
    ax2.set(xlabel="residue", ylabel="residue", aspect="equal",
            title="Adjacency matrix: a dot means an edge")
    ax2.invert_yaxis()

    fig.tight_layout()
    OUT_FILE.parent.mkdir(exist_ok=True)
    fig.savefig(OUT_FILE, dpi=130)


def main():
    _, numbers, xyz = read_ca(PDB_FILE)
    numbers = np.array(numbers)
    hidden = (numbers >= GAP_START) & (numbers <= GAP_END)

    pos = mask_and_guess(xyz, hidden)
    edges, kinds, lengths = build_graph(pos, hidden, CUTOFF)

    print(f"nodes: {len(pos)}  hidden: {hidden.sum()}  cutoff: {CUTOFF} A")
    for kind, (_, _, label) in STYLE.items():
        print(f"  {label:34s} {np.sum(kinds == kind):4d} edges")
    print(f"  {'total':34s} {len(edges):4d} edges")

    # Leakage test: scramble the true hidden positions. Nothing may change.
    fake = xyz.copy()
    fake[hidden] = np.random.default_rng(0).normal(scale=100, size=(hidden.sum(), 3))
    e2, k2, l2 = build_graph(mask_and_guess(fake, hidden), hidden, CUTOFF)
    same = (np.array_equal(edges, e2) and np.array_equal(kinds, k2)
            and np.allclose(lengths, l2))
    print("leakage test:", "PASS" if same else "FAIL")

    # For comparison only: how many real contacts of hidden residues we withhold.
    true_e, true_k, _ = build_graph(xyz, hidden, CUTOFF)
    real = {tuple(e) for e in true_e[true_k == GUESSED]}
    ours = {tuple(e) for e in edges[kinds == GUESSED]}
    print(f"true contacts touching the gap: {len(real)}  "
          f"guessed: {len(ours)}  correct guesses: {len(real & ours)}")

    draw(xyz, pos, hidden, edges, kinds)
    print("saved", OUT_FILE)
    if "--show" in sys.argv:
        plt.show()


if __name__ == "__main__":
    main()
