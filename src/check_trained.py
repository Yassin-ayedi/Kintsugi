"""Re-test a TRAINED model on every validation region, one graph at a time on the CPU.

  python src/check_trained.py egnn-v1_seed0

1. scores computed this separate way match the ones saved during training
2. scrambling the true hidden positions changes nothing (no leakage)
3. rotating and shifting the input moves the prediction the same way
It also counts close contacts (truth shown for comparison) and splits the result
by fold overlap.
The test proteins are not loaded.
"""
import json
import sys

import numpy as np
import torch

from evaluate_baselines import GAP_FILE
from gnn_data import load_protein, make_example
from gnn_model import GapModel, rmsd
from make_split import SPLIT_FILE, read
from train_gnn import RUNS

CLOSE = 4.0          # A; residues that are not chain neighbours stay further apart


KINDS = ("any", "2 apart", "3+ apart", "with hidden", "with known", "3+ & known")


def close_contacts(positions, hidden):
    """For each hidden residue: closer than CLOSE to a non-neighbour, split two ways.

    "2 apart" mostly means a squashed chain. The columns overlap: "with known" also
    counts short steps next to the gap ends. "3+ & known" is the clearest sign of
    the hidden stretch bumping into the rest of the protein.
    """
    idx = np.flatnonzero(hidden)
    distance = np.linalg.norm(positions[idx][:, None] - positions[None], axis=-1)
    separation = np.abs(idx[:, None] - np.arange(len(positions))[None])
    close = (distance < CLOSE) & (separation >= 2)
    chosen = {"any": close, "2 apart": close & (separation == 2),
              "3+ apart": close & (separation >= 3),
              "with hidden": close & hidden[None], "with known": close & ~hidden[None],
              "3+ & known": close & (separation >= 3) & ~hidden[None]}
    return {kind: chosen[kind].any(axis=1) for kind in KINDS}


def main():
    run = RUNS / sys.argv[1]
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    settings = config["settings"]
    best = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    model = GapModel(settings["width"], settings["layers"])
    model.load_state_dict(best["model"])
    model.eval()
    validation = {r["entry"] for r in read(SPLIT_FILE) if r["split"] == "validation"}
    saved = {(r["entry"], int(r["length"]), int(r["start_index"])):
             float(r["egnn rmsd"]) for r in read(run / "validation_scores.csv")}

    rng = np.random.default_rng(7)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1                                  # a rotation, not a mirror
    shift = np.array([15.0, -9.0, 22.0])

    score_gap = leak = turn = 0.0
    same_inputs, moved, count = True, [], 0
    contacts = {name: dict.fromkeys(("regions", *KINDS), 0)
                for name in ("truth", "straight line", "model")}
    residues = 0
    by_protein = {e: {"model": {4: [], 8: [], 12: []}, "line": {4: [], 8: [], 12: []}}
                  for e in validation}
    for g in read(GAP_FILE):
        if g["entry"] not in validation:
            continue
        key = (g["entry"], int(g["length"]), int(g["start_index"]))
        xyz, types = load_protein(key[0])
        start, length = key[2], key[1]
        fake = xyz.copy()
        fake[start:start + length] = rng.normal(scale=100, size=(length, 3))
        real, answer = make_example(xyz, types, start, length)
        scrambled, _ = make_example(fake, types, start, length)
        turned, _ = make_example(xyz @ q.T + shift, types, start, length)
        same_inputs &= all(torch.equal(real[k], scrambled[k]) for k in real)
        with torch.no_grad():
            out, out_fake, out_turned = model(real), model(scrambled), model(turned)
        hidden = real["hidden"]
        score_gap = max(score_gap, abs(rmsd(out[hidden], answer).item() - saved[key]))
        leak = max(leak, (out - out_fake).abs().max().item())
        expected = (out + real["center"]).numpy() @ q.T + shift
        turn = max(turn, np.abs((out_turned + turned["center"]).numpy()
                                - expected).max())
        moved.append((out - real["pos"])[hidden].norm(dim=-1).mean().item())
        count += 1
        mask = hidden.numpy()
        for name, values in (("truth", answer), ("straight line", real["pos"][hidden]),
                             ("model", out[hidden])):
            full = real["pos"].numpy().astype(float)
            full[mask] = values.numpy()
            flagged = close_contacts(full, mask)
            contacts[name]["regions"] += bool(flagged["any"].any())
            for kind in KINDS:
                contacts[name][kind] += int(flagged[kind].sum())
        residues += length
        by_protein[key[0]]["model"][length].append(rmsd(out[hidden], answer).item())
        by_protein[key[0]]["line"][length].append(
            rmsd(real["pos"][hidden], answer).item())

    print(f"{run.name}: best checkpoint, step {best['step']}, "
          f"{count} validation regions, CPU")
    print(f"{'PASS' if score_gap < 1e-3 else 'FAIL'}  scores match the saved ones: "
          f"largest difference {score_gap:.1e} A")
    print(f"{'PASS' if same_inputs and leak == 0 else 'FAIL'}  scrambled hidden truth: "
          f"inputs identical {same_inputs}, output difference {leak}")
    print(f"{'PASS' if turn < 1e-2 else 'FAIL'}  rotation and shift: "
          f"largest difference {turn:.1e} A")
    print(f"hidden residues move {np.mean(moved):.2f} A on average from the "
          "straight line")

    print(f"\nclose contacts (< {CLOSE} A to a residue that is not a chain neighbour)")
    print("  % of hidden residues; one residue can appear in several columns")
    print(f"  {'':14s} regions     " + "  ".join(f"{k:>11s}" for k in KINDS))
    for name, found in contacts.items():
        print(f"  {name:14s} {found['regions']:3d} of {count}  " + "  ".join(
            f"{100 * found[k] / residues:11.1f}" for k in KINDS))

    flags = {x["entry"]: x["flags"] for x in config["samples"]}

    def group_of(entry):
        if "no fold label" in flags[entry]:
            return "no fold label"
        return "shares a fold" if "shared fold" in flags[entry] else "no shared fold"

    print("\nby fold overlap with the training proteins (RMSD A, model / line)")
    print("  group            proteins   4 hidden      8 hidden      12 hidden")
    for group in ("no shared fold", "no fold label", "shares a fold"):
        members = sorted(e for e in validation if group_of(e) == group)
        cells = []
        for n in (4, 8, 12):
            model_mean = np.mean([np.mean(by_protein[e]["model"][n]) for e in members])
            line_mean = np.mean([np.mean(by_protein[e]["line"][n]) for e in members])
            cells.append(f"{model_mean:4.2f} / {line_mean:4.2f}")
        label = " ".join(members) if len(members) == 1 else f"{len(members)} proteins"
        print(f"  {group:16s} {label:10s} " + "   ".join(cells))

    # the same results as a file, for the project interface
    report = {"run": run.name, "step": best["step"], "regions": count,
              "hidden_residues": residues,
              "checks": {
                  "scores reproduced": [bool(score_gap < 1e-3), float(score_gap)],
                  "hidden truth scrambled": [bool(same_inputs and leak == 0),
                                             float(leak)],
                  "rotation and shift": [bool(turn < 1e-2), float(turn)]},
              "contacts": contacts}
    (run / "checks.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("saved checks.json")


if __name__ == "__main__":
    main()
