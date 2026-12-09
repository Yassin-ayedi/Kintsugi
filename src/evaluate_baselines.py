"""Score both baselines on a fixed set of gaps across all processed proteins."""
import csv
import time
from pathlib import Path

import numpy as np

from baselines import SPACING, rmsd, run_one

ROOT = Path(__file__).resolve().parent.parent
PROTEINS = ROOT / "data" / "processed"
GAP_FILE = ROOT / "data" / "gaps_pilot.csv"
SCORE_FILE = ROOT / "outputs" / "baseline_scores.csv"
LENGTHS, GAPS_PER_LENGTH, SEED = (4, 8, 12), 20, 0
METHODS = ("straight line", "geometry repair")


def load_gaps():
    """Reuse the saved gap list, so every future method is tested on the same gaps."""
    if not GAP_FILE.exists():
        rng = np.random.default_rng(SEED)
        rows = []
        for path in sorted(PROTEINS.glob("*.npz")):
            n = len(np.load(path)["xyz"])
            for length in LENGTHS:
                starts = np.arange(1, n - length)      # known residue on each side
                picked = rng.choice(starts, min(GAPS_PER_LENGTH, len(starts)),
                                    replace=False)
                rows += [(path.stem, length, int(s)) for s in sorted(picked)]
        with GAP_FILE.open("w", newline="") as f:
            csv.writer(f).writerows([("entry", "length", "start_index"), *rows])
    with GAP_FILE.open(newline="") as f:
        return [(r["entry"], int(r["length"]), int(r["start_index"]))
                for r in csv.DictReader(f)]


def spacing_error(pos, hidden):
    """Average distance from 3.8 A over the chain steps touching the gap."""
    idx = np.flatnonzero(hidden)
    steps = np.linalg.norm(np.diff(pos[idx[0] - 1: idx[-1] + 2], axis=0), axis=1)
    return np.abs(steps - SPACING).mean()


def main():
    gaps = load_gaps()
    coords, rows, began = {}, [], time.time()
    for entry, length, start in gaps:
        if entry not in coords:
            coords[entry] = np.load(PROTEINS / f"{entry}.npz")["xyz"].astype(float)
        xyz = coords[entry]
        hidden, preds = run_one(xyz, start, length)
        row = {"entry": entry, "length": length, "start_index": start}
        for name, pred in preds.items():
            row[f"{name} rmsd"] = rmsd(pred, xyz, hidden)
            row[f"{name} spacing error"] = spacing_error(pred, hidden)
        rows.append(row)

    SCORE_FILE.parent.mkdir(exist_ok=True)
    with SCORE_FILE.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"proteins: {len(coords)}   gaps: {len(rows)}   "
          f"time: {time.time() - began:.0f} s")
    for length in LENGTHS:
        group = [r for r in rows if r["length"] == length]
        entries = sorted({r["entry"] for r in group})
        print(f"\ngap length {length}: {len(group)} gaps, {len(entries)} proteins")
        print("  method            mean*  median   spread*  spacing error")
        per_protein = {}
        for name in METHODS:
            # average inside each protein first, so every protein weighs the same
            means = np.array([np.mean([r[f"{name} rmsd"] for r in group
                                       if r["entry"] == e]) for e in entries])
            per_protein[name] = means
            scores = [r[f"{name} rmsd"] for r in group]
            error = np.mean([r[f"{name} spacing error"] for r in group])
            print(f"  {name:16s} {means.mean():5.2f}  {np.median(scores):6.2f}  "
                  f"{means.std():7.2f}  {error:13.2f}")
        wins = sum(r["geometry repair rmsd"] < r["straight line rmsd"] for r in group)
        better = np.sum(per_protein["geometry repair"] < per_protein["straight line"])
        print(f"  geometry repair wins {wins} of {len(group)} gaps; "
              f"better on average for {better} of {len(entries)} proteins")
    print("\n* mean and spread (standard deviation) of the per-protein averages")
    print("saved", SCORE_FILE)


if __name__ == "__main__":
    main()
