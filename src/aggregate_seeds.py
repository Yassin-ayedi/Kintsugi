"""Combine the finished seeds and compare them with both baselines, on validation.

  python src/aggregate_seeds.py          reads outputs/runs/egnn-v1_seed*/
"""
import json

import numpy as np

from evaluate_baselines import SCORE_FILE
from load_neo4j import ROOT
from make_split import SPLIT_FILE, read

RUNS = ROOT / "outputs" / "runs"
SUMMARY = ROOT / "outputs" / "seed_summary.json"
LENGTHS = (4, 8, 12)
TIE = 0.005


def key(row):
    return row["entry"], int(row["length"]), int(row["start_index"])


def finished_runs():
    found = []
    for run in sorted(RUNS.glob("egnn-v1_seed*")):
        status = json.loads((run / "status.json").read_text(encoding="utf-8"))
        if status["phase"] == "finished":
            config = json.loads((run / "config.json").read_text(encoding="utf-8"))
            found.append((run, config))
    return found


def per_protein(scores, entries, length, column):
    """Mean over each protein's regions of one length."""
    return np.array([np.mean([v[column] for k, v in scores.items()
                              if k[0] == e and k[1] == length]) for e in entries])


def main():
    validation = sorted(r["entry"] for r in read(SPLIT_FILE)
                        if r["split"] == "validation")
    baseline = {key(r): r for r in read(SCORE_FILE) if r["entry"] in validation}
    methods = {}
    for name in ("straight line", "geometry repair"):
        methods[name] = {k: (float(r[f"{name} rmsd"]),
                             float(r[f"{name} spacing error"]))
                         for k, r in baseline.items()}
    runs = finished_runs()
    if not runs:
        raise SystemExit("no finished run yet")
    same = [{k: v for k, v in c["settings"].items() if k != "seed"} for _, c in runs]
    assert all(s == same[0] for s in same), "the seeds used different settings"
    seeds = {}
    for run, config in runs:
        scores = {key(r): (float(r["egnn rmsd"]), float(r["egnn spacing error"]))
                  for r in read(run / "validation_scores.csv")}
        assert scores.keys() == baseline.keys(), f"{run.name}: different regions"
        seeds[config["settings"]["seed"]] = scores

    def mean_of(scores, length, column):
        return per_protein(scores, validation, length, column).mean()

    def spread(values):
        if len(values) == 1:
            return f"{values[0]:5.2f}"
        return f"{np.mean(values):5.2f} +/- {np.std(values, ddof=1):.2f}"

    print(f"VALIDATION, {len(validation)} proteins, {len(baseline)} regions, "
          f"{len(seeds)} seed(s): {', '.join(map(str, seeds))}. Preliminary.")
    print("mean of per-protein means; +/- is the standard deviation across seeds\n")
    print("RMSD (A), lower is better")
    print("  hidden   straight line   geometry repair   model             per seed")
    for n in LENGTHS:
        model = [mean_of(s, n, 0) for s in seeds.values()]
        print(f"  {n:6d}   {mean_of(methods['straight line'], n, 0):13.2f}   "
              f"{mean_of(methods['geometry repair'], n, 0):15.2f}   "
              f"{spread(model):16s}  {' '.join(f'{v:.2f}' for v in model)}")
    print("\nspacing error (A from 3.8 per chain step), lower is better")
    print("  hidden   straight line   geometry repair   model")
    for n in LENGTHS:
        model = [mean_of(s, n, 1) for s in seeds.values()]
        print(f"  {n:6d}   {mean_of(methods['straight line'], n, 1):13.2f}   "
              f"{mean_of(methods['geometry repair'], n, 1):15.2f}   {spread(model)}")
    print("\nproteins where the model beats the straight line (all lengths together)")
    line_each = np.mean([per_protein(methods["straight line"], validation, n, 0)
                         for n in LENGTHS], axis=0)
    for seed, scores in seeds.items():
        model_each = np.mean([per_protein(scores, validation, n, 0)
                              for n in LENGTHS], axis=0)
        print(f"  seed {seed}: {int(np.sum(model_each < line_each - TIE))} of "
              f"{len(validation)}")
    print("\n1W66, the only labelled validation protein sharing no fold with training")
    print("  hidden   straight line   model")
    for n in LENGTHS:
        model = [per_protein(s, ["1W66"], n, 0)[0] for s in seeds.values()]
        line = per_protein(methods["straight line"], ["1W66"], n, 0)[0]
        print(f"  {n:6d}   {line:13.2f}   {spread(model)}")
    write_summary(validation, len(baseline), methods, seeds, runs, mean_of)


def write_summary(validation, regions, methods, seeds, runs, mean_of):
    """The same comparison as a file, for the project interface."""
    def deviation(values):
        return float(np.std(values, ddof=1)) if len(values) > 1 else None

    table = {}
    for name, scores in methods.items():
        table[name] = {str(n): {"rmsd": float(mean_of(scores, n, 0)),
                                "spacing": float(mean_of(scores, n, 1))}
                       for n in LENGTHS}
    table["model"] = {}
    for n in LENGTHS:
        rmsd = [float(mean_of(s, n, 0)) for s in seeds.values()]
        spacing = [float(mean_of(s, n, 1)) for s in seeds.values()]
        table["model"][str(n)] = {
            "rmsd": float(np.mean(rmsd)), "rmsd_sd": deviation(rmsd),
            "spacing": float(np.mean(spacing)), "spacing_sd": deviation(spacing),
            "per_seed": rmsd}
    flags = {s["entry"]: s["flags"] for s in runs[0][1]["samples"]}
    proteins = {}
    for entry in validation:
        proteins[entry] = {"flags": flags[entry]}
        for n in LENGTHS:
            proteins[entry][str(n)] = {
                "line": float(per_protein(methods["straight line"], [entry], n, 0)[0]),
                "repair": float(per_protein(methods["geometry repair"], [entry], n, 0)[0]),
                "model": float(np.mean([per_protein(s, [entry], n, 0)[0]
                                        for s in seeds.values()]))}
    selection = []
    for run, config in runs:
        rows = [json.loads(x) for x in
                (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
        best = [r for r in rows if r["best"]][-1]
        selection.append({"seed": config["settings"]["seed"], "best_step": best["step"],
                          "best_score": best["score"], "final_step": rows[-1]["step"],
                          "final_score": rows[-1]["score"]})
    line_each = np.mean([per_protein(methods["straight line"], validation, n, 0)
                         for n in LENGTHS], axis=0)
    better = {}
    for seed, scores in seeds.items():
        model_each = np.mean([per_protein(scores, validation, n, 0)
                              for n in LENGTHS], axis=0)
        better[str(seed)] = int(np.sum(model_each < line_each - TIE))
    SUMMARY.write_text(json.dumps(
        {"validation_proteins": validation, "regions": regions, "seeds": list(seeds),
         "methods": table, "proteins": proteins, "better_than_line": better,
         "selection": selection}, indent=1), encoding="utf-8")
    print(f"\nsaved {SUMMARY.name}")


if __name__ == "__main__":
    main()
