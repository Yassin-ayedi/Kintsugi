"""The Explorer must show exactly the model that was scored, and refuse the test set.

  python src/check_explorer.py        the interface must be running
"""
import json
import urllib.error
import urllib.request

import numpy as np

from evaluate_baselines import GAP_FILE, SCORE_FILE
from make_split import SPLIT_FILE, read
from project_data import finished_runs

BASE = "http://127.0.0.1:8765"


def get(path, host=None):
    """Return (status, parsed body or None)."""
    request = urllib.request.Request(BASE + path, headers={"Host": host} if host else {})
    try:
        with urllib.request.urlopen(request, timeout=120) as reply:
            return reply.status, json.load(reply)
    except urllib.error.HTTPError as error:
        try:
            return error.code, json.load(error)
        except ValueError:
            return error.code, None


def key(row):
    return row["entry"], int(row["length"]), int(row["start_index"])


def main():
    split = {r["entry"]: r["split"] for r in read(SPLIT_FILE)}
    baseline = {key(r): r for r in read(SCORE_FILE)}
    runs = {config["settings"]["seed"]: run for run, config in finished_runs()}
    saved = {seed: {key(r): r for r in read(run / "validation_scores.csv")}
             for seed, run in runs.items()}
    preview = json.loads((runs[0] / "preview.json").read_text(encoding="utf-8"))
    chosen = [(g["entry"], g["length"], g["start_index"]) for g in preview["gaps"]]
    rows = [key(g) for g in read(GAP_FILE) if split[g["entry"]] == "validation"]
    rng = np.random.default_rng(11)
    chosen += [rows[i] for i in rng.choice(len(rows), 20, replace=False)]

    worst = {"model": 0.0, "model spacing": 0.0, "straight line": 0.0,
             "geometry repair": 0.0, "shown coordinates": 0.0}
    requests = 0
    for entry, length, start in chosen:
        for seed in sorted(runs):
            status, r = get(f"/api/predict?entry={entry}&start={start}"
                            f"&length={length}&seed={seed}")
            assert status == 200, (status, r)
            requests += 1
            row, base = saved[seed][entry, length, start], baseline[entry, length, start]
            pairs = {
                "model": (r["scores"]["model"]["rmsd"], row["egnn rmsd"]),
                "model spacing": (r["scores"]["model"]["spacing"],
                                  row["egnn spacing error"]),
                "straight line": (r["scores"]["straight line"]["rmsd"],
                                  base["straight line rmsd"]),
                "geometry repair": (r["scores"]["geometry repair"]["rmsd"],
                                    base["geometry repair rmsd"])}
            for name, (shown, stored) in pairs.items():
                worst[name] = max(worst[name], abs(shown - float(stored)))
            truth = np.array(r["truth"])[r["hidden"]]
            drawn = np.sqrt(((np.array(r["prediction"]) - truth) ** 2).sum(-1).mean())
            worst["shown coordinates"] = max(worst["shown coordinates"],
                                             abs(drawn - r["rmsd"]))
    print(f"{requests} predictions: {len(chosen)} validation regions x {len(runs)} seeds")
    limits = {"shown coordinates": 2e-3}               # coordinates are sent rounded
    for name, value in worst.items():
        ok = value < limits.get(name, 1e-4)
        print(f"{'PASS' if ok else 'FAIL'}  {name:18s} largest difference from the "
              f"saved scores {value:.1e} A")

    test_entry = sorted(e for e in split if split[e] == "test")[0]
    ours = chosen[0][0]
    count = len(get(f"/api/protein?entry={ours}")[1]["sequence"])
    refusals = [
        ("test protein details", f"/api/protein?entry={test_entry}", 403, None),
        ("test protein prediction",
         f"/api/predict?entry={test_entry}&start=5&length=8&seed=0", 403, None),
        ("unknown protein", "/api/protein?entry=ZZZZ", 404, None),
        ("path in the name", "/api/protein?entry=../split", 404, None),
        ("length 20", f"/api/predict?entry={ours}&start=5&length=20&seed=0", 400, None),
        ("region at the start", f"/api/predict?entry={ours}&start=0&length=8&seed=0",
         400, None),
        ("region at the end",
         f"/api/predict?entry={ours}&start={count - 8}&length=8&seed=0", 400, None),
        ("unknown seed", f"/api/predict?entry={ours}&start=5&length=8&seed=9", 400, None),
        ("not a number", f"/api/predict?entry={ours}&start=x&length=8&seed=0", 400, None),
        ("foreign host name", "/api/runs", 403, "example.test:8765"),
    ]
    for name, path, expected, host in refusals:
        status = get(path, host)[0]
        print(f"{'PASS' if status == expected else 'FAIL'}  refused: {name:24s} "
              f"status {status}")
    status, listed = get("/api/runs")
    print(f"{'PASS' if status == 200 and len(listed) == 3 else 'FAIL'}  training runs "
          f"listed: {', '.join(listed)}")


if __name__ == "__main__":
    main()
