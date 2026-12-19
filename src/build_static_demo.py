"""Precompute the Explorer's answers so the interface can run as a static web page.

  python src/build_static_demo.py pack 0       model seed 0: every validation protein,
                                               start position and length 4 to 12
  python src/build_static_demo.py pages        the other pages' data and the web files

Output goes to ../hf-kintsugi-static (next to the project). Only validation
proteins are included; the test proteins are never read. The numbers come from
the same explorer_model.predict that the live interface uses.
"""
import json
import os
import shutil
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import explorer_model  # noqa: E402
import project_data  # noqa: E402
from serve_app import RUNS, api, read_metrics, run_data, run_ids  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT.parent / "hf-kintsugi-static"
LENGTHS = tuple(range(4, 13))          # every length the interface offers
SHARED = ("entry", "split", "seq_ids", "sequence", "structure", "truth")


def validation():
    return [p["entry"] for p in project_data.proteins() if p["split"] == "validation"]


def pack(seed):
    (OUT / "data" / "predict").mkdir(parents=True, exist_ok=True)
    for entry in validation():
        count = len(project_data.protein(entry)["seq_ids"])
        for length in LENGTHS:
            path = OUT / "data" / "predict" / f"{entry}_{length}_{seed}.json"
            if path.exists():
                continue
            regions = {}
            for start in range(1, count - length):
                r = explorer_model.predict(entry, start, length, seed)
                regions[start] = {k: v for k, v in r.items() if k not in SHARED}
            path = OUT / "data" / "predict" / f"{entry}_{length}_{seed}.json"
            path.write_text(json.dumps(regions, separators=(",", ":")), encoding="utf-8")
        print(entry, seed, "done", flush=True)


def pages():
    data = OUT / "data"
    data.mkdir(parents=True, exist_ok=True)

    def save(name, value):
        (data / name).write_text(json.dumps(value, separators=(",", ":")), encoding="utf-8")

    keep = set(validation())
    listing = api("/api/proteins", {})
    listing["proteins"] = [p for p in listing["proteins"] if p["entry"] in keep]
    save("proteins.json", listing)
    for entry in keep:
        save(f"protein_{entry}.json", api("/api/protein", {"entry": [entry]}))
    for name in ("overview", "results", "database"):
        save(f"{name}.json", api(f"/api/{name}", {}))
    save("runs.json", run_ids())
    for run in run_ids():
        save(f"run_{run}.json", run_data(run))
    # the same prediction fields as the live server, for the shared per-protein part
    for entry in keep:
        shared = explorer_model.predict(entry, 1, 4, 0)
        save(f"shared_{entry}.json", {k: shared[k] for k in SHARED})

    for folder in ("app",):
        shutil.copytree(ROOT / folder, OUT / folder, dirs_exist_ok=True)
    print("pages written to", OUT)


if __name__ == "__main__":
    if sys.argv[1:2] == ["pack"]:
        pack(int(sys.argv[2]))
    elif sys.argv[1:2] == ["pages"]:
        pages()
    else:
        sys.exit(__doc__)
