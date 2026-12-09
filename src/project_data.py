"""What the project pages show, read from the files the pipeline wrote. No torch.

  python src/project_data.py     writes data/protein_flags.json (once, a few seconds)
"""
import json
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from load_neo4j import MANIFEST, PROTEINS, ROOT, build_rows
from make_split import SPLIT_FILE, read

RUNS = ROOT / "outputs" / "runs"
SUMMARY = ROOT / "outputs" / "seed_summary.json"
FLAGS = ROOT / "data" / "protein_flags.json"
FAMILY_FILE = ROOT / "data" / "families.csv"
LABELS = ROOT / "data" / "residue_labels.csv"
GAP_FILE = ROOT / "data" / "gaps_pilot.csv"
ONE_LETTER = dict(zip(
    ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
     "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"],
    "ARNDCQEGHILKMFPSTWYV"))


def write_flags():
    """Quality warnings for every protein, from the same rules as the audits."""
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict

    from audit_data import folds_of
    from check_assembly import assemblies
    from fetch_families import RAW_REPLY
    from prepare_dataset import RAW

    split = {r["entry"]: r["split"] for r in read(SPLIT_FILE)}
    reply = json.loads(RAW_REPLY.read_text())["data"]["entries"]
    folds = {e["rcsb_id"]: folds_of(e) for e in reply}
    seen = set().union(*(folds[e] for e in split if split[e] == "train"))
    tags = Counter(r["entry"] for r in read(LABELS) if r["tag"] == "True")
    flags = {}
    for entry in sorted(split):
        found = []
        if split[entry] != "train" and folds[entry] & seen:
            found.append("shared fold")
        if not folds[entry]:
            found.append("no fold label")
        cif = MMCIF2Dict(str(RAW / f"{entry}.cif"))
        if max(a[2] for a in assemblies(cif)) > 1:
            found.append("possible multimer")
        if tags[entry]:
            found.append("lab tag residues")
        flags[entry] = found
    FLAGS.write_text(json.dumps(flags, indent=1), encoding="utf-8")
    print(f"saved {FLAGS.name}: {len(flags)} proteins,",
          dict(Counter(f for found in flags.values() for f in found)))


@lru_cache
def proteins():
    split = {r["entry"]: r for r in read(SPLIT_FILE)}
    manifest = {r["entry"]: r for r in read(MANIFEST)}
    families = defaultdict(list)
    for row in read(FAMILY_FILE):
        if row["name"] not in families[row["entry"]]:
            families[row["entry"]].append(row["name"])
    flags = json.loads(FLAGS.read_text(encoding="utf-8"))
    return [{"entry": e, "split": split[e]["split"], "group": int(split[e]["group"]),
             "residues": int(manifest[e]["observed"]),
             "resolution": float(manifest[e]["resolution"]),
             "families": families[e], "flags": flags[e]} for e in sorted(split)]


def protein(entry):
    """Sequence and annotations of one protein. The caller refuses test proteins."""
    info = next(p for p in proteins() if p["entry"] == entry)
    data = np.load(PROTEINS / f"{entry}.npz")
    secondary = {int(r["index"]): r["secondary"] for r in read(LABELS)
                 if r["entry"] == entry}
    return {**info, "seq_ids": data["positions"].tolist(),
            "sequence": "".join(ONE_LETTER[str(name)] for name in data["residues"]),
            "structure": "".join({"helix": "H", "strand": "E"}.get(secondary[i], "-")
                                 for i in range(len(data["residues"])))}


def finished_runs():
    found = []
    for run in sorted(RUNS.glob("egnn-v1_seed*")):
        try:
            status = json.loads((run / "status.json").read_text(encoding="utf-8"))
            config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if status.get("phase") == "finished":
            found.append((run, config))
    return found


def overview():
    manifest = read(MANIFEST)
    split = {r["entry"]: r["split"] for r in read(SPLIT_FILE)}
    regions = Counter(split[g["entry"]] for g in read(GAP_FILE))
    runs = finished_runs()
    settings = runs[0][1]["settings"] if runs else {}
    return {"downloaded": len(manifest),
            "kept": sum(r["kept"] == "True" for r in manifest),
            "split": dict(Counter(split.values())),
            "validation_regions": regions["validation"],
            "seeds": len(runs), "steps": settings.get("steps"),
            "batch": settings.get("batch"), "layers": settings.get("layers"),
            "width": settings.get("width"),
            "parameters": runs[0][1].get("parameters") if runs else None}


def results():
    summary = (json.loads(SUMMARY.read_text(encoding="utf-8"))
               if SUMMARY.exists() else None)
    checks = {}
    for run, _ in finished_runs():
        if (run / "checks.json").exists():
            checks[run.name] = json.loads(
                (run / "checks.json").read_text(encoding="utf-8"))
    return {"summary": summary, "checks": checks}


def validation_means(gaps, scores):
    """Mean error per (length, method) over validation regions, from the files."""
    split = {r["entry"]: r["split"] for r in read(SPLIT_FILE)}
    about = {g["key"]: g for g in gaps}
    values = defaultdict(list)
    for s in scores:
        gap = about[s["gap"]]
        if split[gap["entry"]] == "validation":
            values[gap["length"], s["method"]].append(s["rmsd"])
    for run, config in finished_runs():
        method = f"egnn-v1 seed {config['settings']['seed']}"
        for r in read(run / "validation_scores.csv"):
            values[int(r["length"]), method].append(float(r["egnn rmsd"]))
    return [{"hidden": length, "method": method, "mean_rmsd": sum(v) / len(v),
             "regions": len(v)} for (length, method), v in sorted(values.items())]


@lru_cache
def database():
    """The counts the Neo4j loaders produce, computed the way they compute them."""
    from load_results import build_rows as result_rows

    residues = chain = contacts = 0
    entries = sorted(p.stem for p in PROTEINS.glob("*.npz"))
    for entry in entries:
        _, found, steps, close = build_rows(entry)
        residues += len(found)
        chain += len(steps)
        contacts += len(close)
    gaps, scores = result_rows()
    families = read(FAMILY_FILE)
    model = [len(read(run / "validation_scores.csv")) for run, _ in finished_runs()]
    return {"nodes": {"Protein": len(entries), "Residue": residues,
                      "Family": len({(r["source"], r["id"]) for r in families}),
                      "Gap": len(gaps), "Run": len({s["method"] for s in scores})},
            "relationships": {"HAS_RESIDUE": residues, "NEXT": chain,
                              "CONTACT": contacts, "IN_FAMILY": len(families),
                              "HIDES": sum(len(g["residues"]) for g in gaps),
                              "SCORED": len(scores)},
            "model": {"runs": len(model), "scored": sum(model)},
            "comparison": validation_means(gaps, scores)}


if __name__ == "__main__":
    write_flags()
