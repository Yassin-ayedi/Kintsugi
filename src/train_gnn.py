"""Train the gap model, writing everything a monitor needs while it runs.

  python src/train_gnn.py --seed 0 --steps 6000
  python src/train_gnn.py --smoke --stop-after 50     short test, interrupted
  python src/train_gnn.py --smoke --resume            continue it

Output goes to outputs/runs/<run>/. The test proteins are never loaded.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from audit_data import LABEL_FILE, folds_of
from build_graph import CUTOFF
from check_assembly import assemblies
from check_gnn import moving_model
from evaluate_baselines import GAP_FILE, SCORE_FILE
from fetch_families import RAW_REPLY
from gnn_data import load_protein, make_example
from gnn_model import SPACING, GapModel, loss_function
from load_neo4j import MANIFEST, PROTEINS, ROOT
from make_split import SPLIT_FILE, read
from prepare_dataset import RAW

RUNS = ROOT / "outputs" / "runs"
LENGTHS = (4, 8, 12)
ONE_LETTER = "ARNDCQEGHILKMFPSTWYV"          # same order as gnn_data.AMINO_ACIDS
TIE = 0.005                                   # A; smaller differences count as ties
RUN_FILES = ("config.json", "status.json", "metrics.jsonl", "samples.json",
             "preview.json", "validation_scores.csv", "best.pt", "last.pt",
             "train.log")


# ---------- files that the monitor may read at any moment ----------
def replace_file(temporary, path):
    """Swap the new file in at once. Windows refuses while a reader holds the old one."""
    for _ in range(40):
        try:
            os.replace(temporary, path)
            return True
        except PermissionError:
            time.sleep(0.05)
    return False                              # the next update will try again


def write_text(path, text):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    replace_file(temporary, path)


def save_checkpoint(path, content):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(content, temporary)
    if not replace_file(temporary, path):
        raise OSError(f"could not save {path.name}")


class Log:
    def __init__(self, path):
        self.path = path

    def __call__(self, text=""):
        print(text, flush=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(text + "\n")


# ---------- data ----------
def load_allowed(entries, split):
    blocked = [e for e in entries if split[e] not in ("train", "validation")]
    assert not blocked, f"test proteins must not be loaded: {blocked}"
    return {e: load_protein(e) for e in entries}


def example(proteins, entry, start, length):
    inputs, answer = make_example(*proteins[entry], start, length)
    return {"entry": entry, "start": start, "length": length,
            "inputs": inputs, "answer": answer}


def random_example(proteins, entries, settings, rng):
    entry = entries[rng.integers(len(entries))]
    length = int(rng.integers(settings["min_gap"], settings["max_gap"] + 1))
    start = int(rng.integers(1, len(proteins[entry][0]) - length))
    return example(proteins, entry, start, length)


def collate(examples, device):
    """Join several graphs into one large graph with no edges between them."""
    names = ("node", "edge", "source", "target", "pos", "hidden", "answer",
             "hidden_graph", "pair", "pair_graph")
    parts = {name: [] for name in names}
    offset = 0
    for graph, item in enumerate(examples):
        inputs, start, length = item["inputs"], item["start"], item["length"]
        for name in ("node", "edge", "pos", "hidden"):
            parts[name].append(inputs[name])
        parts["source"].append(inputs["source"] + offset)
        parts["target"].append(inputs["target"] + offset)
        parts["answer"].append(item["answer"])
        parts["hidden_graph"].append(torch.full((length,), graph))
        # chain steps touching the gap begin at residues start-1 ... start+length-1
        parts["pair"].append(torch.arange(start - 1, start + length) + offset)
        parts["pair_graph"].append(torch.full((length + 1,), graph))
        offset += len(inputs["node"])
    return {name: torch.cat(values).to(device) for name, values in parts.items()}


def per_graph(values, graph, count):
    """Average `values` inside each graph of a joined batch."""
    total = torch.zeros(count, device=values.device).index_add_(0, graph, values)
    number = torch.zeros(count, device=values.device).index_add_(
        0, graph, torch.ones_like(values))
    return total / number


def measure(model, batch, count):
    """Per graph: mean squared position error, squared and absolute spacing error."""
    x = model(batch)
    squared = ((x[batch["hidden"]] - batch["answer"]) ** 2).sum(-1)
    step = x[batch["pair"] + 1] - x[batch["pair"]]
    off = torch.sqrt((step ** 2).sum(-1) + 1e-8) - SPACING
    return (per_graph(squared, batch["hidden_graph"], count),
            per_graph(off ** 2, batch["pair_graph"], count),
            per_graph(off.abs(), batch["pair_graph"], count))


# ---------- validation ----------
class Validation:
    """The fixed validation gaps, built once and kept on the device."""
    SIZE = 20

    def __init__(self, examples, line, line_spacing, device):
        self.examples, self.line, self.line_spacing = examples, line, line_spacing
        groups = [examples[i:i + self.SIZE]
                  for i in range(0, len(examples), self.SIZE)]
        self.batches = [(collate(g, device), len(g)) for g in groups]

    def run(self, model):
        rmsd, spacing = [], []
        with torch.no_grad():
            for batch, count in self.batches:
                position, _, off = measure(model, batch, count)
                rmsd += position.sqrt().tolist()
                spacing += off.tolist()
        return np.array(rmsd), np.array(spacing)

    def summary(self, rmsd, spacing, skip=()):
        """Average inside each protein first, so every protein weighs the same."""
        entries = sorted({e["entry"] for e in self.examples} - set(skip))
        proteins = {}
        for entry in entries:
            proteins[entry] = {}
            for length in LENGTHS:
                pick = [i for i, e in enumerate(self.examples)
                        if e["entry"] == entry and e["length"] == length]
                proteins[entry][str(length)] = {
                    "rmsd": float(rmsd[pick].mean()),
                    "line": float(self.line[pick].mean()),
                    "spacing": float(spacing[pick].mean()),
                    "line_spacing": float(self.line_spacing[pick].mean())}

        def column(length, key):
            return np.array([proteins[e][str(length)][key] for e in entries])

        def by_length(key):
            return {str(n): float(column(n, key).mean()) for n in LENGTHS}

        val, line = by_length("rmsd"), by_length("line")
        model_each = np.mean([column(n, "rmsd") for n in LENGTHS], axis=0)
        line_each = np.mean([column(n, "line") for n in LENGTHS], axis=0)
        return {"val": val, "line": line, "spacing": by_length("spacing"),
                "line_spacing": by_length("line_spacing"),
                "score": float(np.mean(list(val.values()))),
                "line_score": float(np.mean(list(line.values()))),
                "better": int(np.sum(model_each < line_each - TIE)),
                "better_by_length": {
                    str(n): int(np.sum(column(n, "rmsd") < column(n, "line") - TIE))
                    for n in LENGTHS},
                "n_proteins": len(entries), "proteins": proteins}


def residue_labels():
    labels = {}
    for row in read(LABEL_FILE):
        labels.setdefault(row["entry"], []).append(row["secondary"])
    return labels


def sample_info(entries, split):
    """Quality flags for each validation protein, from the earlier audits."""
    reply = json.loads(RAW_REPLY.read_text())["data"]["entries"]
    folds = {e["rcsb_id"]: folds_of(e) for e in reply}
    seen = set().union(*(folds[e] for e in split if split[e] == "train"))
    manifest = {r["entry"]: r for r in read(MANIFEST)}
    samples = []
    for entry in entries:
        flags = []
        if folds[entry] & seen:
            flags.append("shared fold")
        if not folds[entry]:
            flags.append("no fold label")
        cif = MMCIF2Dict(str(RAW / f"{entry}.cif"))
        if max(a[2] for a in assemblies(cif)) > 1:
            flags.append("possible multimer")
        samples.append({"entry": entry, "residues": int(manifest[entry]["observed"]),
                        "resolution": float(manifest[entry]["resolution"]),
                        "flags": flags})
    return samples


def preview(model, chosen, proteins, labels, step, score, device):
    """Coordinates of a few fixed validation gaps, for the structure viewer."""
    def rounded(tensor):
        return np.round(tensor.numpy().astype(float), 3).tolist()

    gaps = []
    with torch.no_grad():
        for item, line_rmsd in chosen:
            inputs = {k: v.to(device) for k, v in item["inputs"].items()}
            hidden = item["inputs"]["hidden"]
            predicted = model(inputs).cpu()[hidden]
            truth = item["inputs"]["pos"].clone()
            truth[hidden] = item["answer"]
            entry = item["entry"]
            gaps.append({
                "entry": entry, "length": item["length"], "start_index": item["start"],
                "seq_ids": np.load(PROTEINS / f"{entry}.npz")["positions"].tolist(),
                "sequence": "".join(ONE_LETTER[t] for t in proteins[entry][1]),
                "structure": "".join({"helix": "H", "strand": "E"}.get(s, "-")
                                     for s in labels[entry]),
                "hidden": hidden.nonzero().squeeze(-1).tolist(),
                "truth": rounded(truth),
                "line": rounded(item["inputs"]["pos"][hidden]),
                "prediction": rounded(predicted),
                "rmsd": float(((predicted - item["answer"]) ** 2).sum(-1).mean().sqrt()),
                "line_rmsd": float(line_rmsd)})
    return {"step": step, "score": score, "gaps": gaps}


# ---------- checks used by the short test run ----------
def check_batching(log, proteins, entries, settings):
    """Several graphs joined together must give the same numbers as one at a time."""
    model = moving_model()
    rng = np.random.default_rng(5)
    items = [random_example(proteins, entries, settings, rng) for _ in range(5)]
    with torch.no_grad():
        joined = model(collate(items, "cpu"))
        single = [model(i["inputs"]) for i in items]
        position, spacing, _ = measure(model, collate(items, "cpu"), len(items))
        one_by_one = torch.stack([
            loss_function(x, i["answer"], i["inputs"]["hidden"])
            for x, i in zip(single, items)]).mean()
    moved = (joined - torch.cat(single)).abs().max().item()
    batched = (position + spacing).mean()
    relative = (abs(batched - one_by_one) / one_by_one).item()
    ok = moved < 1e-4 and relative < 1e-5
    log(f"{'PASS' if ok else 'FAIL'}  batched equals one-at-a-time: positions differ "
        f"{moved:.1e} A, loss differs {relative:.1e} (relative)")


def check_files(log, run):
    for name in ("config.json", "status.json", "samples.json", "preview.json"):
        json.loads((run / name).read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in
            (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    log(f"PASS  monitor files parse; {len(rows)} evaluations at steps "
        f"{[r['step'] for r in rows]}")
    losses = [r["train_loss"] for r in rows if r["train_loss"] is not None]
    log(f"{'PASS' if losses[-1] < losses[0] else 'FAIL'}  training loss fell: "
        f"{losses[0]:.2f} -> {losses[-1]:.2f}")


def final_report(log, run, validation, config, labels, device):
    """Reload the best checkpoint from disk and report that copy."""
    settings = config["settings"]
    saved = read(run / "validation_scores.csv")
    best = torch.load(run / "best.pt", map_location=device, weights_only=True)
    model = GapModel(settings["width"], settings["layers"]).to(device)
    model.load_state_dict(best["model"])
    rmsd, spacing = validation.run(model)
    drift = max(abs(v - float(r["egnn rmsd"])) for v, r in zip(rmsd, saved))
    log()
    log(f"{'PASS' if drift < 1e-3 else 'FAIL'}  reloaded best checkpoint reproduces "
        f"its scores: largest difference {drift:.1e} A (GPU sums are not bit-exact)")
    s = validation.summary(rmsd, spacing)
    log(f"\nRESULT  best checkpoint (step {best['step']}), VALIDATION only, "
        f"{s['n_proteins']} proteins, preliminary")
    log("  length   model    line   model-line   spacing error model / line   better")
    for n in map(str, LENGTHS):
        log(f"  {n:>6s}  {s['val'][n]:6.2f}  {s['line'][n]:6.2f}   "
            f"{s['val'][n] - s['line'][n]:+10.2f}   {s['spacing'][n]:17.2f} / "
            f"{s['line_spacing'][n]:4.2f}   {s['better_by_length'][n]} of "
            f"{s['n_proteins']}")
    log(f"  {'all':>6s}  {s['score']:6.2f}  {s['line_score']:6.2f}   "
        f"{s['score'] - s['line_score']:+10.2f}   {'':24s}   "
        f"{s['better']} of {s['n_proteins']}")
    flagged = [x["entry"] for x in config["samples"]
               if "possible multimer" in x["flags"]]
    if flagged:
        w = validation.summary(rmsd, spacing, skip=flagged)
        log(f"\nwithout {', '.join(flagged)} (possible multimer): model {w['score']:.2f}"
            f"  line {w['line_score']:.2f}  better {w['better']} of {w['n_proteins']}")
    log("\nby main structure type of the hidden residues (mean over regions):")
    kinds = []
    for item in validation.examples:
        part = labels[item["entry"]][item["start"]:item["start"] + item["length"]]
        top = max(set(part), key=part.count)
        kinds.append(top if part.count(top) > len(part) / 2 else "mixed")
    for kind in ("helix", "strand", "other", "mixed"):
        pick = [i for i, k in enumerate(kinds) if k == kind]
        log(f"  {kind:7s} model {rmsd[pick].mean():5.2f}   line "
            f"{validation.line[pick].mean():5.2f}   ({len(pick)} regions)")


# ---------- training ----------
def train(args, run):
    log = Log(run / "train.log")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    split = {r["entry"]: r["split"] for r in read(SPLIT_FILE)}
    train_entries = sorted(e for e in split if split[e] == "train")
    val_entries = sorted(e for e in split if split[e] == "validation")
    proteins = load_allowed(train_entries + val_entries, split)
    labels = residue_labels()

    wanted = set(val_entries)
    items = [example(proteins, g["entry"], int(g["start_index"]), int(g["length"]))
             for g in read(GAP_FILE) if g["entry"] in wanted]
    reference = {(r["entry"], int(r["length"]), int(r["start_index"])):
                 (float(r["straight line rmsd"]),
                  float(r["straight line spacing error"]))
                 for r in read(SCORE_FILE) if r["entry"] in wanted}
    line, line_spacing = np.array(
        [reference[i["entry"], i["length"], i["start"]] for i in items]).T
    validation = Validation(items, line, line_spacing, device)
    # shown in the viewer: for each length, the gap where the line has its median error
    chosen = []
    for n in LENGTHS:
        order = sorted((k for k, i in enumerate(items) if i["length"] == n),
                       key=lambda k: line[k])
        middle = order[len(order) // 2]
        chosen.append((items[middle], line[middle]))

    if args.resume:
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    else:
        settings = {"seed": args.seed, "steps": 100 if args.smoke else args.steps,
                    "batch": 8, "eval_every": 50 if args.smoke else 500,
                    "lr": 5e-4, "lr_final": 5e-6, "spacing_weight": 1.0,
                    "grad_clip": 1.0, "width": 64, "layers": 6, "min_gap": 4,
                    "max_gap": 12, "contact_cutoff": CUTOFF}
        config = {"run": run.name.replace("_", " "),
                  "started": datetime.now().isoformat(timespec="seconds"),
                  "device": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
                  "settings": settings, "train_proteins": len(train_entries),
                  "validation_proteins": len(val_entries),
                  "validation_gaps": len(items),
                  "samples": sample_info(val_entries, split)}
    s = config["settings"]

    torch.manual_seed(s["seed"])
    rng = np.random.default_rng(s["seed"])
    model = GapModel(s["width"], s["layers"]).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=s["lr"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, s["steps"], eta_min=s["lr_final"])
    state = {"step": 0, "best_score": None, "best_step": 0, "elapsed": 0.0}
    metrics = run / "metrics.jsonl"

    if args.resume:
        saved = torch.load(run / "last.pt", map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        optimiser.load_state_dict(saved["optimiser"])
        schedule.load_state_dict(saved["schedule"])
        rng.bit_generator.state = json.loads(saved["rng"])
        state = saved["state"]
        kept = [x for x in metrics.read_text(encoding="utf-8").splitlines()
                if json.loads(x)["step"] <= state["step"]]
        write_text(metrics, "\n".join(kept) + "\n")
        log(f"\nresumed at step {state['step']}")
    else:
        config["parameters"] = sum(p.numel() for p in model.parameters())
        write_text(run / "config.json", json.dumps(config, indent=1))
        log(f"{config['run']}   {config['started']}   {config['device']}")
        log(f"{config['parameters']:,} parameters, {len(train_entries)} training "
            f"proteins, {len(items)} validation regions from {len(val_entries)} "
            f"proteins, {s['steps']} steps x {s['batch']} regions")
        if args.smoke:
            check_batching(log, proteins, train_entries, s)

    end = min(s["steps"], args.stop_after or s["steps"])
    session, first = time.time(), state["step"]
    before = state["elapsed"]

    def status(phase, message=""):
        done = state["step"] - first
        rate = done / (time.time() - session) if done else None
        write_text(run / "status.json", json.dumps({
            "phase": phase, "step": state["step"], "total_steps": s["steps"],
            "steps_per_s": rate,
            "eta_s": (s["steps"] - state["step"]) / rate if rate else None,
            "elapsed_s": before + time.time() - session,
            "best_step": state["best_step"], "best_score": state["best_score"],
            "heartbeat": time.time(), "message": message}))

    def record(train_loss):
        step = state["step"]
        rmsd, spacing = validation.run(model)
        summary = validation.summary(rmsd, spacing)
        is_best = (state["best_score"] is None
                   or summary["score"] < state["best_score"])
        if is_best:
            state["best_score"], state["best_step"] = summary["score"], step
            save_checkpoint(run / "best.pt", {"model": model.state_dict(),
                                              "step": step, "score": summary["score"]})
            write_text(run / "samples.json", json.dumps(
                {"step": step, "proteins": summary["proteins"]}))
            write_text(run / "preview.json", json.dumps(preview(
                model, chosen, proteins, labels, step, summary["score"], device)))
            rows = ["entry,length,start_index,egnn rmsd,egnn spacing error"]
            rows += [f"{i['entry']},{i['length']},{i['start']},{float(a)!r},{float(b)!r}"
                     for i, a, b in zip(items, rmsd, spacing)]
            write_text(run / "validation_scores.csv", "\n".join(rows) + "\n")
        state["elapsed"] = before + time.time() - session
        lr = optimiser.param_groups[0]["lr"]
        row = {k: summary[k] for k in ("val", "line", "spacing", "line_spacing",
                                       "score", "line_score", "better",
                                       "better_by_length")}
        row.update(step=step, train_loss=train_loss, lr=lr, best=is_best,
                   elapsed_s=state["elapsed"],
                   time=datetime.now().isoformat(timespec="seconds"))
        with metrics.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        save_checkpoint(run / "last.pt", {
            "model": model.state_dict(), "optimiser": optimiser.state_dict(),
            "schedule": schedule.state_dict(),
            "rng": json.dumps(rng.bit_generator.state), "state": dict(state)})
        loss_text = "     -" if train_loss is None else f"{train_loss:6.2f}"
        val = "  ".join(f"{n}: {summary['val'][str(n)]:.2f}" for n in LENGTHS)
        log(f"step {step:5d}  loss {loss_text}  val RMSD  {val}  score "
            f"{summary['score']:.3f} (line {summary['line_score']:.3f})  better "
            f"{summary['better']}/{summary['n_proteins']}  "
            f"{state['elapsed'] / 60:5.1f} min{'  *best*' if is_best else ''}")
        return summary

    if not args.resume:
        status("evaluating")
        start = record(None)                       # the untrained model
        same = all(abs(start["val"][k] - start["line"][k]) < 1e-3 for k in start["val"])
        log(f"{'PASS' if same and start['better'] == 0 else 'FAIL'}  untrained model "
            f"scores like the straight line, better on {start['better']} proteins")
    status("training")

    losses = []
    while state["step"] < end:
        batch = collate([random_example(proteins, train_entries, s, rng)
                         for _ in range(s["batch"])], device)
        position, spacing, _ = measure(model, batch, s["batch"])
        loss = (position + s["spacing_weight"] * spacing).mean()
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), s["grad_clip"])
        optimiser.step()
        schedule.step()
        losses.append(loss.detach())
        state["step"] += 1
        if state["step"] % 20 == 0:
            status("training")
        if state["step"] % s["eval_every"] == 0 or state["step"] == end:
            mean_loss = torch.stack(losses).mean().item()
            if not np.isfinite(mean_loss):
                raise RuntimeError(f"loss became {mean_loss} at step {state['step']}")
            losses = []
            status("evaluating")
            record(mean_loss)
            status("training")

    if state["step"] < s["steps"]:
        status("paused")
        log(f"paused at step {state['step']}; continue with --resume")
        return
    if args.smoke:
        check_files(log, run)
    final_report(log, run, validation, config, labels, device)
    speed = (state["step"] - first) / (time.time() - session)
    log(f"\nfinished. speed in this session: {speed:.1f} steps/s "
        "(including validation)")
    status("finished")


def main():
    parser = argparse.ArgumentParser(description="Train the gap model.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    run = RUNS / ("egnn-v1_smoke" if args.smoke else f"egnn-v1_seed{args.seed}")
    run.mkdir(parents=True, exist_ok=True)
    if args.resume and not (run / "last.pt").exists():
        sys.exit(f"{run.name} has no checkpoint to resume from")
    if not args.resume:
        if args.smoke:
            for name in RUN_FILES:
                (run / name).unlink(missing_ok=True)
        elif (run / "config.json").exists():
            sys.exit(f"{run.name} already exists: use --resume or another --seed")
    try:
        train(args, run)
    except BaseException as error:
        message = f"{type(error).__name__}: {error}".replace(str(ROOT), ".")
        try:
            old = json.loads((run / "status.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            old = {}
        old.update(phase="failed", message=message, heartbeat=time.time())
        write_text(run / "status.json", json.dumps(old))
        Log(run / "train.log")(f"FAILED  {message}")
        raise


if __name__ == "__main__":
    main()
