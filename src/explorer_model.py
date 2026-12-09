"""Rebuild one hidden region with a trained model and both baselines, on the CPU.

It follows the evaluation path exactly (make_example, saved best.pt), so the
Explorer shows the same model that was scored. torch is imported on first use.
"""
import threading

import numpy as np

from make_split import SPLIT_FILE, read
from project_data import PROTEINS, finished_runs, protein

SPACING = 3.8
MIN_LENGTH, MAX_LENGTH = 4, 12               # the lengths the model was trained on
_lock = threading.Lock()                     # the server handles requests in threads
_models = {}


class Refused(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def seed_runs():
    return {config["settings"]["seed"]: (run, config)
            for run, config in finished_runs() if (run / "best.pt").exists()}


def allowed(entry):
    """Only training and validation proteins. The test set stays locked."""
    split = {r["entry"]: r["split"] for r in read(SPLIT_FILE)}
    if entry not in split:
        raise Refused(404, "unknown protein")
    if split[entry] == "test":
        raise Refused(403, "test protein: locked until the final evaluation")
    return split[entry]


def check_request(entry, start, length, seed):
    allowed(entry)                           # first, before any file is opened
    if not MIN_LENGTH <= length <= MAX_LENGTH:
        raise Refused(400, f"the length must be {MIN_LENGTH} to {MAX_LENGTH}")
    count = len(np.load(PROTEINS / f"{entry}.npz")["xyz"])
    if not 1 <= start <= count - length - 1:
        raise Refused(400, "the region needs a known residue on both sides")
    if seed not in seed_runs():
        raise Refused(400, "there is no finished run for that seed")


def load_model(seed):
    import torch

    from gnn_model import GapModel
    if seed not in _models:
        run, config = seed_runs()[seed]
        settings = config["settings"]
        best = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
        model = GapModel(settings["width"], settings["layers"])
        model.load_state_dict(best["model"])
        _models[seed] = (model.eval(), best["step"])
    return _models[seed]


def predict(entry, start, length, seed):
    """`start` is an array index (as in gaps_pilot.csv), not a residue number."""
    check_request(entry, start, length, seed)
    with _lock:
        import torch

        from baselines import geometry_repair
        from build_graph import mask_and_guess
        from check_trained import close_contacts
        from gnn_data import load_protein, make_example

        torch.set_num_threads(2)
        model, step = load_model(seed)
        xyz, types = load_protein(entry)
        inputs, answer = make_example(xyz, types, start, length)
        with torch.no_grad():
            output = model(inputs)
        hidden = inputs["hidden"].numpy()
        center = inputs["center"].numpy().astype(float)
        positions = inputs["pos"].numpy().astype(float)   # known + straight line
        truth = positions.copy()
        truth[hidden] = answer.numpy().astype(float)
        known = xyz.copy()
        known[hidden] = np.nan                            # the answer is erased
        repair = geometry_repair(mask_and_guess(known, hidden), hidden)
        found = {"model": output.numpy()[hidden].astype(float),
                 "straight line": positions[hidden],
                 "geometry repair": repair[hidden] - center}

    index = np.flatnonzero(hidden)
    scores = {}
    for name, values in [("truth", truth[hidden]), *found.items()]:
        full = truth.copy()
        full[hidden] = values
        steps = np.linalg.norm(np.diff(full[index[0] - 1: index[-1] + 2], axis=0),
                               axis=1)
        close = close_contacts(full, hidden)
        scores[name] = {
            "rmsd": float(np.sqrt(((values - truth[hidden]) ** 2).sum(-1).mean())),
            "spacing": float(np.abs(steps - SPACING).mean()),
            "squashed": int(close["2 apart"].sum()),
            "bumps": int(close["3+ & known"].sum())}

    def rounded(array):
        return np.round(array, 3).tolist()

    info = protein(entry)
    return {"entry": entry, "split": info["split"], "length": length,
            "start_index": start, "seed": seed, "step": step,
            "seq_ids": info["seq_ids"], "sequence": info["sequence"],
            "structure": info["structure"], "hidden": index.tolist(),
            "truth": rounded(truth), "line": rounded(found["straight line"]),
            "repair": rounded(found["geometry repair"]),
            "prediction": rounded(found["model"]), "scores": scores,
            "rmsd": scores["model"]["rmsd"],
            "line_rmsd": scores["straight line"]["rmsd"]}
