"""Checks the model must pass before any result is trusted. Test proteins are unused."""
import time

import numpy as np
import torch

from build_graph import build_graph, mask_and_guess
from evaluate_baselines import SCORE_FILE
from gnn_data import fast_graph, load_protein, make_example, to_device
from gnn_model import GapModel, loss_function, rmsd, spacing_steps
from make_split import SPLIT_FILE, read


def moving_model(seed=1):
    """A model with random movement weights, so that its output really depends on
    its input. (The zero-initialised model would pass these checks trivially.)"""
    torch.manual_seed(seed)
    model = GapModel()
    for layer in model.layers:
        torch.nn.init.normal_(layer.push[-1].weight, std=1.0)
        torch.nn.init.normal_(layer.push[-1].bias, std=1.0)
    return model.eval()


def report(name, passed, detail):
    print(f"{'PASS' if passed else 'FAIL'}  {name}: {detail}")


def check_graph(entries):
    tried, same = 0, 0
    for entry in entries[:8]:
        xyz, _ = load_protein(entry)
        for length in (4, 8, 12):
            hidden = np.zeros(len(xyz), dtype=bool)
            hidden[len(xyz) // 3: len(xyz) // 3 + length] = True
            pos = mask_and_guess(xyz, hidden)
            a, b = build_graph(pos, hidden, 8.0), fast_graph(pos, hidden, 8.0)
            tried += 1
            same += (np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
                     and np.allclose(a[2], b[2]))
    report("fast graph equals build_graph", same == tried, f"{same} of {tried} gaps")


def check_untrained(validation):
    torch.manual_seed(0)
    model = GapModel().eval()
    rows = [r for r in read(SCORE_FILE) if r["entry"] in validation]
    scores, worst = {4: [], 8: [], 12: []}, 0.0
    with torch.no_grad():
        for r in rows:
            length = int(r["length"])
            inputs, answer = make_example(*load_protein(r["entry"]),
                                          int(r["start_index"]), length)
            value = rmsd(model(inputs)[inputs["hidden"]], answer).item()
            scores[length].append(value)
            worst = max(worst, abs(value - float(r["straight line rmsd"])))
    means = "  ".join(f"len {k}: {np.mean(v):.2f}" for k, v in scores.items())
    report("untrained model equals straight line", worst < 1e-3,
           f"{len(rows)} validation gaps, {means}, largest difference {worst:.1e} A")


def check_leakage(entry):
    xyz, types = load_protein(entry)
    model = moving_model()
    start, length = len(xyz) // 3, 8
    fake = xyz.copy()
    fake[start:start + length] = np.random.default_rng(0).normal(scale=100,
                                                                 size=(length, 3))
    real_in, _ = make_example(xyz, types, start, length)
    fake_in, _ = make_example(fake, types, start, length)
    same_inputs = all(torch.equal(real_in[k], fake_in[k]) for k in real_in)
    with torch.no_grad():
        out = model(real_in)
        difference = (out - model(fake_in)).abs().max().item()
        # control: moving a KNOWN residue must change the prediction
        moved = xyz.copy()
        moved[start - 1] += [1.0, 0.0, 0.0]
        moved_in, _ = make_example(moved, types, start, length)
        control = (out[real_in["hidden"]] + real_in["center"]
                   - model(moved_in)[moved_in["hidden"]]
                   - moved_in["center"]).abs().max().item()
        travel = (out - real_in["pos"]).norm(dim=-1).max().item()
    report("scrambled hidden truth changes nothing",
           same_inputs and difference == 0 and control > 1e-3 and travel > 0.5,
           f"inputs identical {same_inputs}, output difference {difference}, "
           f"control (known residue moved) {control:.2f} A, "
           f"model moves points up to {travel:.2f} A")


def check_rotation(entry):
    xyz, types = load_protein(entry)
    model = moving_model()
    rng = np.random.default_rng(3)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1                                  # a rotation, not a mirror
    shift = np.array([12.0, -7.0, 30.0])
    start = len(xyz) // 3
    a, _ = make_example(xyz, types, start, 8)
    b, _ = make_example(xyz @ q.T + shift, types, start, 8)
    with torch.no_grad():
        first = (model(a) + a["center"]).numpy() @ q.T + shift   # predict, rotate
        second = (model(b) + b["center"]).numpy()                # rotate, predict
    error = np.abs(first - second).max()
    with torch.no_grad():
        travel = (model(a) - a["pos"]).norm(dim=-1).max().item()
    # the test only means something if the model moves points far more than the error
    report("rotating the input rotates the output", error < 1e-3 and travel > 0.5,
           f"largest difference {error:.1e} A, model moves points up to {travel:.2f} A")


def check_memorise(entry, device):
    torch.manual_seed(0)
    model = GapModel().to(device)
    inputs, answer = make_example(*load_protein(entry), 30, 8)
    inputs, answer = to_device(inputs, device), answer.to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = []
    for step in range(1501):
        x = model(inputs)
        if step % 250 == 0:
            history.append((step, rmsd(x[inputs["hidden"]], answer).item()))
        loss = loss_function(x, answer, inputs["hidden"])
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
    off = (spacing_steps(x, inputs["hidden"]) - 3.8).abs().mean().item()
    final = history[-1][1]
    print("      step -> RMSD:", "  ".join(f"{s}: {v:.2f}" for s, v in history))
    report("can memorise one gap", final < 1.0,
           f"{entry}, RMSD {history[0][1]:.2f} -> {final:.2f} A, "
           f"spacing error {off:.2f} A")


def time_training(train, device):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    proteins = {e: load_protein(e) for e in train}
    model = GapModel().to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=5e-4)
    warmup, measured = 20, 400
    for step in range(warmup + measured):
        if step == warmup:
            began = time.time()
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
        xyz, types = proteins[train[rng.integers(len(train))]]
        length = int(rng.integers(4, 13))
        start = int(rng.integers(1, len(xyz) - length))
        inputs, answer = make_example(xyz, types, start, length)
        inputs, answer = to_device(inputs, device), answer.to(device)
        loss = loss_function(model(inputs), answer, inputs["hidden"])
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
    if device == "cuda":
        torch.cuda.synchronize()
    rate = measured / (time.time() - began)
    memory = torch.cuda.max_memory_allocated() / 1e6 if device == "cuda" else 0
    parameters = sum(p.numel() for p in model.parameters())
    print(f"\nmodel: {parameters:,} parameters, device {device}")
    print(f"training speed: {rate:.1f} steps/s, peak GPU memory {memory:.0f} MB")
    for steps in (20_000, 50_000):
        print(f"  {steps:,} steps would take about {steps / rate / 60:.0f} min "
              "(without validation)")


def main():
    split = {r["entry"]: r["split"] for r in read(SPLIT_FILE)}
    train = sorted(e for e in split if split[e] == "train")
    validation = {e for e in split if split[e] == "validation"}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # exact comparisons run on the CPU, where sums are repeatable
    check_graph(train)
    check_untrained(validation)
    check_leakage(train[0])
    check_rotation(train[0])
    check_memorise(train[0], device)
    for name in dict.fromkeys([device, "cpu"]):        # which is faster here?
        time_training(train, name)


if __name__ == "__main__":
    main()
