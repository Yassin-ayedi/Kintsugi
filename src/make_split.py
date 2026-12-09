"""Assign whole family groups to training, validation or testing."""
import csv
from collections import Counter, defaultdict

import numpy as np

from group_families import FAMILY_FILE, GROUP_FILE
from load_neo4j import ROOT

SPLIT_FILE = ROOT / "data" / "split.csv"
SCORE_FILE = ROOT / "outputs" / "baseline_scores.csv"
SEED = 0
SHARE = {"test": 0.10, "validation": 0.10}     # everything else is training


def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def assign(groups, labelled):
    """groups: {number: [entries]}. A group is never divided."""
    total = sum(map(len, groups.values()))
    room = {name: round(total * share) for name, share in SHARE.items()}
    split = {}
    order = np.random.default_rng(SEED).permutation(sorted(groups))
    for number in order:
        members = groups[number]
        # a protein with no label might have unseen relatives: keep it in training
        fits = [name for name in room
                if len(members) <= room[name] and all(labelled[e] for e in members)]
        chosen = fits[0] if fits else "train"
        if fits:
            room[chosen] -= len(members)
        split.update({entry: chosen for entry in members})
    return split


def shared_labels(split):
    """Labels that appear in more than one part. This must be empty."""
    parts = defaultdict(set)
    for row in read(FAMILY_FILE):
        parts[row["source"], row["id"]].add(split[row["entry"]])
    return [label for label, found in parts.items() if len(found) > 1]


def main():
    rows = read(GROUP_FILE)
    groups, labelled, group_of = defaultdict(list), {}, {}
    for row in rows:
        groups[int(row["group"])].append(row["entry"])
        labelled[row["entry"]] = row["labelled"] == "True"
        group_of[row["entry"]] = int(row["group"])
    split = assign(groups, labelled)
    with SPLIT_FILE.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["entry", "group", "split"])
        writer.writerows((e, group_of[e], split[e]) for e in sorted(split))

    proteins = Counter(split.values())
    for name in ("train", "validation", "test"):
        members = sorted(e for e in split if split[e] == name)
        print(f"{name:10s} {proteins[name]:3d} proteins "
              f"{len({group_of[e] for e in members}):3d} groups")
        if name != "train":
            print("          ", " ".join(members))
    leaks = shared_labels(split)
    print("labels shared between parts:", len(leaks), "->",
          "PASS" if not leaks else "FAIL")

    # the number to beat while developing; test results are left for the end
    scores = read(SCORE_FILE)
    print("\nstraight line on VALIDATION proteins (mean RMSD, A):")
    for length in (4, 8, 12):
        values = [float(r["straight line rmsd"]) for r in scores
                  if int(r["length"]) == length and split[r["entry"]] == "validation"]
        print(f"  length {length:2d}: {np.mean(values):.2f}   ({len(values)} gaps)")


if __name__ == "__main__":
    main()
