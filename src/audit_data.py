"""Look for weak spots in the dataset before training. Reads local files only.

1. validation/test proteins sharing a 3D fold with a training protein
2. laboratory tag residues, and validation gaps that touch them
3. helix / strand / other label per residue, saved for later analysis
"""
import csv
import json
from collections import Counter, defaultdict

from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from evaluate_baselines import GAP_FILE
from fetch_families import RAW_REPLY
from load_neo4j import PROTEINS, ROOT
from make_split import SPLIT_FILE, read
from prepare_dataset import RAW

LABEL_FILE = ROOT / "data" / "residue_labels.csv"
TAG_WORDS = ("expression tag", "cloning artifact")     # both added in the lab


def folds_of(entry):
    """Fold-level labels: broader than the superfamily level used for the split."""
    found = set()
    for entity in entry["polymer_entities"]:
        for instance in entity["polymer_entity_instances"]:
            for a in instance["rcsb_polymer_instance_annotation"] or []:
                lineage = a["annotation_lineage"] or []
                if a["type"] == "CATH":                       # first three numbers
                    found.add(("CATH", ".".join(a["annotation_id"].split(".")[:3])))
                elif a["type"] == "ECOD":                     # X-group
                    found |= {("ECOD", x["name"]) for x in lineage
                              if x["name"].startswith("X: ")}
                elif a["type"] == "SCOP" and not any(x["name"] == "Artifacts"
                                                     for x in lineage):
                    found |= {("SCOP", x["name"]) for x in lineage if x["depth"] == 2}
    return found


def fold_overlap(split):
    entries = json.loads(RAW_REPLY.read_text())["data"]["entries"]
    folds = {e["rcsb_id"]: folds_of(e) for e in entries}
    in_training = defaultdict(set)
    for entry, found in folds.items():
        if split[entry] == "train":
            for label in found:
                in_training[label].add(entry)
    print("1. shared fold with a TRAINING protein")
    for part in ("validation", "test"):
        members = sorted(e for e in split if split[e] == part)
        hits = {e: sorted(l for l in folds[e] if l in in_training) for e in members}
        affected = [e for e in members if hits[e]]
        print(f"   {part}: {len(affected)} of {len(members)} proteins")
        for e in affected:
            for label in hits[e]:
                print(f"      {e}  {label[0]} {label[1]}  "
                      f"(training: {len(in_training[label])} proteins)")
    none = sorted(e for e in folds if not folds[e] and split[e] != "train")
    print("   validation/test proteins with no fold label:", none or "none")


def column(cif, name):
    return cif.get(name, [])


def labels_of(entry):
    """Per array index: (seq_id, helix/strand/other, is_tag). Also detail texts."""
    import numpy as np
    positions = [int(p) for p in np.load(PROTEINS / f"{entry}.npz")["positions"]]
    cif = MMCIF2Dict(str(RAW / f"{entry}.cif"))
    secondary = {}
    for kind, beg, end in zip(column(cif, "_struct_conf.conf_type_id"),
                              column(cif, "_struct_conf.beg_label_seq_id"),
                              column(cif, "_struct_conf.end_label_seq_id")):
        if kind.startswith("HELX"):
            secondary.update({n: "helix" for n in range(int(beg), int(end) + 1)})
    for beg, end in zip(column(cif, "_struct_sheet_range.beg_label_seq_id"),
                        column(cif, "_struct_sheet_range.end_label_seq_id")):
        secondary.update({n: "strand" for n in range(int(beg), int(end) + 1)})
    tags, details = set(), Counter()
    for number, text in zip(column(cif, "_struct_ref_seq_dif.seq_num"),
                            column(cif, "_struct_ref_seq_dif.details")):
        details[text.lower()] += 1
        if text.lower() in TAG_WORDS and number.isdigit():
            tags.add(int(number))
    has_records = bool(column(cif, "_struct_conf.conf_type_id")
                       or column(cif, "_struct_sheet_range.beg_label_seq_id"))
    rows = [(n, secondary.get(n, "other"), n in tags) for n in positions]
    return rows, details, has_records


def main():
    split = {r["entry"]: r["split"] for r in read(SPLIT_FILE)}
    fold_overlap(split)

    labels, details, without = {}, Counter(), []
    for entry in sorted(split):
        labels[entry], found, has_records = labels_of(entry)
        details += found
        if not has_records:
            without.append(entry)
    with LABEL_FILE.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["entry", "index", "seq_id", "secondary", "tag"])
        writer.writerows((e, i, *row) for e in labels
                         for i, row in enumerate(labels[e]))

    print("\n2. sequence difference notes in the files:", dict(details.most_common(8)))
    tagged = {e: sum(r[2] for r in rows) for e, rows in labels.items()}
    for part in ("train", "validation", "test"):
        names = [e for e in tagged if split[e] == part and tagged[e]]
        print(f"   {part}: {len(names)} proteins have observed tag residues, "
              f"{sum(tagged[e] for e in names)} residues")

    gaps = read(GAP_FILE)
    for part in ("validation", "test"):
        print(f"\n   {part} gaps, by length: touching a tag / total")
        for length in (4, 8, 12):
            group = [g for g in gaps if split[g["entry"]] == part
                     and int(g["length"]) == length]
            touching = sum(any(r[2] for r in labels[g["entry"]][
                int(g["start_index"]):int(g["start_index"]) + length]) for g in group)
            print(f"      {length:2d}: {touching} / {len(group)}")

    print("\n3. residues:", dict(Counter(r[1] for rows in labels.values()
                                          for r in rows)))
    print("   proteins with no helix/strand records:", without or "none")
    print("   validation gaps by main type (more than half of hidden residues):")
    for length in (4, 8, 12):
        kinds = Counter()
        for g in gaps:
            if split[g["entry"]] == "validation" and int(g["length"]) == length:
                s = int(g["start_index"])
                top, n = Counter(r[1] for r in labels[g["entry"]][s:s + length]
                                 ).most_common(1)[0]
                kinds[top if n > length / 2 else "mixed"] += 1
        print(f"      {length:2d}: {dict(kinds)}")
    print("saved", LABEL_FILE.name)


if __name__ == "__main__":
    main()
