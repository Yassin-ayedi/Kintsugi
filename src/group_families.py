"""Extract family labels from the saved RCSB reply and group related proteins."""
import csv
import json
from collections import Counter, defaultdict

from fetch_families import RAW_REPLY
from load_neo4j import ROOT

FAMILY_FILE = ROOT / "data" / "families.csv"
GROUP_FILE = ROOT / "data" / "groups.csv"


def labels_of(entry):
    """Return {(source, id, name)} for one protein.

    Pfam: sequence family. CATH, ECOD, SCOP: structural superfamily level, meaning
    the classification judges the members to share an ancestor.
    """
    found = set()
    for entity in entry["polymer_entities"]:
        for a in entity["rcsb_polymer_entity_annotation"] or []:
            if a["type"] == "Pfam":
                found.add(("Pfam", a["annotation_id"], a["name"]))
        for instance in entity["polymer_entity_instances"]:
            for a in instance["rcsb_polymer_instance_annotation"] or []:
                lineage = a["annotation_lineage"] or []
                if a["type"] == "CATH":
                    found.add(("CATH", a["annotation_id"], a["name"]))
                elif a["type"] == "ECOD":
                    found |= {("ECOD", x["id"], x["name"].removeprefix("H: "))
                              for x in lineage if x["name"].startswith("H: ")}
                # SCOP files purification tags under "Artifacts": they are added in
                # the lab and say nothing about two proteins being related.
                elif a["type"] == "SCOP" and not any(x["name"] == "Artifacts"
                                                     for x in lineage):
                    found |= {("SCOP", x["id"], x["name"])
                              for x in lineage if x["depth"] == 3}
    return found


def connected_groups(labels):
    """Proteins linked through any shared label end up in the same group."""
    parent = {entry: entry for entry in labels}

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first_owner = {}
    for entry, found in labels.items():
        for source, ident, _ in found:
            other = first_owner.setdefault((source, ident), entry)
            parent[root(entry)] = root(other)
    groups = defaultdict(list)
    for entry in labels:
        groups[root(entry)].append(entry)
    return sorted((sorted(g) for g in groups.values()), key=lambda g: (-len(g), g))


def main():
    reply = json.loads(RAW_REPLY.read_text())
    labels = {e["rcsb_id"]: labels_of(e) for e in reply["data"]["entries"]}
    with FAMILY_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["entry", "source", "id", "name"])
        writer.writerows((entry, *label) for entry in sorted(labels)
                         for label in sorted(labels[entry]))

    print(f"proteins: {len(labels)}\n")
    print("source  proteins labelled  families  families with 2+ proteins")
    for source in ("Pfam", "CATH", "ECOD", "SCOP"):
        members = defaultdict(set)
        for entry, found in labels.items():
            for s, ident, _ in found:
                if s == source:
                    members[ident].add(entry)
        covered = set().union(*members.values()) if members else set()
        shared = sum(len(m) > 1 for m in members.values())
        print(f"{source:6s} {len(covered):18d} {len(members):9d} {shared:26d}")

    groups = connected_groups(labels)
    with GROUP_FILE.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["entry", "group", "group_size", "labelled"])
        for number, group in enumerate(groups):
            writer.writerows((e, number, len(group), bool(labels[e])) for e in group)
    sizes = Counter(len(g) for g in groups)
    print(f"\ngroups after linking shared labels: {len(groups)}")
    print("  group size -> how many groups:", dict(sorted(sizes.items())))
    names = {(s, i): n for found in labels.values() for s, i, n in found}
    for group in groups:
        if len(group) > 1:
            shared = Counter((s, i) for e in group for s, i, _ in labels[e])
            why = [f"{s} {names[s, i]}" for (s, i), c in sorted(shared.items()) if c > 1]
            print(f"  {' '.join(group)}  <- {'; '.join(why)}")
    print("proteins with no label at all:",
          sorted(e for e, found in labels.items() if not found))


if __name__ == "__main__":
    main()
