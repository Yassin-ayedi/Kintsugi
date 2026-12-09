"""Does each protein work alone, or as several copies? Reads the downloaded files.

A file can list one chain while the biological assembly is built from copies of it,
produced by symmetry operations that the file also records.
"""
from collections import Counter

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from evaluate_baselines import GAP_FILE
from load_neo4j import PROTEINS
from make_split import SPLIT_FILE, read
from prepare_dataset import RAW

CONTACT = 8.0


def operator_ids(text):
    """'1,2' or '(1-4)' -> ['1', '2', ...]. Combined operators are not handled."""
    if ")(" in text:
        raise ValueError(f"combined operator expression: {text}")
    ids = []
    for part in text.strip("()").split(","):
        if "-" in part:
            low, high = map(int, part.split("-"))
            ids += [str(n) for n in range(low, high + 1)]
        else:
            ids.append(part)
    return ids


def operators(cif):
    found = {}
    for k, ident in enumerate(cif["_pdbx_struct_oper_list.id"]):
        matrix = np.array([[float(cif[f"_pdbx_struct_oper_list.matrix[{r}][{c}]"][k])
                            for c in (1, 2, 3)] for r in (1, 2, 3)])
        shift = np.array([float(cif[f"_pdbx_struct_oper_list.vector[{r}]"][k])
                          for r in (1, 2, 3)])
        found[ident] = (matrix, shift)
    return found


def assemblies(cif):
    """[(id, who defined it, number of chains)]"""
    return [(i, details, int(count)) for i, details, count in zip(
        cif["_pdbx_struct_assembly.id"], cif["_pdbx_struct_assembly.details"],
        cif["_pdbx_struct_assembly.oligomeric_count"])]


def interface_residues(cif, xyz, assembly_id):
    """Residues within CONTACT of a symmetry copy in the given assembly."""
    ops, near = operators(cif), np.zeros(len(xyz), dtype=bool)
    for ident, expression in zip(cif["_pdbx_struct_assembly_gen.assembly_id"],
                                 cif["_pdbx_struct_assembly_gen.oper_expression"]):
        if ident != assembly_id:
            continue
        for op in operator_ids(expression):
            matrix, shift = ops[op]
            copy = xyz @ matrix.T + shift
            if np.allclose(copy, xyz, atol=0.1):       # the chain itself
                continue
            dist = np.linalg.norm(xyz[:, None] - copy[None], axis=-1)
            near |= dist.min(axis=1) < CONTACT
    return near


def main():
    split = {r["entry"]: r["split"] for r in read(SPLIT_FILE)}
    gaps = read(GAP_FILE)
    found = {}
    for entry in sorted(split):
        cif = MMCIF2Dict(str(RAW / f"{entry}.cif"))
        listed = assemblies(cif)
        largest = max(listed, key=lambda a: a[2])
        xyz = np.load(PROTEINS / f"{entry}.npz")["xyz"].astype(float)
        near = (interface_residues(cif, xyz, largest[0]) if largest[2] > 1
                else np.zeros(len(xyz), dtype=bool))
        found[entry] = (listed, largest, near)

    multi = [e for e in found if found[e][1][2] > 1]
    print(f"proteins checked: {len(found)}")
    print("largest recorded assembly (chains -> proteins):",
          dict(sorted(Counter(f[1][2] for f in found.values()).items())))
    print(f"proteins recorded as more than one chain: {len(multi)}")
    for e in multi:
        listed, largest, near = found[e]
        others = ", ".join(f"{i}: {n} chain(s) [{d.replace('_defined_assembly', '')}]"
                           for i, d, n in listed)
        print(f"  {e} {split[e]:10s} {others}  | residues at interface: "
              f"{near.sum()} of {len(near)}")

    print("\nper part: proteins affected, and hidden regions touching an interface")
    for part in ("train", "validation", "test"):
        members = [e for e in found if split[e] == part]
        group = [g for g in gaps if split[g["entry"]] == part]
        touching = 0
        for g in group:
            start, length = int(g["start_index"]), int(g["length"])
            touching += bool(found[g["entry"]][2][start:start + length].any())
        print(f"  {part:10s} {sum(e in multi for e in members):2d} of "
              f"{len(members):2d} proteins    {touching:4d} of {len(group)} regions")


if __name__ == "__main__":
    main()
