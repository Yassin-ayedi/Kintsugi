"""Check each downloaded structure, keep the clean ones, record why others fail."""
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
MANIFEST = ROOT / "data" / "manifest.csv"

MIN_LEN, MAX_LEN, MAX_RESOLUTION = 50, 300, 2.0
MIN_STEP, MAX_STEP = 2.5, 4.2     # allowed neighbour C-alpha distance (cis ~2.9)
STANDARD = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
            "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"}


def read_chain(path):
    """Return what the filters need from one mmCIF file."""
    cif = MMCIF2Dict(str(path))
    # the full sequence of the molecule that was studied
    full = {}                                      # position -> residue type
    for entity, num, name in zip(cif["_entity_poly_seq.entity_id"],
                                 cif["_entity_poly_seq.num"],
                                 cif["_entity_poly_seq.mon_id"]):
        full.setdefault((entity, int(num)), name)
    # the residues whose C-alpha was actually located
    columns = ["label_atom_id", "label_asym_id", "label_entity_id", "label_seq_id",
               "label_comp_id", "Cartn_x", "Cartn_y", "Cartn_z", "pdbx_PDB_model_num"]
    seen = {}                                      # (chain, position) -> (name, xyz)
    chains, entities = set(), set()
    first_model = cif["_atom_site.pdbx_PDB_model_num"][0]
    for atom, chain, entity, num, name, x, y, z, model in zip(
            *(cif[f"_atom_site.{c}"] for c in columns)):
        if atom != "CA" or num == "." or model != first_model:
            continue                               # "." means not part of a chain
        chains.add(chain)
        entities.add(entity)
        # alternate locations: the first one listed wins
        seen.setdefault((chain, int(num)), (name, (float(x), float(y), float(z))))
    resolution = cif.get("_refine.ls_d_res_high", ["?"])[0]
    return full, seen, chains, entities, resolution


def check(path):
    """Return (list of rejection reasons, details, arrays or None)."""
    full, seen, chains, entities, resolution = read_chain(path)
    if len(chains) != 1:
        return [f"protein chains: {len(chains)}"], {}, None
    entity = next(iter(entities))
    expected = sorted(n for e, n in full if e == entity)
    observed = sorted(n for _, n in seen)
    chain = next(iter(chains))
    names = [seen[chain, n][0] for n in observed]
    # selenomethionine (MSE) is read as ordinary methionine
    n_mse = names.count("MSE")
    names = ["MET" if name == "MSE" else name for name in names]
    xyz = np.array([seen[chain, n][1] for n in observed], dtype=np.float32)

    missing = set(expected) - set(observed)
    internal = sum(observed[0] < n < observed[-1] for n in missing)
    steps = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    adjacent = np.diff(observed) == 1              # only true neighbours count
    breaks = int(np.sum(adjacent & ((steps < MIN_STEP) | (steps > MAX_STEP))))
    odd = sorted(set(names) - STANDARD)

    reasons = []
    if resolution in ("?", ".") or float(resolution) > MAX_RESOLUTION:
        reasons.append("resolution")
    if not MIN_LEN <= len(observed) <= MAX_LEN:
        reasons.append("length")
    if internal:
        reasons.append("missing residues inside")
    # Missing residues at the ends are allowed: gaps are always cut between
    # observed residues. They are still counted in the manifest.
    if breaks:
        reasons.append("chain break")
    if odd:
        reasons.append("nonstandard residue")
    details = {"resolution": resolution, "expected": len(expected),
               "observed": len(observed), "missing_inside": internal,
               "missing_ends": len(missing) - internal, "breaks": breaks,
               "nonstandard": " ".join(odd), "mse_converted": n_mse}
    arrays = {"xyz": xyz, "residues": np.array(names), "positions": np.array(observed)}
    return reasons, details, arrays


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.npz"):                  # outputs always match this run
        old.unlink()
    rows = []
    for path in sorted(RAW.glob("*.cif")):
        try:
            reasons, details, arrays = check(path)
        except (KeyError, ValueError, IndexError) as error:
            reasons, details, arrays = [f"unreadable: {type(error).__name__}"], {}, None
        if not reasons:
            np.savez_compressed(OUT / f"{path.stem}.npz", **arrays)
        rows.append({"entry": path.stem, "kept": not reasons,
                     "reasons": "; ".join(reasons), **details})

    fields = ["entry", "kept", "reasons", "resolution", "expected", "observed",
              "missing_inside", "missing_ends", "breaks", "nonstandard",
              "mse_converted"]
    with MANIFEST.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    kept = sum(r["kept"] for r in rows)
    print(f"checked: {len(rows)}   kept: {kept}   rejected: {len(rows) - kept}")
    reasons = [r["reasons"].split("; ") for r in rows if not r["kept"]]
    print("\nreason (an entry can have several)      entries   only reason")
    for reason, count in Counter(x for group in reasons for x in group).most_common():
        print(f"  {reason:36s} {count:6d} {sum(g == [reason] for g in reasons):10d}")
    odd = Counter(n for r in rows for n in r.get("nonstandard", "").split())
    print("\nnonstandard residue types (entries):", dict(odd.most_common()))
    good = [r for r in rows if r["kept"]]
    sizes = [r["observed"] for r in good]
    print(f"kept: lengths {min(sizes)} to {max(sizes)}, "
          f"with missing ends: {sum(r['missing_ends'] > 0 for r in good)}, "
          f"with converted MSE: {sum(r['mse_converted'] > 0 for r in good)}")


if __name__ == "__main__":
    main()
