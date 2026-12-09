"""Read the C-alpha atoms of a .pdb file and measure distances between them."""
from pathlib import Path

import numpy as np

PDB_FILE = Path(__file__).resolve().parent.parent / "data" / "1UBQ.pdb"


def read_ca(path, chain="A"):
    """Return (residue names, residue numbers, N x 3 coordinate array)."""
    names, numbers, coords = [], [], []
    for line in path.read_text().splitlines():
        if line.startswith("ENDMDL"):          # keep only the first model
            break
        if not line.startswith("ATOM"):        # skips water etc. (HETATM)
            continue
        # PDB is a fixed-width format: each field lives in fixed columns.
        if line[12:16].strip() != "CA" or line[21] != chain:
            continue
        if line[16] not in " A":               # one position per atom
            continue
        names.append(line[17:20])
        numbers.append(int(line[22:26]))
        coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return names, numbers, np.array(coords)


def main():
    names, numbers, xyz = read_ca(PDB_FILE)
    print("coordinate array shape:", xyz.shape)

    # 1. Neighbours: row i+1 minus row i, then the length of each difference.
    steps = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    print("\nneighbouring C-alpha distances (angstrom)")
    print(f"  count {len(steps)}  min {steps.min():.3f}  "
          f"mean {steps.mean():.3f}  max {steps.max():.3f}")

    # 2. Residues 1 and 2, written out term by term.
    dx, dy, dz = xyz[1] - xyz[0]
    print(f"\nresidue 1 to 2: dx {dx:.3f}  dy {dy:.3f}  dz {dz:.3f}  "
          f"distance {np.sqrt(dx**2 + dy**2 + dz**2):.3f}")

    # 3. First to last, compared with a perfectly straight chain.
    end_to_end = np.linalg.norm(xyz[-1] - xyz[0])
    print(f"\nfirst to last: {end_to_end:.2f}   sum of all steps: {steps.sum():.2f}")

    # 4. All pairs. Broadcasting builds every difference: shape N x N x 3.
    all_d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    i, j = np.unravel_index(all_d.argmax(), all_d.shape)
    print(f"\ndistance matrix shape: {all_d.shape}")
    print(f"farthest pair: {names[i]}{numbers[i]} and {names[j]}{numbers[j]}, "
          f"{all_d[i, j]:.2f}")

    # Pairs far apart in sequence (5+ residues) but close in space.
    sep = np.abs(np.subtract.outer(np.arange(len(xyz)), np.arange(len(xyz))))
    far_in_sequence = np.triu(sep >= 5)
    close = far_in_sequence & (all_d < 8.0)
    print(f"pairs 5+ apart in sequence but under 8 A in space: {close.sum()}")


if __name__ == "__main__":
    main()
