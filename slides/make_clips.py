"""Slide clips in the lesson's ball-and-stick style, on transparent backgrounds.

  python slides/make_clips.py                       every clip
  python slides/make_clips.py graph database        only those
  python slides/make_clips.py graph --stills out --slide background.png
                                                    test frames on your slide

Output: outputs/slides/canva/ (GIF for Canva and a still PNG of each).
Loops rock gently and repeat. The two "-build" clips add things one by one and
play once. All structures and numbers are read from the project files:

  gap       6XX3, a small structure with 5 residues the experiment could not place
  graph     1W66 as a graph: chain links, and the contacts of residues 184-191
  database  the database around that region: the five kinds of nodes
  filling   the model's six rounds on that region, then the true positions
  sequence  ubiquitin's first 12 amino acids joining in their real order
  amino     the atoms of 3 amino acids becoming 3 nodes
  fold      ubiquitin from a stretched chain to its real shape (the movement
            is an illustration, not a physical simulation)
  functions haemoglobin 4HHB, antibody 1IGT (mouse) and salivary amylase 1SMD,
            together; oxygen, antibody and digestion draw one each
  next, contact  the two relationships on ubiquitin's residues 1-17
  model     the network's input and its output on 1W66 residues 184-191
"""
import argparse
import base64
import io
import sys
import tempfile
from functools import cached_property
from pathlib import Path

import numpy as np
from PIL import Image, ImageSequence
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "outputs" / "slides" / "canva"
sys.path[:0] = [str(HERE), str(ROOT / "src")]

from make_gap_fill import ffmpeg, matte, scene  # noqa: E402

SIZE, GIF_WIDTH, FPS, COLOURS = (1440, 1080), 960, 15, 96     # about 7 MB a clip
WIDE = {"model": ((1920, 720), 1440)}      # canvas and GIF width of wide clips
BACKGROUND = "feefe3"                       # the peach of the slide, for soft edges
KNOWN, FAR, CHAIN = "#7fa3c4", "#b4cbe0", "#9a7a35"
HIDDEN, NEIGHBOUR, CONTACT = "#e0527f", "#f8bd3c", "#7a55c7"
MODEL, TRUTH, LINE, REPAIR = "#e8641f", "#1f9d72", "#2a78d6", "#8a949b"
ANCHOR, NAVY, GOLD = "#41586f", "#1d4a70", "#e2a52c"
EXPERIMENT = "6XX3"           # rejected from the dataset: residues missing inside


def smooth(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def during(t, start, length):
    """0 before `start`, rising smoothly to 1 after `length` seconds."""
    return smooth((t - start) / length)


# ---------- from angstroms to pixels ----------
class View:
    """A fixed scale and centre, rocking gently about the vertical axis."""

    def __init__(self, points, centre, box, swing, period):
        points = np.asarray(points, float)
        self.middle = (points.max(0) + points.min(0)) / 2
        self.far = 6 * np.linalg.norm(points - self.middle, axis=1).max()
        self.centre, self.swing, self.period = np.array(centre, float), swing, period
        reach = np.zeros(2)
        for angle in np.linspace(-swing, swing, 21):    # fits at every angle
            turned = self._turn(points, angle)
            flat = turned[:, :2] / (1 - turned[:, 2:] / self.far)
            low, high = flat.min(0), flat.max(0)
            reach = np.maximum(reach, np.maximum(np.abs(low), np.abs(high)))
        self.scale = min(np.array(box) / 2 / reach)

    def _turn(self, points, angle):
        q = np.asarray(points, float) - self.middle
        c, s = np.cos(angle), np.sin(angle)
        return np.stack([c * q[:, 0] + s * q[:, 2], q[:, 1],
                         -s * q[:, 0] + c * q[:, 2]], axis=1)

    def __call__(self, points, t):
        """Screen positions, depth and pixels per angstrom of every point."""
        q = self._turn(points, self.swing * np.sin(2 * np.pi * t / self.period))
        near = 1 / (1 - q[:, 2] / self.far)
        xy = self.centre + q[:, :2] * (near * self.scale)[:, None] * [1, -1]
        return xy, q[:, 2], near * self.scale


# ---------- shapes ----------
def ball(items, at, depth, radius, color):
    if radius > 0.5:
        items.append((depth, {"kind": "ball", "x": float(at[0]), "y": float(at[1]),
                              "r": float(radius), "color": color}))


def stick(items, a, b, depth, width, color, upto=1.0, dash=None, edge=True):
    if upto <= 0.01:
        return
    end = a + (b - a) * upto
    items.append((depth, {"kind": "stick", "x1": float(a[0]), "y1": float(a[1]),
                          "x2": float(end[0]), "y2": float(end[1]), "w": float(width),
                          "color": color, "dash": dash, "edge": edge}))


def pill(items, at, text, fill, color="#ffffff", size=40, grow=1.0, mono=False,
         order=0):
    if grow > 0.05:
        items.append((1e6 + order, {"kind": "pill", "x": float(at[0]),
                                    "y": float(at[1]), "text": text, "fill": fill,
                                    "color": color, "size": float(size * grow),
                                    "mono": mono}))


# ---------- the structures and numbers ----------
class Data:
    @cached_property
    def fold(self):
        """1W66 turned toward the region, with the model's rounds (seed 0)."""
        found = scene()
        found["chain"] = np.array(found["chain"])
        found["states"] = [np.array(s) for s in found["states"]]
        return found

    @cached_property
    def neighbours(self):
        """Known residue -> its closest hidden contact, 5 or more steps away."""
        chain, hidden = self.fold["chain"], self.fold["hidden"]
        found = {}
        for h in hidden:
            far = np.linalg.norm(chain - chain[h], axis=1)
            for n in np.flatnonzero(far < 8.0):
                if n not in hidden and abs(n - h) >= 5:
                    if n not in found or far[n] < found[n][1]:
                        found[int(n)] = (h, float(far[n]))
        return found

    @cached_property
    def experiment(self):
        """6XX3: the located residues, turned so that the real gap is on top."""
        from prepare_dataset import RAW, read_chain

        _, seen, chains, _, _ = read_chain(RAW / f"{EXPERIMENT}.cif")
        assert len(chains) == 1
        numbers = sorted(n for _, n in seen)
        xyz = np.array([seen[next(iter(chains)), n][1] for n in numbers])
        jumps = [i for i in range(len(numbers) - 1) if numbers[i + 1] - numbers[i] > 1]
        assert len(jumps) == 1, "expected one gap inside the chain"
        before = jumps[0]
        missing = numbers[before + 1] - numbers[before] - 1
        centre = xyz.mean(0)
        # the gap goes to the top of the picture, so that the slide shows through it
        up = (xyz[before] + xyz[before + 1]) / 2 - centre
        up /= np.linalg.norm(up)
        x = xyz[before + 1] - xyz[before]
        apart = float(np.linalg.norm(x))
        x -= up * (x @ up)
        x /= np.linalg.norm(x)

        def seen_from(side):                  # a proper rotation, never mirrored
            turned = (xyz - centre) @ np.stack([side * x, up, np.cross(side * x, up)]).T
            ends = turned[[before, before + 1]]
            hiding = sum(((np.linalg.norm(turned[:, :2] - end[:2], axis=1) < 5)
                          & (turned[:, 2] > end[2] + 1)).sum() for end in ends)
            return hiding, turned

        turned = min(seen_from(1), seen_from(-1), key=lambda view: view[0])[1]
        print(f"{EXPERIMENT}: {len(xyz)} residues located, {missing} missing inside, "
              f"loose ends {apart:.1f} A apart")
        return turned, before

    @cached_property
    def ubiquitin(self):
        return ubiquitin()

    @cached_property
    def folding(self):
        return folding_frames(np.array([atoms["CA"] for _, atoms in self.ubiquitin]))

    @cached_property
    def showcase(self):
        return [shown(entry) for entry, _ in PROTEINS_SHOWN]

    @cached_property
    def errors(self):
        from make_split import read

        def row(path):
            return next(r for r in read(ROOT / path)
                        if (r["entry"], r["length"], r["start_index"])
                        == ("1W66", "8", "183"))

        base = row(Path("outputs/baseline_scores.csv"))
        model = row(Path("outputs/runs/egnn-v1_seed0/validation_scores.csv"))
        return (float(base["straight line rmsd"]),
                float(base["geometry repair rmsd"]), float(model["egnn rmsd"]))


# ---------- clips: each returns the shapes of one moment ----------
def gap_clip(data, t):
    chain, before = data.experiment
    view = clip_view(gap_clip, chain, (720, 610), (1280, 840), 0.35, 6.0)
    xy, depth, size = view(chain, t)
    items = []
    ends = {before, before + 1}
    for i in range(len(chain) - 1):
        if i != before:                       # nothing is drawn across the gap
            stick(items, xy[i], xy[i + 1], (depth[i] + depth[i + 1]) / 2 - 0.3,
                  0.5 * size[i], CHAIN)
    for i in range(len(chain)):
        end = i in ends                       # only the two loose ends stand out
        ball(items, xy[i], depth[i], (1.6 if end else 0.98) * size[i],
             ANCHOR if end else FAR)      # dark: known edge; pink marks what is missing
    pulse = 0.5 - 0.5 * np.cos(2 * np.pi * t / 2.0)
    for i in ends:
        items.append((1e5, {"kind": "ring", "x": float(xy[i][0]),
                            "y": float(xy[i][1]),
                            "r": float((2.2 + 0.45 * pulse) * size[i]),
                            "w": 7.0, "color": HIDDEN, "dash": [18, 13]}))
    middle = (xy[before] + xy[before + 1]) / 2
    items.append((1e6, {"kind": "text", "x": float(middle[0]),
                        "y": float(middle[1] - 3.6 * size[before]), "text": "?",
                        "size": float(104 + 10 * pulse), "color": HIDDEN}))
    return items


def graph_clip(data, t, build=False):
    chain, hidden = data.fold["chain"], set(data.fold["hidden"])
    view = clip_view(graph_clip, chain, (720, 540), (1330, 990), 0.38, 6.0)
    xy, depth, size = view(chain, t)
    near = sorted(data.neighbours, key=lambda n: data.neighbours[n][1])
    order = {n: k for k, n in enumerate(near)}
    count = len(chain)
    items = []
    for i in range(count - 1):      # the build-up starts from the bare chain
        stick(items, xy[i], xy[i + 1], (depth[i] + depth[i + 1]) / 2 - 0.3,
              0.5 * size[i], CHAIN)
    for i in range(count):
        pop = during(t, 1.5 + 2.0 * i / count, 0.35) if build else 1.0
        radius, color = 0.92, FAR
        if i in hidden:
            on = during(t, 4.2 + 0.06 * (i - min(hidden)), 0.4) if build else 1.0
            radius, color = 0.92 + 0.65 * on, HIDDEN if on > 0.5 else FAR
        elif i in data.neighbours:
            on = during(t, 5.2 + 0.14 * order[i], 0.3) if build else 1.0
            radius, color = 0.92 + 0.5 * on, NEIGHBOUR if on > 0.5 else FAR
        ball(items, xy[i], depth[i], radius * pop * size[i], color)
    for n, (h, _) in data.neighbours.items():
        upto = during(t, 5.0 + 0.14 * order[n], 0.35) if build else 1.0
        # drawn over the balls between them, so that every contact can be seen
        stick(items, xy[h], xy[n], max(depth[h], depth[n]) + 0.4, 0.3 * size[h],
              CONTACT, upto=upto, dash=[17, 14], edge=False)
    return items


def database_clip(data, t, build=False):
    chain, hidden = data.fold["chain"], data.fold["hidden"]
    first, last = hidden[0] - 4, hidden[-1] + 4
    segment = chain[first:last + 1]
    view = clip_view(database_clip, segment, (720, 500), (1120, 330), 0.22, 6.0)
    xy, depth, size = view(segment, t)
    size = np.minimum(size, 36.0)

    def at(start, length=0.5):
        return during(t, start, length) if build else 1.0

    def named(a, b, name, grow, share=0.5):
        pill(items, a + (b - a) * share, name, "#fffaf2", "#2d2415", 27, grow,
             mono=True, order=1)

    protein, family = np.array([235.0, 105.0]), np.array([1205.0, 105.0])
    gap = np.array([720.0, 800.0])
    runs = [np.array([235.0, 985.0]), np.array([720.0, 1000.0]),
            np.array([1205.0, 985.0])]
    items = []
    for i in range(len(segment) - 1):
        stick(items, xy[i], xy[i + 1], (depth[i] + depth[i + 1]) / 2 - 0.3,
              0.42 * size[i], CHAIN, upto=at(1.6 + 0.05 * i, 0.3))
    contacts = [(184, 186), (187, 190), (190, 192)]       # residue numbers = index + 1
    for k, (a, b) in enumerate(contacts):
        i, j = a - 1 - first, b - 1 - first
        stick(items, xy[i], xy[j], max(depth[i], depth[j]) + 0.4, 0.2 * size[i],
              CONTACT, upto=at(3.0 + 0.2 * k), dash=[15, 12], edge=False)
    gap_on = at(4.2)
    for i in range(len(segment)):
        is_hidden = first + i in hidden
        grow = at(1.2 + 0.05 * i, 0.3)
        covered = is_hidden and at(4.6 + 0.08 * (first + i - hidden[0])) > 0.5
        ball(items, xy[i], depth[i], (1.18 if covered else 0.98) * grow * size[i],
             HIDDEN if covered else KNOWN)

    # relationships (behind the residues), then the nodes on top
    far = -1e5
    has = [1, 3, 6]
    for k, i in enumerate(has):
        stick(items, protein, xy[i], far, 6, NAVY, upto=at(1.2 + 0.15 * k))
    stick(items, protein, family, far, 6, GOLD, upto=at(8.8))
    for k, h in enumerate(hidden):
        stick(items, gap, xy[h - first], far + 1, 5, HIDDEN,
              upto=at(4.5 + 0.08 * k), edge=False)
    colors = [LINE, REPAIR, MODEL]
    for k, (run, color) in enumerate(zip(runs, colors)):    # after the run's name
        stick(items, run, gap, far + 2, 7, color, upto=at(6.8 + 0.7 * k))

    middle = (len(segment) - 1) // 2
    named(protein, xy[has[0]], "HAS_RESIDUE", at(1.9), 0.45)
    named(protein, family, "IN_FAMILY", at(9.2))
    rightmost = max(hidden, key=lambda h: xy[h - first][0]) - first
    named(gap, xy[rightmost], "HIDES", at(5.0), 0.62)
    named(runs[2], gap, "SCORED", at(8.1), 0.5)
    i, j = 190 - 1 - first, 192 - 1 - first
    pill(items, (xy[i] + xy[j]) / 2 + [40, -95], "CONTACT", "#fffaf2", CONTACT, 27,
         at(3.4), mono=True, order=1)
    pill(items, (xy[2] + xy[3]) / 2 + [0, 62], "NEXT", "#fffaf2", "#7a5d1f", 27,
         at(2.4), mono=True, order=1)
    pill(items, protein, "Protein\n1W66", NAVY, size=44, grow=at(-1.0), order=2)
    pill(items, xy[middle] * [0, 1] + [1300, 130], "Residue", KNOWN, "#14202b", 40,
         at(1.5), order=2)
    pill(items, gap, "Gap\n8 hidden", HIDDEN, size=44, grow=gap_on, order=2)
    line, repair, model = data.errors
    for k, (run, name, value, color) in enumerate(zip(
            runs, ["Run: straight line", "Run: geometry repair", "Run: AI model"],
            [line, repair, model], colors)):
        pill(items, run, f"{name}\n{value:.2f} Å off", color, size=36,
             grow=at(6.4 + 0.7 * k), order=2)
    pill(items, family, "Family", GOLD, "#241a05", 44, at(8.6), order=2)
    return items


def filling_clip(data, t):
    fold = data.fold
    chain, hidden = fold["chain"], fold["hidden"]
    states = fold["states"]
    a, b = hidden[0] - 1, hidden[-1] + 1
    view = clip_view(filling_clip, np.vstack([chain, *states]), (720, 540),
                     (1330, 990), 0.42, 5.0)
    xy, depth, size = view(chain, t)
    # the same timing as the first clip: line, six rounds, truth, back to the line
    step = (0 if t < 0.5 else
            int((t - 0.5) / 0.3) + smooth(((t - 0.5) / 0.3) % 1) if t < 2.3 else
            6 if t < 4.3 else 6 * (1 - during(t, 4.3, 0.6)))
    shown = during(t, 2.8, 0.7) - during(t, 4.15, 0.4)
    low = min(5, int(step))
    guess = states[low] + (states[low + 1] - states[low]) * min(1.0, step - low)
    items = []
    inside = set(hidden)
    for i in range(len(chain) - 1):
        if i not in inside and i + 1 not in inside:
            stick(items, xy[i], xy[i + 1], (depth[i] + depth[i + 1]) / 2 - 0.3,
                  0.5 * size[i], CHAIN)
    for i in range(len(chain)):
        if i not in inside:
            end = i in (a, b)
            ball(items, xy[i], depth[i], (1.45 if end else 0.92) * size[i],
                 ANCHOR if end else FAR)

    def trace(points, color, radius, width, grow, lift):
        px, pz, ps = view(np.vstack([chain[a], points, chain[b]]), t)
        for i in range(len(px) - 1):
            stick(items, px[i], px[i + 1], max(pz[i], pz[i + 1]) + lift - 0.3,
                  width * ps[i], color, upto=min(1.0, grow * (len(px) - 1) - i))
        for i in range(1, len(px) - 1):
            part = min(1.0, max(0.0, grow * len(px) - i))
            ball(items, px[i], pz[i] + lift, radius * part * ps[i], color)

    px, pz, ps = view(np.vstack([chain[a], states[0], chain[b]]), t)
    for i in range(len(px) - 1):          # the straight line stays as a reference
        stick(items, px[i], px[i + 1], max(pz[i], pz[i + 1]) + 20, 0.34 * ps[i],
              LINE, dash=[16, 14], edge=False)
    if shown > 0.01:
        trace(chain[hidden], TRUTH, 1.28, 0.6, shown, 30)
    trace(guess, MODEL, 1.3, 0.62, 1.0, 40)
    return items


# ---------- the story clips: ubiquitin (1UBQ), real coordinates ----------
OILY, WATERY, PLUS, MINUS = "#f8bd3c", "#5bc0de", "#f27d92", "#8fcf6a"
KIND = {**dict.fromkeys("ALA VAL ILE LEU MET PHE TRP PRO GLY CYS".split(), OILY),
        **dict.fromkeys("SER THR ASN GLN TYR".split(), WATERY),
        **dict.fromkeys("LYS ARG HIS".split(), PLUS),
        **dict.fromkeys("ASP GLU".split(), MINUS)}
ATOM = {"C": "#8c979d", "N": "#3f74d8", "O": "#e0524a", "S": "#e8c52f"}


def ubiquitin():
    """The protein's heavy atoms: [(residue type, {atom name: position})]."""
    residues = {}
    for line in (ROOT / "data" / "1UBQ.pdb").read_text().splitlines():
        if line.startswith("ATOM"):
            _, atoms = residues.setdefault(int(line[22:26]), (line[17:20], {}))
            atoms[line[12:16].strip()] = np.array(
                [float(line[i:i + 8]) for i in (30, 38, 46)])
    return [residues[n] for n in sorted(residues)]


def facing(points):
    """Turn points so that their widest direction is across, the next one up."""
    q = points - points.mean(0)
    axes = np.linalg.svd(q)[2]
    axes[2] = np.cross(axes[0], axes[1])      # a rotation, never a mirror image
    return q @ axes.T, axes


def named_ball(items, at, depth, radius, name, color):
    ball(items, at, depth, radius, color)
    if radius > 24:
        items.append((depth + 0.01, {"kind": "text", "x": float(at[0]),
                                     "y": float(at[1]), "text": name.title(),
                                     "size": float(radius * 0.72), "color": "#ffffff"}))


def sequence_clip(data, t):
    """Amino acids arrive one by one and join in ubiquitin's real order."""
    names = [name for name, _ in data.ubiquitin[:12]]
    count = len(names)
    # a gentle wave across the picture, with some depth so that rocking shows 3D
    step = np.arange(count)
    home = np.stack([(step - (count - 1) / 2) * 3.6,
                     4.6 * np.sin(step * 0.85), 2.4 * np.cos(step * 0.85)], axis=1)
    view = clip_view(sequence_clip, np.vstack([home, home + [0, 7, 0], home - [0, 7, 0]]),
                     (720, 540), (1190, 900), 0.22, 8.0)
    here = home.copy()
    arrived = []
    for i in range(count):
        part = during(t, -0.45 if i == 0 else 0.15 + 0.42 * (i - 1), 0.55)
        here[i] = home[i] + (1 - part) * np.array([0.0, 6.5 if i % 2 else -6.5, 0])
        arrived.append(part)
    xy, depth, size = view(here, t)
    items = []
    for i in range(count - 1):
        if arrived[i + 1] > 0.85:
            stick(items, xy[i], xy[i + 1], -1e5,        # behind, so names stay clear
                  0.62 * size[i], CHAIN, upto=(arrived[i + 1] - 0.85) / 0.15)
    for i, name in enumerate(names):
        if arrived[i] > 0.01:
            named_ball(items, xy[i], depth[i], 1.62 * size[i], name, KIND[name])
    return items


def amino_clip(data, t):
    """All the atoms of three amino acids shrink into one node each, and back."""
    residues = data.ubiquitin[:3]
    atoms = [(k, name, xyz) for k, (_, found) in enumerate(residues)
             for name, xyz in found.items()]
    points, _ = facing(np.array([xyz for _, _, xyz in atoms]))
    alpha = [next(i for i, a in enumerate(atoms) if a[0] == k and a[1] == "CA")
             for k in range(3)]
    view = clip_view(amino_clip, points, (720, 500), (1180, 700), 0.35, 8.0)
    merged = during(t, 1.8, 1.5) - during(t, 6.2, 1.4)     # 0 atoms, 1 nodes
    now = np.array([p + (points[alpha[k]] - p) * merged
                    for (k, _, _), p in zip(atoms, points)])
    xy, depth, size = view(now, t)
    _, nodes_depth, _ = view(points[alpha], t)
    items = []
    for i in range(len(atoms)):
        for j in range(i + 1, len(atoms)):
            if np.linalg.norm(points[i] - points[j]) < 1.9 and merged < 0.98:
                if atoms[i][0] == atoms[j][0] or merged < 0.15:
                    stick(items, xy[i], xy[j], (depth[i] + depth[j]) / 2 - 0.2,
                          0.24 * size[i] * (1 - merged), CHAIN)
    if merged < 0.9:
        for i, (_, name, _) in enumerate(atoms):
            ball(items, xy[i], depth[i], 0.46 * (1 - 0.6 * merged) * size[i],
                 ATOM[name[0]])
    grow = smooth((merged - 0.45) / 0.55)
    if grow > 0.01:
        at = [alpha[k] for k in range(3)]
        for a, b in zip(at, at[1:]):
            stick(items, xy[a], xy[b], min(depth[a], depth[b]) - 1,
                  0.38 * size[a] * grow, CHAIN)
        for k, i in enumerate(at):
            named_ball(items, xy[i], nodes_depth[k] + 5, 1.3 * grow * size[i],
                       residues[k][0], KIND[residues[k][0]])
    words = "1 amino acid = 1 node" if merged > 0.5 else "3 amino acids, atom by atom"
    pill(items, np.array([720.0, 1020.0]), words, NAVY, size=48)
    return items


def angles(chain):
    """Bond lengths, bond angles and twist angles along a C-alpha chain."""
    steps = np.diff(chain, axis=0)
    length = np.linalg.norm(steps, axis=1)
    u = steps / length[:, None]
    bend = np.arccos(np.clip((-u[:-1] * u[1:]).sum(1), -1, 1))
    twist = []
    for a, b, c in zip(u, u[1:], u[2:]):
        m, n = np.cross(a, b), np.cross(b, c)
        twist.append(np.arctan2(np.cross(m, n) @ b, m @ n))
    return length, bend, np.array(twist)


def build_chain(length, bend, twist):
    """The inverse of angles(): place one residue after the other."""
    chain = [np.zeros(3), np.array([length[0], 0, 0])]
    chain.append(chain[1] + length[1] * np.array([-np.cos(bend[0]), np.sin(bend[0]), 0]))
    for i, turn in enumerate(twist):
        a, b, c = chain[-3:]
        along = (c - b) / np.linalg.norm(c - b)
        normal = np.cross(b - a, along)
        normal /= np.linalg.norm(normal)
        side = np.cross(normal, along)
        bond, angle = length[i + 2], bend[i + 1]
        chain.append(c + bond * (-np.cos(angle) * along
                                 + np.sin(angle) * (np.cos(turn) * side
                                                    + np.sin(turn) * normal)))
    return np.array(chain)


def rotation_onto(moving, fixed):
    """The rotation that best lays `moving` onto `fixed` (both centred)."""
    u, _, vt = np.linalg.svd(moving.T @ fixed)
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    return u @ vt


def laid_out(length, rows=4, radius=6.5):
    """An unfolded starting shape that fits a slide: the chain in loose rows."""
    along = np.concatenate([[0], np.cumsum(length)])
    turn = np.pi * radius
    straight = (along[-1] - (rows - 1) * turn) / rows
    points = []
    for i, s in enumerate(along):
        row = min(rows - 1, int(s // (straight + turn)))
        rest = s - row * (straight + turn)
        right = row % 2 == 0
        if rest <= straight or row == rows - 1:
            x = rest if right else straight - rest
            y, out = -2 * radius * row, np.array([0.0, 1.0])
        else:
            a = (rest - straight) / radius
            side = 1 if right else -1
            x = (straight if right else 0) + side * radius * np.sin(a)
            y = -2 * radius * row - radius * (1 - np.cos(a))
            out = np.array([side * np.sin(a), np.cos(a)])
        points.append([*(np.array([x, y]) + out * (0.9 if i % 2 else -0.9)), 0.0])
    return np.array(points)


def folding_frames(real, count=61):
    """From an unfolded chain to the real shape; neighbours stay 3.8 A apart."""
    length, bend, twist = angles(real)
    _, open_bend, open_twist = angles(laid_out(length))
    away = np.angle(np.exp(1j * (twist - open_twist)))  # the shortest way round
    frames = []
    for k in range(count):
        s = k / (count - 1)
        shape = build_chain(length, open_bend + (bend - open_bend) * smooth(s),
                            open_twist + away * smooth(s))
        frames.append(shape - shape.mean(0))
    final, _ = facing(real)
    frames[-1] = frames[-1] @ rotation_onto(frames[-1], final)
    for k in range(count - 2, -1, -1):                  # no tumbling between frames
        frames[k] = frames[k] @ rotation_onto(frames[k], frames[k + 1])
    flat, axes = facing(frames[0])
    full = rotation_onto(frames[0], flat)               # lay the first one across
    values, vectors = np.linalg.eig(full)
    for k in range(count):
        part = 1 - smooth(k / (count - 1))
        turn = (vectors @ np.diag(values ** part) @ np.linalg.inv(vectors)).real
        frames[k] = frames[k] @ turn
    assert np.allclose(np.linalg.norm(np.diff(frames[count // 2], axis=0), axis=1),
                       length, atol=1e-3)
    return frames


def folding_clip(data, t):
    """Stretched chain, folding, the real shape rocking, then open again."""
    frames = data.folding
    s = during(t, 0.8, 4.4) - during(t, 8.4, 1.5)
    place = s * (len(frames) - 1)
    k = min(len(frames) - 2, int(place))
    shape = frames[k] + (frames[k + 1] - frames[k]) * (place - k)
    # zoom with the shape, so that the folded protein is large too
    half = np.array([np.abs(f[:, :2]).max(0) + 3 for f in frames])
    fit = np.minimum(660 / half[:, 0], 480 / half[:, 1])
    scale = float(np.interp(place, np.arange(len(frames)), fit))
    angle = 0.55 * np.sin(2 * np.pi * (t - 5.0) / 5.0) * s ** 4
    c, n = np.cos(angle), np.sin(angle)
    q = shape @ np.array([[c, 0, -n], [0, 1, 0], [n, 0, c]])
    xy = np.array([720.0, 540.0]) + q[:, :2] * scale * [1, -1]
    items = []
    for i in range(len(q) - 1):
        stick(items, xy[i], xy[i + 1], (q[i, 2] + q[i + 1, 2]) / 2 - 0.3,
              0.7 * scale, CHAIN)
    for i, (name, _) in enumerate(data.ubiquitin):
        ball(items, xy[i], q[i, 2], 1.45 * scale, KIND[name])
    return items


# ---------- what proteins do: three structures from the Protein Data Bank ----------
def showcase(entry):
    """C-alpha positions chain by chain, and haem iron atoms, from data/showcase."""
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict

    cif = MMCIF2Dict(str(ROOT / "data" / "showcase" / f"{entry}.cif"))
    columns = ["group_PDB", "label_atom_id", "label_comp_id", "label_asym_id",
               "label_seq_id", "Cartn_x", "Cartn_y", "Cartn_z", "pdbx_PDB_model_num"]
    chains, irons = {}, []
    for group, atom, name, chain, number, x, y, z, model in zip(
            *(cif[f"_atom_site.{c}"] for c in columns)):
        if model != "1":
            continue
        if group == "ATOM" and atom == "CA":
            chains.setdefault(chain, {}).setdefault(number, (float(x), float(y), float(z)))
        elif name == "HEM" and atom == "FE":
            irons.append((float(x), float(y), float(z)))
    return ([np.array(list(c.values())) for c in chains.values()],
            np.array(irons).reshape(-1, 3))


def shown(entry):
    """One structure turned flat to the viewer, with one colour per chain."""
    chains, irons = showcase(entry)
    everything = np.vstack(chains)
    middle = everything.mean(0)
    _, axes = facing(everything)
    chains = [(c - middle) @ axes.T for c in chains]
    irons = (irons - middle) @ axes.T
    longest = sorted(range(len(chains)), key=lambda i: -len(chains[i]))
    if entry == "4HHB":                       # two alpha (141) and two beta (146)
        colors = [PLUS if len(c) < 144 else WATERY for c in chains]
    elif entry == "1IGT":                     # two long (heavy), two short (light)
        colors = [WATERY if i in longest[:2] else OILY for i in range(len(chains))]
        stem = np.vstack([chains[i][235:] for i in longest[:2]]).mean(0)[:2]
        c, s = -stem / np.linalg.norm(stem)   # stem down, so that it reads as a Y
        turn = np.array([[s, -c, 0], [c, s, 0], [0, 0, 1]])
        chains = [p @ turn.T for p in chains]
    else:
        colors = [MINUS]
    return chains, colors, irons


PROTEINS_SHOWN = [("4HHB", "Haemoglobin\ncarries oxygen"),
                  ("1IGT", "Antibody\nfights infection"),
                  ("1SMD", "Amylase\ndigests food")]


def function_clip(data, t, which=(0, 1, 2)):
    """The proteins turning side by side, drawn at the same scale."""
    found = [data.showcase[k] for k in which]
    # half-width and half-height each one needs while rocking
    need = []
    for chains, _, _ in found:
        p = np.vstack(chains)
        need.append((np.hypot(p[:, 0], p[:, 2] * np.sin(0.6)).max() + 3,
                     np.abs(p[:, 1]).max() + 3))
    gap = 40
    scale = min((1400 - gap * (len(need) - 1)) / sum(2 * w for w, _ in need),
                760 / max(2 * h for _, h in need))
    total = sum(2 * w * scale for w, _ in need) + gap * (len(need) - 1)
    left = 720 - total / 2
    items = []
    angle = 0.6 * np.sin(2 * np.pi * t / 8.0)
    c, s = np.cos(angle), np.sin(angle)
    turn = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    for slot, ((chains, colors, irons), (w, _)) in enumerate(zip(found, need)):
        centre = np.array([left + w * scale, 470.0])
        left += 2 * w * scale + gap
        for points, color in zip(chains, colors):
            q = points @ turn
            xy = centre + q[:, :2] * scale * [1, -1]
            for i in range(len(q) - 1):
                if np.linalg.norm(points[i + 1] - points[i]) < 4.5:
                    stick(items, xy[i], xy[i + 1], (q[i, 2] + q[i + 1, 2]) / 2 - 0.3,
                          0.9 * scale, CHAIN, edge=False)
            for i in range(len(q)):
                ball(items, xy[i], q[i, 2], 1.9 * scale, color)
        for iron in irons @ turn:             # buried in reality: drawn on top
            at = centre + iron[:2] * scale * [1, -1]
            ball(items, at, 1e4 + iron[2], 3.2 * scale, "#b3261e")
        pill(items, np.array([centre[0], 920.0]), PROTEINS_SHOWN[which[slot]][1],
             NAVY, size=40 if len(which) > 1 else 56)
    return items


# ---------- the two relationships, on ubiquitin's first hairpin ----------
def relation_clip(data, t, contacts):
    """Residues 1-17 of ubiquitin, which go out and come back: NEXT, or CONTACT."""
    real = np.array([atoms["CA"] for _, atoms in data.ubiquitin[:17]])
    points, _ = facing(real)
    if points[0, 0] > points[8, 0]:               # residue 1 on the left (half turn)
        points = points * [-1, -1, 1]

    def tilted(angle):
        c, s = np.cos(angle), np.sin(angle)
        return points @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]])

    def room(p):            # the closest two balls on screen, at both ends of the rock
        worst = np.inf
        for swing in (-0.28, 0, 0.28):
            x = p[:, 0] * np.cos(swing) + p[:, 2] * np.sin(swing)
            flat = np.stack([x, p[:, 1]], axis=1)
            apart = np.linalg.norm(flat[:, None] - flat[None], axis=2)
            worst = min(worst, apart[np.triu_indices(len(p), 1)].min())
        return worst

    # tilt about the long axis until no ball hides another; first strand on top
    points = max((p for p in map(tilted, np.linspace(0, 2 * np.pi, 181))
                  if p[4, 1] > p[12, 1]), key=room)
    view = clip_view(relation_clip, points, (720, 480), (1200, 700), 0.28, 8.0)
    xy, depth, size = view(points, t)
    count = len(points)
    # one line per residue: its closest partner at least 5 steps away, within 8 A
    far = np.linalg.norm(points[:, None] - points[None], axis=2)
    pairs = set()
    for i in range(count):
        near = [j for j in range(count) if abs(i - j) >= 5 and far[i, j] < 8]
        if near:
            pairs.add(tuple(sorted((i, min(near, key=lambda j: far[i, j])))))
    pairs = sorted(pairs, key=lambda p: p[0] - p[1])        # farthest in sequence first
    # the example named below: the farthest in sequence whose line can be seen
    star = next(p for p in pairs
                if np.linalg.norm(points[p[0], :2] - points[p[1], :2]) > 4.5)
    items, lit = [], {}
    for i in range(count - 1):
        grow = 1.0 if contacts else during(t, 0.5 + 0.3 * i, 0.3)
        if not contacts:                          # a faint track until it is linked
            stick(items, xy[i], xy[i + 1], -2e5, 0.12 * size[i], "#d9c9a3", edge=False)
            if grow > 0.5:
                lit[i] = lit[i + 1] = True
        stick(items, xy[i], xy[i + 1], -1e5, (0.28 if contacts else 0.6) * size[i],
              CHAIN, upto=grow)
    if contacts:
        for k, (i, j) in enumerate(pairs):
            grow = during(t, 0.8 + 0.45 * k, 0.5)
            stick(items, xy[i], xy[j], -5e4,
                  (0.42 if (i, j) == star else 0.26) * size[i], CONTACT, upto=grow,
                  dash=[20, 14], edge=False)
            if grow > 0.5:
                lit[i] = lit[j] = True
    for i in range(count):
        on = i in lit
        color = (NEIGHBOUR if contacts else WATERY) if on else FAR
        ball(items, xy[i], depth[i], (1.3 if on else 1.1) * size[i], color)
        items.append((depth[i] + 0.01, {
            "kind": "text", "x": float(xy[i][0]), "y": float(xy[i][1]),
            "text": str(i + 1), "size": float(1.05 * size[i]), "color": "#ffffff"}))
    if contacts:
        i, j = star
        pill(items, np.array([720.0, 910.0]), "CONTACT: close in 3D space", CONTACT,
             size=50)
        pill(items, np.array([720.0, 1015.0]),
             f"{i + 1} and {j + 1}: {j - i} steps apart, only {far[i, j]:.1f} Å",
             "#fffaf2", "#2d2415", 40, during(t, 1.4, 0.5), order=1)
    else:
        pill(items, np.array([720.0, 910.0]), "NEXT: next in the sequence",
             "#7a5d1f", size=50)
        pill(items, np.array([720.0, 1015.0]), "1 → 2 → 3 … → 17",
             "#fffaf2", "#2d2415", 40, order=1)
    return items


# ---------- what goes into the model and what comes out ----------
# a small drawing of a graph network: node places and links, inside its box
GNN_NODES = np.array([[-165, -95], [-35, -150], [130, -105], [-110, 40], [30, -20],
                      [170, 55], [-40, 140], [105, 150]], float)
GNN_LINKS = [(0, 1), (1, 2), (0, 3), (0, 4), (1, 4), (2, 4), (2, 5), (3, 4), (4, 5),
             (3, 6), (4, 6), (4, 7), (5, 7), (6, 7)]
ROUNDS_FROM, ROUND = 2.0, 0.65


def model_clip(data, t):
    """Left to right: the input graph, the network passing messages, the output."""
    from project_data import ONE_LETTER

    chain, hidden = data.fold["chain"], data.fold["hidden"]
    states = data.fold["states"]
    first, last = hidden[0] - 4, hidden[-1] + 4
    names = np.load(ROOT / "data" / "processed" / "1W66.npz")["residues"]
    everything = np.vstack([chain[first:last + 1], *states])
    left = clip_view("model-in", everything, (345, 350), (610, 360), 0.2, 9.0)
    right = clip_view("model-out", everything, (1575, 350), (610, 360), 0.2, 9.0)
    items = []

    def row(view, guesses, color, asking):
        points = chain[first:last + 1].copy()
        inside = [h - first for h in hidden]
        points[inside] = guesses
        xy, depth, size = view(points, t)
        size = np.minimum(size, 21.0)
        for i in range(len(points) - 1):
            stick(items, xy[i], xy[i + 1], -1e4, 0.45 * size[i], CHAIN)    # behind
        if asking:                 # contacts as the model sees them: from guesses
            for i in inside:
                far = np.linalg.norm(points - points[i], axis=1)
                far[inside] = np.inf
                far[max(0, i - 1):i + 2] = np.inf
                j = int(np.argmin(far))
                if far[j] < 8:
                    stick(items, xy[i], xy[j], -5e4, 0.24 * size[i], CONTACT,
                          dash=[13, 10], edge=False)
        for i in range(len(points)):
            missing = i in inside
            # guesses sit close together on the line, so they are drawn smaller
            radius = (1.05 if asking and missing else 1.3 if missing else 1.05) * size[i]
            ball(items, xy[i], depth[i], radius, color if missing else KNOWN)
            if missing:            # the amino acid is known, even if its place is not
                items.append((depth[i] + 0.01, {
                    "kind": "text", "x": float(xy[i][0]), "y": float(xy[i][1]),
                    "text": ONE_LETTER[str(names[first + i])],
                    "size": float(1.1 * radius), "color": "#ffffff"}))

    def arrow(x1, x2, grow):
        tip = np.array([x1 + (x2 - x1) * grow, 350.0])
        stick(items, np.array([x1, 350.0]), tip, 2e4, 16, CHAIN)
        for side in (-1, 1):
            stick(items, tip, tip + [-30, 26 * side], 2e4 + 1, 16, CHAIN)

    row(left, states[0], HIDDEN, True)
    pill(items, np.array([345.0, 80.0]), "Input", NAVY, size=54)
    pill(items, np.array([345.0, 640.0]), "8 places unknown", "#fffaf2", "#2d2415", 40)
    arrow(668, 728, 1.0)

    # the network: messages travel along the links once in every round
    centre = np.array([960.0, 350.0])
    items.append((-2e5, {"kind": "box", "x": 960.0, "y": 350.0, "w": 440.0,
                         "h": 420.0, "fill": "#fff6e2"}))
    spot = centre + GNN_NODES
    now = (t - ROUNDS_FROM) / ROUND
    working = 0 <= now < 6
    for a, b in GNN_LINKS:
        stick(items, spot[a], spot[b], -1e5, 7, CHAIN, edge=False)
    if working:
        part = smooth((now % 1) / 0.75)
        for k, (a, b) in enumerate(GNN_LINKS):
            if now % 1 < 0.75:
                start, end = (a, b) if (k + int(now)) % 2 == 0 else (b, a)
                ball(items, spot[start] + (spot[end] - spot[start]) * part, 5e3, 12,
                     MODEL)
    lit = working and now % 1 >= 0.65              # the messages have arrived
    for k, at in enumerate(spot):
        ball(items, at, 1e4, 36 if lit else 30,
             NEIGHBOUR if lit else [WATERY, PLUS, MINUS][k % 3])
    pill(items, np.array([960.0, 80.0]), "Graph neural network", GOLD, "#241a05", 46)
    words = (f"round {int(now) + 1} of 6" if working
             else "6 rounds" if now < 0 else "done")
    pill(items, np.array([960.0, 640.0]), words, "#fffaf2", "#2d2415", 40)
    for k in range(3):                             # the input going in
        part = (t - 0.9 - 0.2 * k) / 0.7
        if 0 < part < 1:
            ball(items, np.array([660.0 + 120 * part, 350.0]), 3e4, 15, NEIGHBOUR)

    arrive = during(t, ROUNDS_FROM - 0.3, 0.4)
    if arrive > 0.05:
        arrow(1192, 1252, arrive)
        done = min(6, max(0, int(now)))            # the guesses move after a round
        step = done if done == 6 or now < 0 else done + smooth((now % 1 - 0.6) / 0.4)
        low = min(5, int(step))
        guess = states[low] + (states[low + 1] - states[low]) * (step - low)
        row(right, guess, MODEL, False)
        _, _, error = data.errors
        pill(items, np.array([1575.0, 80.0]), "Output", MODEL, size=54, grow=arrive)
        pill(items, np.array([1575.0, 640.0]),
             f"predicted, {error:.2f} \u00c5 off" if now >= 6 else "moving\u2026",
             "#fffaf2", "#2d2415", 40, grow=arrive)
    return items


_views = {}


def clip_view(clip, points, centre, box, swing, period):
    if clip not in _views:
        _views[clip] = View(points, centre, box, swing, period)
    return _views[clip]


#        name              function, seconds, plays once, still moment, file
CLIPS = {
    "gap": (gap_clip, 6.0, False, 0.0, "1_real_gap"),
    "graph": (graph_clip, 6.0, False, 0.0, "2_protein_graph"),
    "graph-build": (lambda d, t: graph_clip(d, t, True), 11.0, True, 10.9,
                    "2_protein_graph_build"),
    "database": (database_clip, 6.0, False, 0.0, "3_database"),
    "database-build": (lambda d, t: database_clip(d, t, True), 12.0, True, 11.9,
                       "3_database_build"),
    "filling": (filling_clip, 5.0, False, 3.9, "4_gap_filling"),
    "sequence": (sequence_clip, 8.0, False, 7.0, "5_amino_acid_chain"),
    "amino": (amino_clip, 8.0, False, 4.5, "6_amino_acid_to_node"),
    "fold": (folding_clip, 10.0, False, 6.5, "7_folding"),
    "model": (model_clip, 9.0, False, 7.0, "11_model_input_output"),
    "next": (lambda d, t: relation_clip(d, t, False), 8.0, False, 7.0, "9_next"),
    "contact": (lambda d, t: relation_clip(d, t, True), 8.0, False, 7.0, "10_contact"),
    "functions": (function_clip, 8.0, False, 0.0, "8_what_proteins_do"),
    "oxygen": (lambda d, t: function_clip(d, t, (0,)), 8.0, False, 0.0,
               "8a_haemoglobin"),
    "antibody": (lambda d, t: function_clip(d, t, (1,)), 8.0, False, 0.0,
                 "8b_antibody"),
    "digestion": (lambda d, t: function_clip(d, t, (2,)), 8.0, False, 0.0,
                  "8c_amylase"),
}


# ---------- drawing and encoding ----------
class Painter:
    def __enter__(self):
        self.playwright = sync_playwright().start()
        self.browser = self.playwright.chromium.launch(channel="msedge", headless=True)
        self.page = self.browser.new_page(viewport={"width": SIZE[0], "height": SIZE[1]})
        self.page.set_default_timeout(30_000)
        self.page.goto((HERE / "cartoon.html").as_uri())
        self.page.evaluate("document.fonts.ready.then(() => true)")
        return self

    def __exit__(self, *args):
        self.browser.close()
        self.playwright.stop()

    def __call__(self, items, size=SIZE):
        shapes = [shape for _, shape in sorted(items, key=lambda i: i[0])]
        url = self.page.evaluate("f => draw(f)",
                                 {"w": size[0], "h": size[1], "items": shapes})
        return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))


def on_slide(image, slide, width=0.58):
    """The clip placed as in Canva: on the right half, or across if wide."""
    if image.width > 2 * image.height:
        width = 0.96
    base = Image.open(slide).convert("RGBA").resize((1920, 1080), Image.LANCZOS)
    w = int(1920 * width)
    small = image.convert("RGBA").resize((w, w * image.height // image.width),
                                         Image.LANCZOS)
    base.alpha_composite(small, (1920 - w - 40, (1080 - small.height) // 2))
    return base.convert("RGB")


def make(name, data, paint, background, work):
    clip, seconds, once, still_at, stem = CLIPS[name]
    gif = OUT / f"{stem}.gif"
    size, across = WIDE.get(name, (SIZE, GIF_WIDTH))
    with tempfile.TemporaryDirectory(dir=work) as folder:
        count = round(seconds * FPS)
        for k in range(count):
            image = paint(clip(data, k / FPS), size)
            matte(image, background).save(Path(folder) / f"f{k:04d}.png",
                                          compress_level=1)
        ffmpeg("-framerate", str(FPS), "-i", str(Path(folder) / "f%04d.png"), "-vf",
               f"scale={across}:-1:flags=lanczos,split[a][b];"
               f"[a]palettegen=max_colors={COLOURS}:stats_mode=full:"
               "reserve_transparent=1[p];"
               "[b][p]paletteuse=alpha_threshold=128:dither=none",
               "-gifflags", "-transdiff", "-loop", "-1" if once else "0", str(gif))
        paint(clip(data, still_at), size).save(OUT / f"{stem}.png")

        # checks: transparent corner, every frame there, no ghost of earlier frames
        decoded, delays = [], 0
        picture = Image.open(gif)
        for frame in ImageSequence.Iterator(picture):
            delays += frame.info.get("duration", 0)
            decoded.append(frame.convert("RGBA"))
        wrong = 0.0
        if len(decoded) == count:
            for k in range(0, count, max(1, count // 8)):
                source = Image.open(Path(folder) / f"f{k:04d}.png").resize(
                    decoded[0].size, Image.LANCZOS)
                differ = (np.asarray(source)[..., 3] >= 128) != (
                    np.asarray(decoded[k])[..., 3] >= 128)
                wrong = max(wrong, float(differ.mean()))
    ok = (decoded[0].getpixel((0, 0))[3] == 0 and wrong < 0.005
          and len(decoded) == count and abs(delays / 1000 - seconds) < 0.11)
    print(f"{'PASS' if ok else 'FAIL'}  {gif.name}: {len(decoded)} frames "
          f"({count} drawn), {delays / 1000:.1f} s, {picture.size[0]}x{picture.size[1]}, "
          f"{gif.stat().st_size / 1e6:.1f} MB, mask mismatch {100 * wrong:.2f} %")
    return ok, decoded


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("clips", nargs="*", choices=[*CLIPS, []])
    parser.add_argument("--background", default=BACKGROUND)
    parser.add_argument("--stills", help="only draw test frames into this folder")
    parser.add_argument("--times", default="", help="comma-separated, for --stills")
    parser.add_argument("--slide", help="slide background image, for test frames")
    parser.add_argument("--checks", help="save frames of the finished GIFs on the slide")
    parser.add_argument("--work", default=tempfile.gettempdir())
    args = parser.parse_args()
    background = [int(args.background[i:i + 2], 16) for i in (0, 2, 4)]
    OUT.mkdir(parents=True, exist_ok=True)
    data, results = Data(), []
    with Painter() as paint:
        for name in args.clips or CLIPS:
            if args.stills:
                clip, _, _, still_at, stem = CLIPS[name]
                for t in [float(v) for v in args.times.split(",") if v] or [still_at]:
                    size = WIDE.get(name, (SIZE, 0))[0]
                    image = matte(paint(clip(data, t), size), background)
                    out = Path(args.stills) / f"{stem}_{t:g}.png"
                    (on_slide(image, args.slide) if args.slide else image).save(out)
                    print("drawn", out.name)
            else:
                ok, decoded = make(name, data, paint, background, args.work)
                results.append(ok)
                if args.slide and args.checks:      # the encoded frames, on the slide
                    for part, k in enumerate((0, len(decoded) // 2, len(decoded) - 1)):
                        on_slide(decoded[k], args.slide).save(
                            Path(args.checks) / f"{CLIPS[name][4]}_gif{part}.png")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
