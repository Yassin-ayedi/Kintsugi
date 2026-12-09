"""Make the "gap being filled" clip for slides: transparent GIF, MP4 and still PNG.

  python slides/make_gap_fill.py                       white slide
  python slides/make_gap_fill.py --background 0f172a   other slide color (hex)

The orange chain passes through the model's real positions after each of its six
message-passing rounds, starting from the straight line (validation protein 1W66,
residues 184-191, model seed 0). Frames between two rounds are interpolated.
"""
import argparse
import base64
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageSequence
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "outputs" / "slides"
sys.path.insert(0, str(ROOT / "src"))

ENTRY, FIRST_RESIDUE, LENGTH, SEED = "1W66", 184, 8, 0
FPS, SECONDS = 50, 5
SIZE, STILL, STILL_AT = (1440, 1080), (2160, 1620), 3.9


def scene():
    """The protein, rotated to face the viewer, and the model's six rounds."""
    import torch

    from explorer_model import load_model
    from gnn_data import load_protein, make_example
    from project_data import protein

    info = protein(ENTRY)
    start = info["seq_ids"].index(FIRST_RESIDUE)
    model, step = load_model(SEED)
    inputs, answer = make_example(*load_protein(ENTRY), start, LENGTH)
    hidden = inputs["hidden"].numpy()
    with torch.no_grad():
        h, x = model.embed(inputs["node"]), inputs["pos"]
        movable = inputs["hidden"].unsqueeze(-1).float()
        states = [x[hidden].numpy().astype(float)]       # the straight line
        for layer in model.layers:
            h, x = layer(h, x, inputs["edge"], inputs["source"], inputs["target"],
                         movable)
            states.append(x[hidden].numpy().astype(float))
        final = model(inputs)[hidden].numpy()
    assert np.abs(states[-1] - final).max() < 1e-5, "rounds do not end at the output"
    truth = inputs["pos"].numpy().astype(float)
    truth[hidden] = answer.numpy()
    error = [np.sqrt(((s - truth[hidden]) ** 2).sum(-1).mean()) for s in states]
    print("error after each round (A):", " ".join(f"{e:.2f}" for e in error))

    # x along the region, z from the protein's centre toward the region
    index = np.flatnonzero(hidden)
    a, b = index[0] - 1, index[-1] + 1
    center = truth.mean(0)
    region = truth[a - 2:b + 3]
    z = region.mean(0) - center
    z /= np.linalg.norm(z)
    flat = region - region.mean(0)
    flat -= np.outer(flat @ z, z)
    x_axis = np.linalg.svd(flat)[2][0]
    if (truth[b] - truth[a]) @ x_axis < 0:
        x_axis = -x_axis
    view = np.stack([x_axis, np.cross(z, x_axis), z])

    def turned(points):
        return np.round((points - center) @ view.T, 3).tolist()

    return {"chain": turned(truth), "ss": info["structure"], "hidden": index.tolist(),
            "states": [turned(s) for s in states]}


def render(data, size, times):
    """Draw frames in the installed Edge browser; yields transparent images."""
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": size[0], "height": size[1]})
        page.set_default_timeout(20_000)
        page.goto((HERE / "gap_fill.html").as_uri())
        page.evaluate("data => setup(data)", data)
        for t in times:
            url = page.evaluate("t => frame(t)", t)
            yield Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
        browser.close()


def matte(image, background):
    """Blend soft edges into the slide color; keep the transparency channel."""
    pixels = np.asarray(image.convert("RGBA"), dtype=float)
    alpha = pixels[..., 3:4] / 255
    color = pixels[..., :3] * alpha + np.array(background) * (1 - alpha)
    return Image.fromarray(np.dstack([color, pixels[..., 3]]).round().astype(np.uint8),
                           "RGBA")


def ffmpeg(*arguments):
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", *arguments],
                   check=True, timeout=150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--background", default="ffffff")
    parser.add_argument("--work", default=tempfile.gettempdir())
    args = parser.parse_args()
    background = [int(args.background[i:i + 2], 16) for i in (0, 2, 4)]
    label = "white" if args.background.lower() == "ffffff" else args.background
    OUT.mkdir(parents=True, exist_ok=True)
    data = scene()

    with tempfile.TemporaryDirectory(dir=args.work) as folder:
        times = [k / FPS for k in range(FPS * SECONDS)]  # frame 0 follows the last
        for k, image in enumerate(render(data, SIZE, times)):
            matte(image, background).save(Path(folder) / f"f{k:04d}.png",
                                          compress_level=1)
        frames = str(Path(folder) / "f%04d.png")
        gif = OUT / "gap_fill_transparent.gif"
        ffmpeg("-framerate", str(FPS), "-i", frames, "-vf",
               "fps=25,scale=720:-1:flags=lanczos,split[a][b];"
               "[a]palettegen=stats_mode=full:reserve_transparent=1[p];"
               "[b][p]paletteuse=alpha_threshold=128:dither=none",
               "-gifflags", "-transdiff", "-loop", "0", str(gif))
        video = OUT / f"gap_fill_on_{label}.mp4"
        ffmpeg("-framerate", str(FPS), "-i", frames, "-vf",
               "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
               "-c:v", "libx264", "-crf", "18", "-color_primaries", "bt709",
               "-color_trc", "bt709", "-colorspace", "bt709",
               "-movflags", "+faststart", str(video))

        still = OUT / "gap_fill_still.png"
        next(iter(render(data, STILL, [STILL_AT]))).save(still)

        # checks: transparency, no ghost of earlier frames, length, size
        clip = Image.open(gif)
        decoded, delays = [], []
        for frame in ImageSequence.Iterator(clip):
            delays.append(frame.info.get("duration", 0))
            decoded.append(frame.convert("RGBA"))
        worst = 0.0
        for k in range(0, len(decoded), 12):
            source = Image.open(Path(folder) / f"f{2 * k:04d}.png").resize(
                decoded[0].size, Image.LANCZOS)
            want = np.asarray(source)[..., 3] >= 128
            got = np.asarray(decoded[k])[..., 3] >= 128
            worst = max(worst, float(np.mean(want != got)))
        sheet = Image.new("RGB", (decoded[0].width * 2, decoded[0].height * 2))
        for slot, k in enumerate((0, 40, 90, 120)):
            under = Image.new("RGBA", decoded[0].size,
                              (30, 41, 59, 255) if slot % 3 else (255, 255, 255, 255))
            under.alpha_composite(decoded[min(k, len(decoded) - 1)])
            sheet.paste(under.convert("RGB"), ((slot % 2) * under.width,
                                                (slot // 2) * under.height))
        sheet.save(Path(args.work) / "gap_fill_check.png")

    corners = {"gif": decoded[0].getpixel((0, 0))[3],
               "png": Image.open(still).convert("RGBA").getpixel((0, 0))[3]}
    print(f"corner opacity (0 = transparent): {corners}")
    print(f"gif: {len(decoded)} frames, {sum(delays) / 1000:.2f} s, "
          f"{clip.size[0]}x{clip.size[1]}, mask mismatch at most {100 * worst:.2f} %")
    reader = imageio_ffmpeg.read_frames(str(video))
    meta = next(reader)
    reader.close()
    print(f"mp4: {meta['size']}, {meta['fps']} fps, {meta['duration']} s")
    for path in (gif, video, still):
        print(f"  {path.name}: {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
