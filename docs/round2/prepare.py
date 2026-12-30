"""Prepare new WSP controls outside Git. See README.md for sources and versions."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fixtures import run  # original program, quiet subprocess launcher


def film(source, entry):
    cap = cv2.VideoCapture(str(source))
    frames = []
    try:
        for first in entry["starts"]:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, first):
                raise ValueError(f"cannot seek to {first}")
            for i in range(16):
                ok, img = cap.read()
                if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != first + 2*i + 1:
                    raise ValueError("wrong presentation frame")
                frames.append(cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)[:, :, ::-1])
                if i != 15:
                    cap.grab()
    finally:
        cap.release()
    return frames, {0, 16}, 2


def pack(name, raw, dest, fps, wsp, grid=None):
    files = [raw / row.split(maxsplit=7)[-1]
             for row in (raw / "timeline.tsv").read_text().splitlines()]
    digest = hashlib.sha256()
    for f in files:
        digest.update(f.read_bytes())
    print(name, len(files), sum(f.stat().st_size for f in files), digest.hexdigest(), flush=True)
    common = ["--fps", f"{fps[0]}/{fps[1]}", "--parallel", "--timeline", raw / "timeline.tsv"]
    if grid is None:
        run([wsp, "pack", dest / f"{name}.wsp", "--level", 16, "--group", 12, *common])
        return
    w, h = grid
    stages = [dest / f"{name}.{i}.wsp" for i in (3, 4, 5)] + [dest / f"{name}.wsp"]
    run([wsp, "pack", stages[0], "--stride", 16, "--grid", w, h, "--lattice", "--motion",
         "--level", 9, "--group", 4, *common])
    for i, action in enumerate(("track", "tree", "accelerate")):
        run([wsp, action, stages[i], stages[i + 1], "--parallel", "--level", 9])


def prepare(entry, source, dest, fitter, wsp):
    name = entry["id"]
    img = source / entry["file"]
    if hashlib.sha256(img.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"wrong source: {name}")
    raw = dest / name
    if entry["kind"] == "film":
        frames, cuts, hold = film(img, entry)
    elif entry["kind"] == "sprite":
        from game_input import frames as read_frames
        sprites, cuts = read_frames(source, entry)
        frames, hold = [], 1
        for rgba in sprites:
            alpha = rgba[:, :, 3:].astype(np.uint32)
            rgb = (rgba[:, :, :3]*alpha + (255-alpha)*[0, 255, 255] + 127)//255
            frames.append(rgb.astype(np.uint8))
    else:
        return pack(name, source / name, dest, entry["fps"], wsp)
    h, w = frames[0].shape[:2]
    border = (0, 255, 255)
    frames = [cv2.copyMakeBorder(f, 8, 8 + (-h % 8), 8, 8 + (-w % 8),
                                 cv2.BORDER_CONSTANT, value=border) for f in frames]
    height, width = frames[0].shape[:2]
    run([fitter, width, height, hold, raw], np.stack(frames).tobytes())
    path = raw / "timeline.tsv"
    rows = []
    for i, line in enumerate(path.read_text().splitlines()):
        data = line.split()
        data[2] = str(int(i in cuts))
        rows.append("\t".join(data))
    path.write_text("\n".join(rows) + "\n")
    pack(name, raw, dest, entry["fps"], wsp, (width, height))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["matte", "wsp", "sources", "out"]:
        parser.add_argument(key, type=Path)
    parser.add_argument("split", choices=["dev", "held"])
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    items = json.loads(Path(__file__).with_name("sources.json").read_text(encoding="utf8"))
    for entry in items:
        if entry["split"] == args.split and (not args.names or entry["id"] in args.names):
            prepare(entry, args.sources.resolve(), args.out.resolve(),
                    args.matte.resolve(), args.wsp.resolve())
