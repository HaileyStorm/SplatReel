"""Make the frozen animation comparisons. No media or modified upstream code in Git.
Usage: python fixtures.py path/to/matte path/to/wsp input_dir new_output_dir [names...]
Requires Python 3.10+, NumPy, OpenCV. See benchmarks.md for asset provenance.
"""
from pathlib import Path
import hashlib
import subprocess
import sys
from zipfile import ZipFile

import cv2
import numpy as np


def movie(path, starts):
    # CFR trailers. Decode in order, without approximate keyframe seeking.
    video = cv2.VideoCapture(str(path))
    fps = round(video.get(cv2.CAP_PROP_FPS))
    wanted = [s * fps + 2 * i for s in starts for i in range(16)]
    frames = []
    for j in range(wanted[-1] + 1):
        if not video.grab():
            raise ValueError(f"short trailer at {j}")
        if j in wanted:
            ok, frame = video.retrieve()
            if not ok:
                raise ValueError("decode error")
            frames.append(cv2.resize(frame, (512, 288), interpolation=cv2.INTER_AREA)[:, :, ::-1])
    video.release()
    return frames, fps, 2, {0, 16}


def composite(png):
    rgba = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    rgb = rgba[:, :, 2::-1].astype(np.uint32)
    a = rgba[:, :, 3:].astype(np.uint32)
    return ((a * rgb + (255 - a) * [0, 255, 255] + 127) // 255).astype(np.uint8)


def witch(path, action="walk", length=12):
    prefix = f"character-sprites-8-directions-witch/png/2x/iso/witch/witch_iso_{action}_"
    with ZipFile(path) as art:
        frames = [composite(art.read(f"{prefix}{d}_{i:02d}.png"))
                  for d in "S SW W NW N NE E SE".split() for i in range(length)]
    return frames, 12, 1, set(range(0, len(frames), length))


def effects(path):
    frames, cuts = [], set()
    with ZipFile(path) as art:
        for member in sorted(art.namelist()):
            if member.endswith("/spritesheet.png"):
                sheet = composite(art.read(member))
                if sheet.shape[0] == 96:
                    cuts.add(len(frames))
                    frames.extend(np.hsplit(sheet, sheet.shape[1] // 96))
    return frames, 12, 1, cuts


def run(args, stdin=None):
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    result = subprocess.run(list(map(str, args)), cwd=Path.cwd(), input=stdin,
                            capture_output=True, creationflags=flags)
    if result.returncode:
        raise RuntimeError((result.stderr + result.stdout).decode(errors="replace"))
    print(result.stdout.decode().strip(), flush=True)


def prepare(name, source, dest, fitter, wsp, load):
    frames, fps, hold, cuts = load(source)
    clips = np.stack([cv2.copyMakeBorder(f, 8, 8, 8, 8, cv2.BORDER_CONSTANT,
                                        value=(0, 255, 255)) for f in frames])
    _, height, width, _ = clips.shape
    raw = dest / name
    run([fitter, width, height, hold, raw], clips.tobytes())
    timeline = raw / "timeline.tsv"
    digest = hashlib.sha256()
    entries = []
    for i, line in enumerate(timeline.read_text().splitlines()):
        fields = line.split()
        fields[2] = str(int(i in cuts))
        digest.update((raw / fields[-1]).read_bytes())
        entries.append("\t".join(fields))
    timeline.write_text("\n".join(entries) + "\n")
    print(name, width, height, fps, len(entries), digest.hexdigest(), flush=True)
    stages = [dest / f"{name}.{i}.wsp" for i in range(3, 7)]
    run([wsp, "pack", stages[0], "--stride", 16, "--grid", width, height, "--fps", f"{fps}/1",
         "--lattice", "--motion", "--level", 9, "--group", 4, "--parallel", "--timeline", timeline])
    for i, action in enumerate(["track", "tree", "accelerate"]):
        run([wsp, action, stages[i], stages[i + 1], "--level", 9, "--parallel"])


if __name__ == "__main__":
    fitter, wsp, assets, dest = [Path(p).resolve() for p in sys.argv[1:5]]
    dest.mkdir()
    for name, filename, load in [
        ("sintel", "sintel.mp4", lambda p: movie(p, [12, 30])),
        ("bunny", "bunny.mov", lambda p: movie(p, [10, 19])),
        ("witch", "witch.zip", witch),
        ("effects", "effects.zip", effects),
        ("elephants", "elephants-blind.mp4", lambda p: movie(p, [25, 50])),
        ("run", "witch.zip", lambda p: witch(p, "run", 8)),
    ]:
        if (not sys.argv[5:] or name in sys.argv[5:]) and (assets / filename).exists():
            prepare(name, assets / filename, dest, fitter, wsp, load)
