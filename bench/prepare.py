"""Prepare the benchmark WSP inputs outside Git. See README.md for sources and versions."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np


def run(args, stdin=None, *, binary=False):
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    result = subprocess.run(list(map(str, args)), cwd=Path.cwd(), input=stdin,
                            capture_output=True, creationflags=flags)
    if result.returncode:
        details = result.stderr if binary else result.stderr + result.stdout
        raise RuntimeError(details.decode(errors="replace"))
    if binary:
        return result.stdout
    print(result.stdout.decode().strip(), flush=True)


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


def film(source, entry):
    cap = cv2.VideoCapture(str(source))
    count, step = entry.get("frames", 16), entry.get("step", 2)
    size = tuple(entry.get("size", (640, 360)))
    frames = []
    try:
        for first in entry["starts"]:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, first):
                raise ValueError(f"cannot seek to {first}")
            for i in range(count):
                ok, img = cap.read()
                if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != first + step*i + 1:
                    raise ValueError("wrong presentation frame")
                frames.append(cv2.resize(img, size, interpolation=cv2.INTER_AREA)[:, :, ::-1])
                if i + 1 < count:
                    for _ in range(step - 1):
                        cap.grab()
    finally:
        cap.release()
    return frames, set(range(0, len(frames), count)), step


def legacy_film(source, entry):
    """Match the published fits when newer decoders honor different YUV tags."""
    cap = cv2.VideoCapture(str(source))
    try:
        fps = round(cap.get(cv2.CAP_PROP_FPS))
        w, h = (int(cap.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if [fps, 1] != entry["fps"] or min(w, h) <= 0:
        raise ValueError("unexpected frame rate or dimensions")
    if "seconds" in entry:
        starts, size = [s * fps for s in entry["seconds"]], (512, 288)
    else:
        starts, size = entry["starts"], tuple(entry.get("size", (640, 360)))
    count, step = entry.get("frames", 16), entry.get("step", 2)
    select = "+".join(f"between(n,{s},{s+step*(count-1)})*not(mod(n-{s},{step}))" for s in starts)
    filters = f"select='{select}',scale=in_color_matrix=bt601:in_range=limited,format=bgr24"
    data = run(["ffmpeg", "-v", "error", "-nostdin", "-i", source, "-an", "-sn",
                "-vf", filters, "-fps_mode", "passthrough", "-frames:v", count * len(starts),
                "-threads", 1, "-f", "rawvideo", "-"], binary=True)
    images = np.frombuffer(data, np.uint8).reshape(count * len(starts), h, w, 3)
    frames = [cv2.resize(img, size, interpolation=cv2.INTER_AREA)[:, :, ::-1] for img in images]
    return frames, set(range(0, len(frames), count)), step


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


def prepare(entry, source, dest, fitter, wsp, *, legacy_yuv=False):
    name = entry["id"]
    img = source / entry["file"]
    if hashlib.sha256(img.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"wrong source: {name}")
    raw = dest / name
    if entry["kind"] == "film":
        if legacy_yuv:
            frames, cuts, hold = legacy_film(img, entry)
        elif "seconds" in entry:
            frames, fps, hold, cuts = movie(img, entry["seconds"])
            if [fps, 1] != entry["fps"]:
                raise ValueError("unexpected frame rate")
        else:
            frames, cuts, hold = film(img, entry)
    elif "action" in entry:
        frames, _, hold, cuts = witch(img, entry["action"], entry["poses"])
    elif name == "effects":
        frames, _, hold, cuts = effects(img)
    elif entry["kind"] == "sprite":
        from game_input import frames as read_frames
        sprites, cuts = read_frames(source, entry)
        frames, hold = [], 1
        for rgba in sprites:
            alpha = rgba[:, :, 3:].astype(np.uint32)
            rgb = (rgba[:, :, :3]*alpha + (255-alpha)*[0, 255, 255] + 127)//255
            frames.append(rgb.astype(np.uint8))
    else:
        if name == "fox":
            import fox_input
            fox_input.prepare(img.read_bytes(), raw)
        elif entry["kind"] == "rig":
            import rig_input
            rig_input.prepare(entry, img.read_bytes(), raw)
        else:
            import capture_input
            capture_input.prepare(source, raw)
        return pack(name, raw, dest, entry["fps"], wsp)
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
    parser.add_argument("names", nargs="*")
    parser.add_argument("--legacy-yuv", action="store_true",
                        help="decode films with FFmpeg's limited-range BT.601 conversion")
    parser.add_argument("--extra", action="store_true",
                        help="use extra.json instead of sources.json (held-out inputs by name only)")
    args = parser.parse_args()
    manifest = "extra.json" if args.extra else "sources.json"
    items = json.loads(Path(__file__).with_name(manifest).read_text(encoding="utf8"))
    unknown = set(args.names) - {entry["id"] for entry in items}
    if args.extra and unknown:
        parser.error(f"Unknown input IDs for {manifest}: {sorted(unknown)}")
    args.out.mkdir(exist_ok=True)
    for entry in items:
        default = entry["kind"] != "capture" and entry["split"] != "held-out"
        if (entry["id"] in args.names if args.names else default):
            prepare(entry, args.sources.resolve(), args.out.resolve(),
                    args.matte.resolve(), args.wsp.resolve(), legacy_yuv=args.legacy_yuv)
            if args.extra:
                path = args.out / (entry["id"] + ".wsp")
                if hashlib.sha256(path.read_bytes()).hexdigest() != entry["wsp_sha256"]:
                    print(f"Warning: {path} differs from extra.json. Check the fitted record hash.")
