"""Build the gallery scenes with the public SplatReel CLI."""
from argparse import ArgumentParser
import hashlib
from importlib import import_module
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory


PORTRAIT_SHA = "69db0a093568a01890af4e23d10c3853a9cd1d22f852ec1437dd6a094f2a48b7"


def run(*args):
    subprocess.run(args, check=True)


def verify(exe, target, folder, n, lens, original=None):
    run(exe, "verify", target)
    destination = folder / "decoded"
    run(exe, "--threads", "4", "unpack", target, destination)
    rows = (destination / "timeline.tsv").read_text().splitlines()
    if len(rows) != n:
        raise ValueError("wrong drawing count")
    for i, row in enumerate(rows):
        tick, hold, key, *camera, name = row.split()
        if (int(tick), int(hold)) != (i, 1) or (not i and not int(key)):
            raise ValueError(f"wrong timing at {i}")
        if struct.pack("<4f", *map(float, camera)) != struct.pack("<4f", *lens):
            raise ValueError(f"wrong lens at {i}")
        if original and (destination / name).read_bytes() != original(i).read_bytes():
            raise ValueError(f"wrong records at {i}")


def procedural(scene, target, folder, exe):
    spec = import_module(scene)

    def original(i):
        return folder / f"{i:03}.raw"

    lens = " ".join(str(n) for n in spec.LENS)
    with (folder / "timeline.tsv").open("w") as timeline:
        for i in range(spec.FRAMES):
            file = original(i)
            file.write_bytes(spec.frame(i))
            print(i, 1, int(i == 0), lens, file.name, file=timeline)
    run(exe, "--threads", "8", "--ordered", "pack", target, str(spec.STRIDE),
        str(spec.WIDTH), str(spec.HEIGHT), str(spec.RATE), "12", folder / "timeline.tsv")
    verify(exe, target, folder, spec.FRAMES, spec.LENS, original)


def portrait(video, models, target, folder, exe):
    if hashlib.sha256(video.read_bytes()).hexdigest() != PORTRAIT_SHA:
        raise ValueError("Expected the Google GNM synthetic set_02 clip. See demo/README.md")
    track = Path(__file__).resolve().parents[2] / "human/track.py"
    run(sys.executable, track, video, folder / "fit", "--model-dir", models,
        "--mode", "portrait", "--keyframe", "0", "--strict", "--threads", "4",
        "--splatreel", exe, "--codec", "best")
    # Check the projected-cell predictions against another encoding of
    # exactly the same fitted points, using only ordered byte transforms.
    control = folder / "ordered.sreel"
    run(exe, "--ordered", "portrait-fit", control, "384", "480", "10/1", "12",
        folder / "fit/portrait/timeline.tsv")
    run(exe, "unpack", control, folder / "original")
    packed = folder / "fit/portrait.sreel"
    verify(exe, packed, folder, 100, (532.345764, 532.345764, 192, 240),
           lambda i: folder / "original" / f"{i:07d}.splat")
    shutil.copyfile(packed, target)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=["moon", "koi", "portrait"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--exe", type=Path, default=Path("target/release/splatreel"))
    parser.add_argument("--video", type=Path)
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    target = args.output / f"{args.scene}.sreel"
    if target.exists():
        parser.error(f"Use a new output path. {target} already exists")
    with TemporaryDirectory(dir=args.output) as tmp:
        if args.scene == "portrait":
            if not (args.video and args.model_dir):
                parser.error("Pass --video and --model-dir for portrait")
            portrait(args.video, args.model_dir, target, Path(tmp), args.exe.resolve())
        else:
            procedural(args.scene, target, Path(tmp), args.exe.resolve())
    print(target, target.stat().st_size)
