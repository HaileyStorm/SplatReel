"""Compare a whole animation with one self-contained file per drawing."""
import argparse
import csv
from pathlib import Path
import struct
from subprocess import DEVNULL, run
import sys
from tempfile import TemporaryDirectory


def compare(exe, source, profile):
    def codec(*args):
        run([exe, *args], check=True, stdout=DEVNULL)

    flags = [] if profile == "adaptive" else ["--" + profile]
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        animation = root / "clip.sreel"
        if source.suffix == ".wsp":
            codec(*flags, "encode", source, animation)
            codec("verify", animation, source)
        else:
            animation = source
        folder = root / "drawings"
        codec("unpack", animation, folder)
        with animation.open("rb") as f:
            _, count, stride, _, _, width, height, _ = struct.unpack("<4s7I", f.read(32))
        rows = (folder / "timeline.tsv").read_text().splitlines()
        if count != len(rows):
            raise RuntimeError("Unexpected drawing count")
        raw = packed = 0
        for i, row in enumerate(rows):
            fields = row.split(maxsplit=7)
            drawing = folder / fields[-1]
            still = root / f"{i}.sreel"
            restored = root / f"{i}.bin"
            codec(*flags, "still", still, str(stride), str(width), str(height), drawing, *fields[3:7])
            codec("extract", still, "0", restored)
            if drawing.read_bytes() != restored.read_bytes():
                raise RuntimeError(f"Standalone mismatch in {source} drawing {i}")
            raw += drawing.stat().st_size
            packed += still.stat().st_size
            still.unlink()
            restored.unlink()
        return source.stem, profile, count, stride, raw, packed, animation.stat().st_size


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splatreel", type=Path)
    parser.add_argument("sources", type=Path, nargs="+",
                        help="WSP inputs, or already encoded .sreel clips in the selected profile")
    parser.add_argument("--profile", choices=["adaptive", "human", "best", "ordered"], default="best")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["id", "profile", "drawings", "stride", "raw_bytes", "separate_bytes", "clip_bytes"])
    for source in args.sources:
        writer.writerow(compare(args.splatreel.resolve(), source, args.profile))
        sys.stdout.flush()
