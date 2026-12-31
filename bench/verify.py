"""Cross-check threaded SplatReel encoding and playback against single-thread files."""
import argparse
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from measure import call, selected


def digest(folder):
    h = hashlib.sha256()
    rows = (folder / "timeline.tsv").read_text().splitlines()
    for line in rows:
        h.update((folder / line.split(maxsplit=7)[-1]).read_bytes())
    return len(rows), h.hexdigest()


def verify(exe, source, temp):
    serial, threaded = temp / "serial.sreel", temp / "parallel.sreel"
    call(exe, "encode", source, serial)
    call(exe, "--parallel", "encode", source, threaded)
    data = serial.read_bytes()
    if data != threaded.read_bytes():
        raise RuntimeError(f"Threaded encoding differs on {source}")
    call(exe, "verify", threaded, source)
    restored = temp / "restored"
    call(exe, "--parallel", "unpack", threaded, restored)
    n, records = digest(restored)
    raw = source.with_suffix("")
    if raw.is_dir() and digest(raw) != (n, records):
        raise RuntimeError(f"Source drawings differ on {source}")
    return n, records, hashlib.sha256(data).hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("splatreel", type=Path)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--only", nargs="+")
    args = ap.parse_args()
    with args.csv.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "drawings", "records_sha256", "reel_sha256"])
        for item, source in selected(args.inputs, args.only):
            name = item["id"]
            with TemporaryDirectory(dir=args.csv.parent) as temp:
                row = verify(args.splatreel.resolve(), source, Path(temp).resolve())
            writer.writerow([name, *row])
            print(name, row[0], "drawings verified", flush=True)
