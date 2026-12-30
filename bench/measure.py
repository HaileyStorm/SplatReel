"""Run the native benchmark on the same WSP controls. Write one CSV per driver."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess


def pin(cpu):
    if os.name == "nt":
        import ctypes as c
        if not c.windll.kernel32.SetProcessAffinityMask(c.c_void_p(-1), c.c_size_t(1 << cpu)):
            raise OSError("Cannot set process affinity")
    else:
        os.sched_setaffinity(0, {cpu})


def call(exe, *args):
    p = subprocess.run([str(exe), *map(str, args)], cwd=Path.cwd(),
                       capture_output=True, text=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if p.returncode:
        raise RuntimeError(f"{exe} {args}: {p.stderr}")
    return p.stdout


def measure_wind(args, source, n, raw, size):
    rows = {}
    for line in call(args.exe, source, args.passes).splitlines():
        d = dict(x.split("=", 1) for x in line.split())
        name = d["codec"]
        if int(d["raw"]) != raw or int(d["frames"]) != n:
            raise RuntimeError("C++ input mismatch")
        if name == "wind" and (d["identical_stream"] != "true" or int(d["bytes"]) != size):
            raise RuntimeError("C++ encoder did not reproduce input WSP")
        rows[name] = [d[k] for k in ("bytes", "encode_ms", "sequential_ms", "shuffled_ms")]
    if set(rows) != {"wind", "zstd3", "zstd9"}:
        raise RuntimeError("Missing native result")
    return rows


def measure_rust(args, source, n, raw, size):
    log = call(args.exe, "compare", source, args.passes)
    if f"Verified {n} drawings: exact WSP records and metadata" not in log:
        raise RuntimeError("Missing verification")
    base, wt = re.search(r"bytes=(\d+) identical_stream=true encode_ms=([.\d]+)", log).groups()
    expected, wb, fb, ft = re.search(
        r"raw=(\d+) wsp=(\d+) flux=(\d+)\s+flux_encode_ms=([.\d]+)", log).groups()
    if (int(expected), int(wb), int(base)) != (raw, size, size):
        raise RuntimeError("Rust encoder did not reproduce input WSP")
    rows = {"subwind": [base, wt], "flux": [fb, ft]}
    for k in ("sequential", "shuffled"):
        w, f = re.search(k + r"_ms wsp=([.\d]+) flux=([.\d]+)", log).groups()
        rows["subwind"].append(w)
        rows["flux"].append(f)
    rows["flux"].append(re.search(r"p95_ms=([.\d]+)", log).group(1))
    return rows


def selected(inputs, only):
    items = json.loads(Path(__file__).with_name("sources.json").read_text(encoding="utf-8"))
    unknown = set(only or ()) - {entry["id"] for entry in items}
    if unknown:
        raise ValueError(f"Unknown input IDs: {sorted(unknown)}")
    for item in items:
        source = inputs / (item["id"] + ".wsp")
        if only and item["id"] not in only:
            continue
        if not only and item["kind"] == "capture" and not source.is_file():
            continue
        yield item, source


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("driver", choices=("rust", "cpp"))
    ap.add_argument("exe", type=Path)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--cpu", type=int)
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--only", nargs="+")
    args = ap.parse_args()
    args.exe = args.exe.resolve()
    if args.cpu is not None:
        pin(args.cpu)
    measure = measure_rust if args.driver == "rust" else measure_wind
    with args.csv.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["id", "kind", "split", "codec", "passes", "drawings", "records",
                         "raw_bytes", "bytes", "encode_ms", "sequential_ms", "shuffled_ms",
                         "p95_ms", "wsp_sha256"])
        for item, source in selected(args.inputs, args.only):
            name = item["id"]
            data = source.read_bytes()
            n, stride = struct.unpack_from("<II", data, 4)
            records = sum(struct.unpack_from("<I", data, 48 + i*64)[0] for i in range(n))
            raw = records * stride
            digest = hashlib.sha256(data).hexdigest()
            print(name, n, "drawings:", flush=True)
            rows = measure(args, source, n, raw, len(data))
            for codec, values in rows.items():
                if len(values) == 4:
                    values.append("")
                writer.writerow([name, item["kind"], item["split"], codec, args.passes,
                                 n, records, raw, *values, digest])
                print(" ", codec, *values, flush=True)
            stream.flush()


if __name__ == "__main__":
    main()
