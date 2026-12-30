"""Pair two release CLIs on frozen WSP inputs and cross-read their files."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
from tempfile import TemporaryDirectory


def call(exe, *cmd):
    p = subprocess.run([str(exe), *map(str, cmd)], cwd=Path.cwd(),
                       capture_output=True, text=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if p.returncode:
        raise RuntimeError(f"{exe} {cmd}: {p.stderr}")
    return p.stdout


def affinity(cpu):
    if os.name == "nt":
        import ctypes as c
        if not c.windll.kernel32.SetProcessAffinityMask(c.c_void_p(-1), c.c_size_t(1 << cpu)):
            raise OSError("Cannot set process affinity")
    else:
        os.sched_setaffinity(0, {cpu})


def verify(args, name, folder):
    wsp = args.inputs / (name + ".wsp")
    builds = {"old": args.old, "new": args.new}
    outputs = {k: folder / (k + ".flux") for k in builds}
    for k, exe in builds.items():
        call(exe, "encode", wsp, outputs[k])
    # Both directions are required: old archives and old readers.
    for k, exe in builds.items():
        other = "old" if k == "new" else "new"
        call(exe, "verify", outputs[other], wsp)
    # Exercise the parallel path before restricting to a single CPU.
    threaded = folder / "threaded.flux"
    call(args.new, "--parallel", "encode", wsp, threaded)
    if threaded.read_bytes() != outputs["new"].read_bytes():
        raise RuntimeError(f"{name}: parallel stream differs")
    restored = folder / "recovered"
    call(args.new, "--parallel", "unpack", outputs["new"], restored)
    digest = hashlib.sha256()
    files = (restored / "timeline.tsv").read_text().splitlines()
    for line in files:
        digest.update((restored / line.split(maxsplit=7)[-1]).read_bytes())
    data = dict(id=name, frames=len(files), wsp_bytes=wsp.stat().st_size,
                old_bytes=outputs["old"].stat().st_size, new_bytes=outputs["new"].stat().st_size,
                records_sha256=digest.hexdigest(), wsp_sha256=hashlib.sha256(wsp.read_bytes()).hexdigest(),
                new_sha256=hashlib.sha256(threaded.read_bytes()).hexdigest())
    return data


def measure(args, data, writer):
    name = data["id"]
    wsp = args.inputs / (name + ".wsp")
    builds = {"old": args.old, "new": args.new}
    samples = []
    for k in ("old", "new", "new", "old"):
        log = call(builds[k], "bench", wsp, args.passes)
        size = re.search(r"raw=(\d+) wsp=(\d+) flux=(\d+)\s+flux_encode_ms=([.\d]+)", log)
        raw, ws, fl, enc = size.groups()
        if int(ws) != data["wsp_bytes"] or int(fl) != data[k+"_bytes"]:
            raise RuntimeError("Non-reproducible stream size")
        data["raw_bytes"] = int(raw)
        pair = {"build": k, "encode": float(enc)}
        for tag in ("sequential", "shuffled"):
            w, f = re.search(tag + r"_ms wsp=([.\d]+) flux=([.\d]+)", log).groups()
            pair["wsp_"+tag] = float(w)
            pair[tag] = float(f)
        samples.append(pair)
        writer.writerow([name, k, args.passes, enc, pair["sequential"], pair["shuffled"],
                         pair["wsp_sequential"], pair["wsp_shuffled"]])
    for k in builds:
        for tag in ("encode", "sequential", "shuffled"):
            data[k+"_"+tag+"_ms"] = round(median(x[tag] for x in samples if x["build"]==k),4)
    for tag in ("sequential", "shuffled"):
        data["wsp_"+tag+"_ms"] = round(median(x["wsp_"+tag] for x in samples),4)
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ["old", "new", "inputs", "out"]:
        ap.add_argument(k, type=Path)
    ap.add_argument("--cpu", type=int)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--split", choices=["dev", "held"])
    args = ap.parse_args()
    args.old, args.new = args.old.resolve(), args.new.resolve()
    sources = json.loads(Path(__file__).with_name("sources.json").read_text(encoding="utf8"))
    args.out.mkdir()
    stats = []
    for entry in sources:
        if args.split and args.split != entry["split"]:
            continue
        with TemporaryDirectory(dir=args.out) as path:
            record = verify(args, entry["id"], Path(path).resolve())
            record.update(split=entry["split"], kind=entry["kind"])
            stats.append(record)
            print("Cross-read", record["id"], record["frames"], flush=True)
    if args.cpu is not None:
        affinity(args.cpu)
    with (args.out / "samples.csv").open("x", newline="") as times, \
            (args.out / "results.csv").open("x", newline="") as results:
        writer = csv.writer(times, lineterminator="\n")
        writer.writerow(["id", "build", "passes", "encode_ms", "sequential_ms", "shuffled_ms",
                         "wsp_sequential_ms", "wsp_shuffled_ms"])
        for i, record in enumerate(stats):
            d = measure(args, record, writer)
            if i == 0:
                combined = csv.DictWriter(results, fieldnames=list(d), lineterminator="\n")
                combined.writeheader()
            combined.writerow(d)
            results.flush()
            times.flush()
            print(d["id"], "bytes / encode / sequential / shuffled time vs old:", *[
                f"{100*(d['new_'+key]/d['old_'+key]-1):+.1f}%"
                for key in ("bytes", "encode_ms", "sequential_ms", "shuffled_ms")], flush=True)


if __name__ == "__main__":
    main()
