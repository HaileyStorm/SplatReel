"""Summarize one or more measurement CSVs; ratios use sums, never means of ratios."""
import argparse
import csv
from pathlib import Path

NAMES = {"flux": "SplatReel", "subwind": "SubWindSplat", "wind": "WindSplat",
         "zstd3": "Zstd -3", "zstd9": "Zstd -9"}


def summarize(rows, title):
    if not rows:
        return
    codecs = {r["codec"] for r in rows}
    if not codecs <= NAMES.keys():
        raise ValueError("Unexpected codec")
    inputs = {}
    for r in rows:
        key = r["id"]
        identity = tuple(r[k] for k in ("kind", "split", "drawings", "raw_bytes", "wsp_sha256"))
        if inputs.setdefault(key, identity) != identity:
            raise ValueError(f"{key}: input or split differs")
    print(f"\n{title}: {len(inputs)} clips")
    print(f"{'Codec':<15} {'Drawings':>8} {'Raw B':>12} {'Packed B':>12} {'Ratio':>7}"
          "    Enc MB/s    Seq MB/s   Seek MB/s    Seq ms/d")
    for code, name in NAMES.items():
        if code not in codecs:
            continue
        subset = [r for r in rows if r["codec"] == code]
        if sorted(r["id"] for r in subset) != sorted(inputs):
            raise ValueError(f"{code}: duplicate or missing inputs")
        n, raw, size = (sum(int(r[k]) for r in subset) for k in ("drawings", "raw_bytes", "bytes"))
        enc, seq, seek = (sum(float(r[k + "_ms"]) for r in subset)
                          for k in ("encode", "sequential", "shuffled"))
        print(f"{name:<15} {n:8,} {raw:12,} {size:12,} {raw/size:6.2f}x"
              f" {raw/enc/1000:11.1f} {raw/seq/1000:11.1f} {raw/seek/1000:11.1f} {seq/n:11.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", type=Path, nargs="*", default=[Path(__file__).with_name("results.csv")])
    args = ap.parse_args()
    data = []
    for file in args.csv:
        with file.open(newline="") as stream:
            data.extend(csv.DictReader(stream))
    summarize([r for r in data if r["kind"] != "capture"], "Games and films")
    summarize([r for r in data if r["split"] == "blind"], "Held out")
    for group in ("film", "sprite", "rig", "capture"):
        summarize([r for r in data if r["kind"] == group], group.capitalize())
