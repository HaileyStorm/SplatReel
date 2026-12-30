"""Independent paired benchmark of the held-out animation set against Rust SubWindSplat."""
import argparse
import csv
import json
from pathlib import Path
import re

from measure import affinity, call


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flux", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--passes", type=int, default=3)
    args = parser.parse_args()
    if args.cpu is not None:
        affinity(args.cpu)
    items = json.loads(Path(__file__).with_name("sources.json").read_text(encoding="utf8"))
    with args.csv.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["id", "passes", "wsp_version", "level", "group", "identical_stream",
                         "raw_bytes", "subwindsplat_bytes", "flux_bytes",
                         "subwindsplat_encode_ms", "flux_encode_ms",
                         "subwindsplat_sequential_ms", "flux_sequential_ms",
                         "subwindsplat_shuffled_ms", "flux_shuffled_ms"])
        for item in items:
            if item["split"] != "held" or item["kind"] == "capture":
                continue
            name = item["id"]
            log = call(args.flux.resolve(), "compare", args.inputs/(name+".wsp"), args.passes)
            print(name, log.strip(), flush=True)
            ver, lev, grp, same, enc = re.search(
                r"WSP(\d+) 1T level=(\d+) group=(\d+).*?identical_stream=(\w+) encode_ms=([\d.]+)",
                log).groups()
            raw, base, candidate, fe = re.search(
                r"raw=(\d+) wsp=(\d+) flux=(\d+)\s+flux_encode_ms=([\d.]+)", log).groups()
            values = []
            for key in ("sequential", "shuffled"):
                values.extend(re.search(key + r"_ms wsp=([.\d]+) flux=([.\d]+)", log).groups())
            writer.writerow([name, args.passes, ver, lev, grp, same, raw, base, candidate,
                             enc, fe, *values])
            stream.flush()


if __name__ == "__main__":
    main()
