"""Score an opaque 16-byte track.py raster fit in independent regions."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
from subprocess import run, DEVNULL
import sys
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from fit_quality import paint


def measure(exe, folder, truth, name):
    info = json.loads((folder / "track.json").read_text())
    w, h, frames = (info[k] for k in ("width", "height", "frames"))
    points = json.loads(Path(__file__).with_name("guide_points.json").read_text()).get(name, {})
    masks = sorted(p for p in truth.iterdir() if p.suffix in (".pgm", ".png"))
    if len(masks) != frames or (points and (w, h) != (864, 360)):
        raise ValueError("check frame count, resolution and clip name")
    stream = folder / "raster.sreel"
    errors = np.zeros(5)
    counts = np.zeros(5)
    records = 0
    with TemporaryDirectory() as tmp:
        raw = Path(tmp) / "decoded"
        run([exe, "--threads", "4", "unpack", stream, raw], check=True, stdout=DEVNULL)
        for i, path in enumerate(masks):
            drawing = raw / f"{i:07d}.raw"
            records += drawing.stat().st_size // 16
            fit = paint(drawing, w, h)
            source = np.fromfile(folder / "raster" / f"{i:07d}.rgba", np.uint8).reshape(h, w, 4)
            region = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
            if region is None or region.shape != (h, w) or np.any(source[:, :, 3] != 255):
                raise ValueError("expected an aligned region and an opaque frame")
            diff = np.square(fit.astype(np.float32) - source[:, :, :3]).mean(axis=2)
            subject = region >= 128
            boundary = cv.morphologyEx(subject.astype(np.uint8), cv.MORPH_GRADIENT, np.ones((7, 7), np.uint8))
            for j, use in enumerate((subject, ~subject, boundary.astype(bool))):
                counts[j] += np.count_nonzero(use)
                errors[j] += diff[use].sum(dtype=np.float64)
            counts[3] += diff.size
            errors[3] += diff.sum(dtype=np.float64)
            if str(i) in points:
                for x, y in points[str(i)][0]:
                    patch = diff[2*y-6:2*y+7, 2*x-6:2*x+7]
                    counts[4] += patch.size
                    errors[4] += patch.sum(dtype=np.float64)
    scores = [round(float(10*np.log10(255**2*c/e)), 3) if c else "" for c, e in zip(counts, errors)]
    return [name, frames, folder.name, stream.stat().st_size, records, *scores]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("id", help="use bridge or closeup to include hand-marked regions")
    parser.add_argument("truth", type=Path, help="independent reference maps in filename order")
    parser.add_argument("fits", type=Path, nargs="+", help="track.py output directories")
    args = parser.parse_args()
    cv.ocl.setUseOpenCL(False)
    cv.setNumThreads(1)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("id frames guide bytes records subject_db rest_db boundary_db full_db marked_db".split())
    for fit in args.fits:
        writer.writerow(measure(args.exe, fit, args.truth, args.id))
