"""Measure full-frame detail and 729-point head stability on an opaque clip."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
from subprocess import run, DEVNULL
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np


def paint(path, width, height):
    """Fill the aligned square cells exactly as the fitter preview does."""
    data = np.fromfile(path, np.uint8).reshape(-1, 16)
    side = data[:, 8].astype(np.int32) // 20
    xy = data[:, :4].copy().view("<u2").astype(np.int32)
    xy = (xy - 8 * side[:, None]) // 16
    if not np.all(data[:, 15] == 255) or not np.isin(side, [1, 2, 4, 8]).all():
        raise ValueError("Expected opaque, model-free or guided raster cells")
    pixels = np.zeros((height, width, 3), np.uint8)
    for size in (1, 2, 4, 8):
        use = side == size
        x, y = xy[use].T
        if np.any((x < 0) | (y < 0) | (x+size > width) | (y+size > height)):
            raise ValueError("Out-of-bounds raster cell")
        pixels[y[:, None, None] + np.arange(size)[:, None],
               x[:, None, None] + np.arange(size)] = data[use, None, None, 12:15]
    return pixels


def raster(exe, source, plain, width, height, frames):
    errors = np.zeros((2, 2))
    counts = np.zeros(2)
    results = {}
    with TemporaryDirectory() as tmp:
        variants = ("plain", "guided")
        for name, stream in zip(variants, (plain, source / "raster.sreel")):
            results[name + "_bytes"] = stream.stat().st_size
            run([exe, "--threads", "4", "unpack", stream, Path(tmp)/name], check=True, stdout=DEVNULL)
        for i in range(frames):
            stem = source / "raster" / f"{i:07d}"
            rgba = np.fromfile(stem.with_suffix(".rgba"), np.uint8).reshape(height, width, 4)
            if not np.all(rgba[:, :, 3] == 255):
                raise ValueError("Expected fully opaque input")
            glr = np.fromfile(stem.with_suffix(".glr"), "<f4").reshape(-1, 3)
            x, y = glr[glr[:, 2] <= .018, :2].astype(int).T
            ok = (x >= 0) & (x < width) & (y >= 0) & (y < height)
            marks = np.zeros((height, width), np.uint8)
            marks[y[ok], x[ok]] = 1
            region = cv2.dilate(marks, np.ones((7, 7), np.uint8)).astype(bool)
            counts += width*height, region.sum()
            for j, name in enumerate(variants):
                image = paint(Path(tmp)/name/f"{i:07d}.raw", width, height)
                error = np.square(image.astype(np.float64) - rgba[:, :, :3]).mean(axis=2)
                errors[j] += error.sum(), error[region].sum()
        for name, row in zip(variants, 10 * np.log10(255**2 * counts / errors)):
            results[name+"_db"], results[name+"_face_db"] = np.round(row, 3)
    return results


def stable_pairs(folder):
    with np.load(folder / "geometry.npz", allow_pickle=False) as g:
        influence = np.linalg.norm(g["expression_basis"].reshape(383, 729, 3), axis=(0, 2))
        indices = np.flatnonzero((influence <= np.percentile(influence, 25)) & (g["weights"][:, 1] > .95))
        a, b = (indices[idx] for idx in np.triu_indices(len(indices), 1))
        keep = np.linalg.norm(g["template"][a] - g["template"][b], axis=1) > .04
    return a[keep], b[keep]


def stability(tracked, fit, pairs):
    a, b = pairs
    lengths, gaps = [], []
    directory = fit / "landmarks"
    if json.loads((fit / "track.json").read_text())["fallback_grid"]:
        raise ValueError("Measure uninterrupted fits only")
    for row in (directory / "timeline.tsv").read_text().splitlines():
        _, _, _, fx, fy, cx, cy, name = row.split()
        xyz = np.fromfile(directory / name, "<f4").reshape(729, 8)[:, :3]
        lengths.append(np.linalg.norm(xyz[a] - xyz[b], axis=1))
        glr = np.fromfile((tracked / "raster" / name).with_suffix(".glr"), "<f4").reshape(729, 3)
        uv = xyz[:, :2] / xyz[:, 2:] * [float(fx), float(fy)] + [float(cx), float(cy)]
        gaps.append(np.linalg.norm(uv - glr[:, :2], axis=1))
    return round(float(np.median(np.abs(np.diff(lengths, axis=0)) * 1000)), 4), round(float(np.median(gaps)), 4)


def measure(args):
    source = args.tracked
    run_info = json.loads((source / "track.json").read_text())
    width, height, frames = (run_info[key] for key in ("width", "height", "frames"))
    if frames < 2 or run_info["missing_glr"]:
        raise ValueError("Expected a sequence with a complete landmark track")
    result = dict(id=source.name, frames=frames, width=width, height=height)
    result.update(raster(args.exe, source, args.plain, width, height, frames))
    pairs = stable_pairs(args.models)
    for name, fit in (("frame", source), ("ref", args.reference), ("shot", args.shot)):
        change, gap = stability(source, fit, pairs) if fit else ("", "")
        result[name+"_change_mm"], result[name+"_gap_px"] = change, gap
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path, help="splatreel executable")
    parser.add_argument("models", type=Path, help="GNM v4 Lite directory")
    parser.add_argument("tracked", type=Path, help="Uninterrupted --mode both output")
    parser.add_argument("plain", type=Path, help="Model-free raster.sreel from the same frames")
    parser.add_argument("--reference", type=Path, help="Corresponding --reference output directory")
    parser.add_argument("--shot", type=Path, help="Corresponding --shot output directory")
    cv2.setNumThreads(1)
    row = measure(parser.parse_args())
    writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
    writer.writeheader()
    writer.writerow(row)
