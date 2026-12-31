"""Make optional detail and depth maps from local frames. No weights are downloaded."""

import argparse
from collections import deque
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

import track


# Explicitly support one set of exports. The graph outputs, prompt convention
# and memory layout are model-specific. See docs/guides.md for the sources.
EDGE = {
    "vision_encoder.onnx": "57fe1a2b3d500813fe4987c4209b856920f187ab0b7723d81586b607ea2cffc1",
    "mask_decoder.onnx": "ee24ee1cae6ecc71889912c1893e08b09f645bb63875108ccd180f7218a3647d",
    "memory_attention.onnx": "6477d775639905945949508c08a2c652d01e5933c0eb00a02225ae5f6aa1602c",
    "memory_encoder.onnx": "035b30f8fb1f7c99211ada6eb9d72f0819de819ef94310b14e8147dc97f120ec",
    "model.safetensors": "8858f8e4757b0b96dab8763f296ecffd845efbbbf698f64163cfa20a63d5fff4",
}
DEPTH = "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c"
MEAN = np.array([.485, .456, .406], dtype=np.float32)[:, None, None]
STD = np.array([.229, .224, .225], dtype=np.float32)[:, None, None]


def checked(file, digest):
    with file.open("rb") as stream:
        data = stream.read(100_000_001)
    if len(data) > 100_000_000 or sha256(data).hexdigest() != digest:
        raise ValueError(f"wrong model at {file}, see docs/guides.md for the supported revision")
    return data


def pixels(rgb, size, method):
    x = cv.resize(rgb, size, interpolation=method)
    values = cv.dnn.blobFromImage(x)
    values /= np.float32(255)
    values -= MEAN
    values /= STD
    return values


def embeddings(file):
    # Only two small float arrays from the pinned, non-executable checkpoint
    # live outside the four graphs. Copy them so the file can be released.
    data = checked(file, EDGE["model.safetensors"])
    start = 8 + int.from_bytes(data[:8], "little")
    header = json.loads(data[8:start])

    def tensor(name, shape):
        low, high = header[name]["data_offsets"]
        return np.frombuffer(data[start + low:start + high], "<f4").reshape(shape)

    return (tensor("memory_temporal_positional_encoding", (7, 1, 1, 64)),
            tensor("no_memory_embedding", (1, 256, 1, 1)))


class EdgeTAM:
    """Follow one first-frame box with bounded spatial and pointer memory."""

    def __init__(self, folder, threads, device):
        def load(key):
            return track.network(checked(folder / key, EDGE[key]), threads, device, spin=False)

        self.gpu = device == "cuda"
        self.temporal, self.empty = embeddings(folder / "model.safetensors")
        self.vision = load("vision_encoder.onnx")
        self.attention = load("memory_attention.onnx")
        self.decoder = load("mask_decoder.onnx")
        self.encoder = load("memory_encoder.onnx")
        self.bank = deque(maxlen=6)
        self.pointers = deque(maxlen=15)

    def infer(self, model, outputs, keep=(), **inputs):
        if not self.gpu:
            return model.run(outputs, inputs)
        # Avoid a full host round trip for the two high-resolution feature
        # maps and the 1024² mask passed straight into the memory encoder.
        io = model.io_binding()
        for name, value in inputs.items():
            if isinstance(value, np.ndarray):
                io.bind_cpu_input(name, value)
            else:
                io.bind_ortvalue_input(name, value)
        for name in outputs:
            io.bind_output(name, "cuda" if name in keep else "cpu")
        model.run_with_iobinding(io)
        return [v if key in keep else v.numpy() for key, v in zip(outputs, io.get_outputs())]

    @staticmethod
    def rows(a):
        return a.reshape(1, 256, -1).transpose(2, 0, 1).copy()

    def propagate(self, current):
        # The prompted frame always occupies temporal slot -1. Other spatial
        # memories run oldest first, while object pointers run newest first.
        positions = [self.anchor[1] + self.temporal[-1]]
        for i, (_, pos) in enumerate(self.bank):
            positions.append(pos + self.temporal[len(self.bank) - 1 - i])
        spatial = np.concatenate([self.anchor[0], *[x[0] for x in self.bank]])
        ptr = np.concatenate([self.prompt, *self.pointers])
        attention = self.attention.run(None, {
            "current_vision_features": self.rows(current),
            "current_vision_position_embeddings": self.pos,
            "spatial_memory": spatial,
            "spatial_memory_position_embeddings": np.concatenate(positions),
            "pointer_memory": ptr,
            "pointer_memory_position_embeddings": np.zeros_like(ptr),
        })[0]
        return attention.reshape(1, 4096, 256).transpose(0, 2, 1).reshape(1, 256, 64, 64).copy()

    def mask(self, rgb, box):
        h, w = rgb.shape[:2]
        initial = box is not None
        names = ["feats0", "feats1", "feats2"]
        if initial:
            names.append("pos2")
        v0, v1, v2, *position = self.infer(self.vision, names, names[:2],
                                          pixel_values=pixels(rgb, (1024, 1024), cv.INTER_LINEAR))
        if initial:
            self.bank.clear()
            self.pointers.clear()
            self.pos = self.rows(position[0])
            points = np.array(box, "f").reshape(1, 1, 2, 2) * np.array([1024/w, 1024/h], "f")
            labels = np.array([[[2, 3]]], dtype=np.int32)
            feat = v2 + self.empty
        else:
            feat = self.propagate(v2)
            points = np.zeros((1, 1, 1, 2), "f")
            labels = np.full((1, 1, 1), -1, np.int32)
        lo, hi, ptr = self.infer(self.decoder, ["pred_masks", "high_res_masks", "object_pointer"],
                                 ["high_res_masks"], feats0=v0, feats1=v1, feats2=feat,
                                 input_points=points, input_labels=labels)
        mem, pos = self.infer(self.encoder, ["memory_tokens", "memory_pos_enc"],
                              vision_features=v2, pred_masks_high_res=hi,
                              is_mask_from_pts=np.array([initial]))
        record = (mem.reshape(-1, 1, 64), pos.reshape(-1, 1, 64))
        ptr = ptr.reshape(-1, 1, 64)
        if initial:
            self.anchor, self.prompt = record, ptr
        else:
            self.bank.append(record)
            self.pointers.appendleft(ptr)
        return cv.resize(lo[0, 0], (w, h)) > 0


class Depth:
    """Map relative inverse depth to a chosen virtual depth interval."""

    def __init__(self, file, threads, device, near, far):
        self.net = track.network(checked(file, DEPTH), threads, device)
        self.near, self.far = near, far
        self.previous = None

    def estimate(self, rgb):
        h, w = rgb.shape[:2]
        # Keep the 14-pixel patch grid and cap panoramas at 1288 pixels.
        scale = min(518/min(w, h), 1288/max(w, h))
        size = tuple(max(1, round(n*scale/14))*14 for n in (w, h))
        x = pixels(rgb, size, cv.INTER_CUBIC)
        pred = self.net.run(["predicted_depth"], {"pixel_values": x})[0][0]
        return cv.resize(pred, (w, h), interpolation=cv.INTER_CUBIC)

    def map(self, rgb, cut):
        z = self.estimate(rgb)
        if not np.isfinite(z).all():
            raise ValueError("non-finite depth estimate")
        step = max(1, int(np.sqrt(z.size / 24000)))
        lo, hi = np.percentile(z[::step, ::step], (1, 99))
        disp = np.clip((z - float(lo)) / max(float(hi - lo), 1e-5), 0, 1)
        mm = self.far / (1 + (self.far/self.near - 1) * disp)
        if not cut and self.previous is not None:
            # Smooth only small movements with similar current colors.
            prev_rgb, prev_mm = self.previous
            red, green, blue = cv.split(cv.absdiff(rgb, prev_rgb))
            motion = cv.max(red, cv.max(green, blue))
            delta = prev_mm - mm
            keep = .80 * np.maximum(0, 1 - motion.astype("f")/20)
            keep *= np.maximum(0, 1 - np.abs(delta) * (12/(self.far-self.near)))
            mm += delta * keep
        self.previous = rgb, mm
        return np.rint(mm).astype("<u2")


def save(folder, i, values, raw, kind):
    path = folder / kind / f"{i:07d}"
    if raw:
        values.tofile(path.with_suffix("." + kind))
    elif not cv.imwrite(str(path.with_suffix(".png")), values):
        raise OSError(f"cannot write map {path}")


def run(args):
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    boxes = {}
    for spec in args.box:
        frame, sep, bounds = spec.partition("=")
        i = int(frame) if sep else 0
        coords = tuple(map(int, (bounds if sep else spec).split(",")))
        if i < 0 or i in boxes or len(coords) != 4:
            raise ValueError("expected one [FRAME=]left,top,right,bottom box per anchor")
        boxes[i] = coords
    if not boxes and not args.depth_model:
        raise ValueError("choose --box and/or --depth-model")
    if args.edgetam and not boxes:
        raise ValueError("EdgeTAM needs an initial --box")
    if not 0 < args.near < args.far <= 65535 or args.threads < 1 or not 0 <= args.margin <= 256:
        raise ValueError("check depth bounds, thread count and margin")
    authored = track.metadata(args.timing) if args.timing else None
    start = perf_counter()
    edge = EdgeTAM(args.edgetam, args.threads, args.device) if args.edgetam else None
    depth = Depth(args.depth_model, args.threads, args.device, args.near, args.far) if args.depth_model else None
    margin = np.ones((2*args.margin+1,)*2, np.uint8) if args.margin else None
    ready = perf_counter()
    with ExitStack() as stack:
        frames, _ = track.inputs(args.source, stack)
        args.output.mkdir(parents=True)
        if boxes:
            (args.output / "mask").mkdir()
        if depth:
            (args.output / "depth").mkdir()
        active = None
        for i, rgba, timing, _ in track.readings(frames, authored):
            cut = timing[2]
            rgb = cv.cvtColor(rgba, cv.COLOR_RGBA2RGB)
            if boxes:
                h, w = rgb.shape[:2]
                if cut:
                    active = None
                if i in boxes:
                    left, top, right, bottom = active = boxes[i]
                    if not 0 <= left < right <= w or not 0 <= top < bottom <= h:
                        raise ValueError(f"box outside image at frame {i}")
                mask = np.zeros((h, w), np.uint8)
                if active and edge:
                    mask = edge.mask(rgb, boxes.get(i)).astype(np.uint8) * args.weight
                    if margin is not None:
                        mask = cv.dilate(mask, margin)
                elif active:
                    mask[top:bottom, left:right] = args.weight
                save(args.output, i, mask, args.raw, "mask")
            if depth:
                save(args.output, i, depth.map(rgb, cut), args.raw, "depth")
        if boxes and max(boxes) > i:
            raise ValueError("box beyond end of input")
    print(json.dumps(dict(frames=i+1, setup_seconds=ready-start, processing_seconds=perf_counter()-ready)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="fresh directory for mask/ and/or depth/")
    parser.add_argument("--box", action="append", default=[], metavar="[FRAME=]L,T,R,B",
                        help="set a rectangle, or start a new EdgeTAM track, in source pixels")
    parser.add_argument("--edgetam", type=Path, help="local directory with four ONNX graphs and model.safetensors")
    parser.add_argument("--weight", type=int, choices=[128, 255], default=255, help="medium or strong detail")
    parser.add_argument("--margin", type=int, default=3, help="expand a tracked silhouette by this many pixels")
    parser.add_argument("--depth-model", type=Path, help="local Depth Anything V2 Small ONNX file")
    parser.add_argument("--near", type=int, default=800, help="nearest virtual depth, mm")
    parser.add_argument("--far", type=int, default=1200, help="farthest virtual depth, mm")
    parser.add_argument("--timing", type=Path, help="same timeline as track.py, cuts reset both guides")
    parser.add_argument("--raw", action="store_true", help="write packed .mask and .depth files in place of PNG")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    try:
        run(parser.parse_args())
    except (OSError, ValueError, ImportError, cv.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
