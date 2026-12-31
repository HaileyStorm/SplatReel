"""Fit mesh-free SplatReel drawings from a local video or still images."""

import argparse
from contextlib import ExitStack
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryFile
from time import perf_counter
from zlib import crc32

import cv2
import numpy as np

IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".ppm"}
COUNT = 729
SPLAT = np.dtype([("xyz", "<f4", 3), ("scale", "<f4", 3),
                  ("rgba", "u1", 4), ("wxyz", "u1", 4)])


def network(model, threads, device="cpu", *, spin=True):
    import onnxruntime as ort
    providers = ["CPUExecutionProvider"]
    if device == "cuda":
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise ValueError("CUDA requested, but this ONNX Runtime has no CUDA provider")
        # Prefer an installed cuDNN wheel if present. A system installation
        # on the library path also works without importing a training stack.
        from importlib.util import find_spec
        if find_spec("nvidia") and find_spec("nvidia.cudnn") and hasattr(ort, "preload_dlls"):
            ort.preload_dlls(cuda=False, cudnn=True, directory="")
        providers.insert(0, ("CUDAExecutionProvider",
                             {"device_id": 0, "cudnn_conv_algo_search": "HEURISTIC",
                              "use_tf32": 0}))
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = threads
    if not spin:
        settings.add_session_config_entry("session.intra_op.allow_spinning", "0")
    data = model if isinstance(model, bytes) else model.read_bytes()
    session = ort.InferenceSession(data, settings, providers=providers)
    if device == "cuda":
        if "CUDAExecutionProvider" not in session.get_providers():
            raise ValueError("CUDA provider failed to initialize, check your CUDA and cuDNN libraries")
        session.disable_fallback()
    return session


class Tracker:
    """Track one crop by its last landmarks and redetect on loss."""

    def __init__(self, folder, threads, device, fp16=False):
        self.yunet = cv2.FaceDetectorYN.create(
            str(folder / "face_detector.onnx"), "", (320, 320), 0.7, 0.3, 5000,
            cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU)
        self.graph = folder / ("landmarks_fp16.onnx" if fp16 else "landmarks.onnx")
        self.glr = network(self.graph, threads, device)
        self.previous = None

    def detect(self, rgba):
        h, w = rgba.shape[:2]
        # Retain small, turned faces in wide shots. This runs only when
        # acquiring a track. Subsequent crops still use the same network.
        side = 640 if max(h, w) > 640 else 320
        self.yunet.setInputSize((side, side))
        ratio = side / max(h, w)
        target = (max(1, round(w * ratio)), max(1, round(h * ratio)))
        pad = np.zeros((side, side, 3), np.uint8)
        pad[:target[1], :target[0]] = cv2.resize(rgba[:, :, 2::-1], target)
        faces = self.yunet.detect(pad)[1]
        if faces is None or not len(faces):
            return None
        box = faces[np.argmax(faces[:, 2] * faces[:, 3] * faces[:, -1])]
        x, y, w, h = box[:4] / ratio
        return np.array([[x, y - 0.12 * h], [x + w, y + h]], dtype=np.float32)

    def sample(self, rgba, area):
        lo, hi = area.min(0), area.max(0)
        side = float(np.max(hi - lo)) * 1.2
        if side < 1 or not math.isfinite(side):
            return None
        origin = (lo + hi - side) * 0.5
        # Tiny differences between inference kernels otherwise change the
        # next crop's interpolation weights and accumulate as tracking drift.
        # Snap the input crop only. The predicted landmarks stay continuous.
        quantum = max(0.5, round(side / 256))
        side = float(np.rint(side / quantum) * quantum)
        origin = np.rint(origin / quantum) * quantum
        pixel = side / 448
        transform = np.array([[pixel, 0, origin[0]], [0, pixel, origin[1]]])
        crop = cv2.warpAffine(rgba, transform, (448, 448),
                              flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
        uv, variance = self.glr.run(["landmarks_pixel", "landmarks_variances"],
                                    {"image": np.ascontiguousarray(crop[None, :, :, :3])})
        xy = uv[0] * pixel + origin
        sigma = np.sqrt(np.maximum(variance[0], 0)) / 448
        if not np.isfinite(xy).all() or not np.isfinite(sigma).all():
            return None
        return np.column_stack((xy, sigma)).astype("<f4", copy=False)

    def track(self, rgba, cut):
        if cut:
            self.previous = None
        # A bad track gets one attempt at redetection in this same frame.
        for fresh in ((False, True) if self.previous is not None else (True,)):
            if fresh:
                area = self.detect(rgba)
                if area is None:
                    break
                initial = self.sample(rgba, area)
                if initial is None:
                    break
                self.previous = initial[:, :2]
            found = self.sample(rgba, self.previous)
            if found is None:
                continue
            xy = found[:, :2]
            visible = ((xy >= 0) & (xy < rgba.shape[1::-1])).all(axis=1)
            if (visible.mean() >= 0.35 and np.max(np.ptp(xy, axis=0)) >= 48
                    and np.median(found[:, 2]) <= 0.018):
                self.previous = xy
                return found, fresh
        self.previous = None
        return None, False


def refit_pose(last, glr, camera):
    """Refit a recent valid 3D shape to current rays when a profile turns."""
    if last is None or glr is None:
        return None
    points, scale = last
    observed = glr[:, :2].astype(np.float64)
    extent = np.ptp(observed, axis=0).max()
    if extent < 1 or not np.isfinite(observed).all():
        return None
    f, c = camera.diagonal()[:2], camera[:2, 2]
    rays = (observed - c) / f
    confidence = 1 / (1 + (glr[:, 2:] / 0.01)**2)
    u, v = rays.T
    center = points.mean(0, dtype=np.float64)
    local = points - center
    start = center.copy()
    prev = points[:, :2] / points[:, 2:] * f + c
    if np.linalg.norm((observed - prev).mean(0)) > 0.45 * extent:
        return None
    jac = np.zeros((len(points), 2, 6))
    jac[:, 0, 3] = jac[:, 1, 4] = 1
    jac[:, :, 5] = -rays
    for _ in range(8):
        xyz = local + center
        # Linearize the two ray constraints X-uZ=0, Y-vZ=0 about the
        # centroid. Each row has three rotation and three translation terms.
        residual = rays * xyz[:, 2:] - xyz[:, :2]
        x, y, z = local.T
        jac[:, 0, 0], jac[:, 0, 1], jac[:, 0, 2] = -u*y, z+u*x, -y
        jac[:, 1, 0], jac[:, 1, 1], jac[:, 1, 2] = -z-v*y, v*x, x
        error = np.linalg.norm(residual * f, axis=1, keepdims=True)
        weight = confidence / np.maximum(1, error / (.04*extent*center[2]))
        a = jac.reshape(-1, 6)
        w = (jac * weight[:, :, None]).reshape(-1, 6).T
        try:
            step = np.linalg.solve(w @ a, w @ residual.ravel())
        except np.linalg.LinAlgError:
            return None
        theta = np.linalg.norm(step[:3])
        if not np.isfinite(step).all() or theta > .65:
            return None
        rotation = cv2.Rodrigues(step[:3])[0]
        local = local @ rotation.T
        center += step[3:]
        if not .65*start[2] < center[2] < 1.5*start[2]:
            return None
        if np.dot(step, step) < 1e-12:
            break
    rigid = local + center
    if not np.isfinite(rigid).all() or rigid[:, 2].min() < .03:
        return None
    predicted = rigid[:, :2] / rigid[:, 2:] * f + c
    gap = np.median(np.linalg.norm(observed - predicted, axis=1))
    if gap > 0.065 * extent:
        return None
    xy = predicted + (observed - predicted) * confidence
    xyz = rigid.copy()
    xyz[:, :2] = (xy - c) * xyz[:, 2:] / f
    # Propagate only the rigid result. Reapplying image-space corrections
    # to the reference would distort the shape over a long profile turn.
    return (rigid, scale), (xyz.astype(np.float32), xy.astype(np.float32), scale)


class Landmarks:
    """Apply the GNM Head v4 joint hierarchy to its reduced landmark basis."""

    def __init__(self, folder):
        self.params = network(folder / "params.onnx", 1)
        with np.load(folder / "geometry.npz", allow_pickle=False) as archive:
            self.g = {k: archive[k] for k in ("template", "joints", "weights",
                                             "expression_basis", "identity_basis", "joint_basis")}
        # Lock the footprint to local sampling density in the neutral basis.
        # The fourth neighbour avoids coincident markers and near-duplicates.
        template = self.g["template"]
        squared = np.sum((template[:, None] - template) ** 2, axis=2)
        spacing = np.sqrt(np.partition(squared, 4, axis=1)[:, 4])
        radius = np.clip(0.45 * spacing, 0.0008, 0.012)
        self.scale = np.column_stack((radius, radius, radius * 0.4))
        self.reset()

    def reset(self):
        self.anchor = self.reference = self.last = None
        self.recovered = False

    @staticmethod
    def align(xyz, rays, confidence):
        # Changing the shape changes the camera-space center. Solve for a
        # common translation against the observed rays without stretching
        # the locked face. Eliminate x and y by subtracting weighted means.
        weights = confidence / confidence.sum()
        offsets = rays * xyz[:, 2:] - xyz[:, :2]
        mean = (weights * rays).sum(0)
        centered = rays - mean
        spread = (weights * centered ** 2).sum()
        dz = -(weights * centered * offsets).sum() / max(spread, 1e-8)
        xyz[:, :2] += (weights * offsets).sum(0) + mean * dz
        xyz[:, 2] += dz

    def calibrate(self, path, xyz, xy, camera, head, tolerance):
        if not path.is_file() or path.stat().st_size != COUNT * SPLAT.itemsize:
            raise ValueError(f"expected a 729-record landmark reference at {path}")
        raw = np.fromfile(path, dtype=SPLAT, count=COUNT)
        points, scale = raw["xyz"], raw["scale"]
        if (len(raw) != COUNT or not np.isfinite(points).all() or not np.isfinite(scale).all()
                or points[:, 2].min() <= 0 or scale.min() <= 0):
            raise ValueError(f"invalid reference positions or scales in {path}")
        uv = points[:, :2] / points[:, 2:] * camera.diagonal()[:2] + camera[:2, 2]
        if np.median(np.linalg.norm(uv - xy, axis=1)) > tolerance:
            raise ValueError(f"reference does not project onto this frame: {path}")
        # Separate global depth calibration from local offsets, which
        # rotate with the head. Keep the current image for color.
        ratio = np.median(points[:, 2] / xyz[:, 2])
        self.reference = ratio, (points - xyz * ratio) @ head, scale
        return points, uv, scale

    def basis(self, shape):
        g = self.g
        neutral = shape @ g["identity_basis"]
        pivots = g["joints"] + (shape @ g["joint_basis"]).reshape(4, 3)
        return neutral, pivots

    def project(self, glr, camera, key, reference):
        self.recovered = False
        fit = self._estimate(glr, camera, key, reference)
        if fit is not None:
            self.last = fit[0], fit[2]
        elif not key:
            recovered = refit_pose(self.last, glr, camera)
            if recovered is not None:
                self.last, fit = recovered
                self.recovered = True
        if fit is None:
            self.reset()
        return fit

    def _estimate(self, glr, camera, key, reference):
        names = ["expression.coefficients", "identity.coefficients", "rotations.rotmats",
                 "translation.camera", "valid"]
        expr, shape, turns, shift, valid = self.params.run(
            names, {"points": np.ascontiguousarray(glr[None, :, :2]),
                    "camera_to_image": camera[None]})
        if not valid[0]:
            return None
        g = self.g
        neutral, pivots = self.anchor or self.basis(shape[0])
        local = g["template"] + (expr[0] @ g["expression_basis"] + neutral).reshape(COUNT, 3)
        axes = turns[0].copy()
        moved = np.empty_like(pivots)
        moved[0] = pivots[0] + shift[0]
        for child, parent in enumerate((0, 1, 1), start=1):
            moved[child] = moved[parent] + axes[parent] @ (pivots[child] - pivots[parent])
            axes[child] = axes[parent] @ axes[child]
        offsets = local[:, None] - pivots
        posed = np.einsum("jab,ijb->ija", axes, offsets) + moved
        xyz = np.einsum("ij,ija->ia", g["weights"], posed)
        focal, principal = camera.diagonal()[:2], camera[:2, 2]
        sigma = glr[:, 2:] / 0.01
        if self.anchor is not None:
            # A fixed shape has less freedom to follow the observed face.
            # Give the live image more weight when compensating that bias.
            sigma /= 1.25
            self.align(xyz, (glr[:, :2] - principal) / focal, 1 / (1 + sigma ** 2))
        if not np.isfinite(xyz).all() or xyz[:, 2].min() < 0.03:
            return None
        # Retain model depth. Pull the projected location toward a confident
        # image observation, leaving uncertain landmarks closer to the fit.
        xy = xyz[:, :2] / xyz[:, 2:] * focal + principal
        residual = glr[:, :2] - xy
        tolerance = 0.08 * np.ptp(glr[:, :2], axis=0).max()
        if np.median(np.linalg.norm(residual, axis=1)) > tolerance:
            return None
        xy += residual / (1 + sigma ** 2)
        xyz[:, :2] = (xy - principal) * xyz[:, 2:] / focal
        scale = self.scale
        if key:
            self.anchor = neutral, pivots
            if reference is not None:
                return self.calibrate(reference, xyz, xy, camera, axes[1], tolerance)
        elif self.reference is not None:
            ratio, delta, scale = self.reference
            xyz = xyz * ratio + delta @ axes[1].T
            if xyz[:, 2].min() <= 0:
                return None
            shifted = xyz[:, :2] / xyz[:, 2:] * focal + principal
            xy += (shifted - xy) * (1 - 1 / (1 + sigma ** 2))
            xyz[:, :2] = (xy - principal) * xyz[:, 2:] / focal
        return xyz, xy, scale


def splats(rgba, fitted, camera):
    if fitted is None:
        # A visible, frame-specific fallback without inventing a face or pose.
        h, w = rgba.shape[:2]
        xy = (np.indices((27, 27))[::-1].reshape(2, -1).T.astype("f") + 0.5) * (w / 27, h / 27)
        xy = xy.astype(np.float32)
        xyz = np.ones((COUNT, 3), np.float32)
        xyz[:, :2] = (xy - camera[:2, 2]) / camera.diagonal()[:2]
        radius = 0.6 * max(w / camera[0, 0], h / camera[1, 1]) / 27
        scale = [radius, radius, radius * 0.4]
    else:
        xyz, xy, scale = fitted
    out = np.empty(COUNT, dtype=SPLAT)
    out["xyz"] = xyz
    out["scale"] = scale
    if not (np.isfinite(out["xyz"]).all() and np.isfinite(out["scale"]).all()
            and out["scale"].min() > 0 and np.isfinite(xy).all()):
        raise ValueError("invalid camera or reference scale")
    out["rgba"] = cv2.remap(rgba, xy[:, None, :], None, cv2.INTER_LINEAR)[:, 0]
    out["wxyz"] = [255, 128, 128, 128]
    return out


def inputs(source, stack):
    if source.is_dir() or source.suffix.lower() in IMAGES:
        paths = ([source] if source.is_file() else
                 sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGES))

        def images():
            for path in paths:
                raw = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if raw is None or raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[2] not in (3, 4):
                    raise ValueError(f"expected 8-bit RGB(A) image at {path}")
                yield cv2.cvtColor(raw, cv2.COLOR_BGR2RGBA)
        return images(), Fraction(24)
    if not source.is_file():
        raise ValueError(f"missing local input {source}")
    # Keep FFmpeg from following a local playlist onto the network.
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "protocol_whitelist;file"
    video = cv2.VideoCapture(str(source.resolve()), cv2.CAP_FFMPEG,
                             [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE])
    stack.callback(video.release)
    if not video.isOpened():
        raise ValueError(f"cannot open {source}")
    expected = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    def frames():
        count = 0
        while True:
            ok, image = video.read()
            if not ok:
                break
            count += 1
            yield cv2.cvtColor(image, cv2.COLOR_BGR2RGBA)
        if expected > 0 and expected != count:
            raise ValueError(f"video reported {expected} frames, read {count}")

    rate = video.get(cv2.CAP_PROP_FPS)
    return frames(), Fraction(rate).limit_denominator(100000) if math.isfinite(rate) else None


def metadata(path):
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split()
        start, hold, cut = map(int, fields[:3])
        lens = np.array(fields[3:], np.float32)
        if (not 0 <= start < start + hold <= 0xffffffff or cut not in (0, 1)
                or (rows and start != sum(rows[-1][:2]))
                or len(lens) != 4 or not np.isfinite(lens).all()):
            raise ValueError(f"invalid timing row {line}")
        rows.append((start, hold, cut, lens))
    return rows


class GuideMap:
    """One aligned image for the whole input, or exactly one per drawing."""

    def __init__(self, source, depth=False):
        self.suffix = ".depth" if depth else ".mask"
        self.dtype = np.dtype("<u2" if depth else "u1")
        self.reuse = source.is_file()
        self.cached = None
        formats = {self.suffix, ".png", ".pgm"}
        if self.reuse:
            self.files = [source] if source.suffix.lower() in formats else []
        else:
            self.files = sorted(p for p in source.iterdir() if p.suffix.lower() in formats)
        if not self.files:
            raise ValueError(f"expected grayscale PNG, PGM or {self.suffix} maps at {source}")

    def frame(self, i, shape):
        if self.cached is not None:
            return self.cached
        if i >= len(self.files):
            raise ValueError(f"missing {self.suffix} map at frame {i}")
        path = self.files[i]
        if path.suffix.lower() == self.suffix:
            if path.stat().st_size != shape[0] * shape[1] * self.dtype.itemsize:
                raise ValueError(f"wrong file length at {path}")
            values = np.fromfile(path, self.dtype).reshape(shape)
        else:
            values = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
        if values is None or values.shape != shape or values.dtype != self.dtype:
            raise ValueError(f"expected a {shape[1]}×{shape[0]} grayscale {self.dtype} map at {path}")
        if self.suffix == ".depth" and not values.all():
            raise ValueError(f"depth must be positive millimetres at {path}")
        if self.reuse:
            self.cached = values
        return values

    def finish(self, count):
        if not self.reuse and len(self.files) != count:
            raise ValueError(f"expected {count} {self.suffix} maps, found {len(self.files)}")


def readings(frames, authored):
    """Use identical frame validation, timing and intrinsics on both passes."""
    size = None
    for i, rgba in enumerate(frames):
        h, w = rgba.shape[:2]
        if size is None:
            size = (w, h)
            f = math.hypot(*size) * math.sqrt(3) / 2
            default = np.array([f, f, w / 2, h / 2], np.float32)
        if size != (w, h) or max(size) > 4096 or i >= 1_000_000:
            raise ValueError("frames must have fixed dimensions up to 4096 and count up to 1000000")
        if authored is not None and i >= len(authored):
            raise ValueError("too few timing rows")
        timing = authored[i] if authored is not None else (i, 1, int(i == 0), default)
        lens = timing[3]
        fx, fy, cx, cy = lens if np.all(lens[:2] > 0) else default
        camera = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float32)
        yield i, rgba, timing, camera
    if size is None or (authored is not None and len(authored) != i + 1):
        raise ValueError("empty input or excess timing rows")


class ShotPlan:
    """Cache compact observations, then replay pixels with one shape per track."""

    dtype = np.dtype([("image", "<u4"), ("present", "?"), ("fresh", "?"),
                      ("camera", "<f4", (3, 3)), ("glr", "<f4", (COUNT, 3))], align=True)

    def __init__(self, cache, source, tracker, head, anchors):
        self.cache = cache
        self.starts = {}
        self.tracks = []
        self.inference = 0.
        means = []
        active = None
        automatic = True
        row = np.zeros(1, dtype=self.dtype)
        for i, rgba, timing, camera in source:
            cut = timing[2]
            start = perf_counter()
            glr, fresh = tracker.track(rgba, cut)
            if cut or fresh or glr is None or i in anchors:
                # Supplied references always take priority from their frame
                # forward. Never combine shapes across a redetection or cut.
                active = None
                automatic = i not in anchors
            if automatic and glr is not None:
                if active is None:
                    active = dict(start=i, first=None, total=None, count=0)
                    means.append(active)
                identity, valid = head.params.run(
                    ["identity.coefficients", "valid"],
                    {"points": np.ascontiguousarray(glr[None, :, :2]), "camera_to_image": camera[None]})
                if valid[0] and np.isfinite(identity).all():
                    if not active["count"]:
                        active["total"] = np.zeros_like(identity[0], dtype=np.float64)
                        active["first"] = i
                    active["last"] = i
                    active["total"] += identity[0]
                    active["count"] += 1
            self.inference += perf_counter() - start
            row["image"], row["camera"] = crc32(rgba), camera
            row["present"], row["fresh"] = glr is not None, fresh
            if glr is not None:
                row["glr"] = glr
            cache.write(row.tobytes())
        self.length = i + 1
        self.size = rgba.shape
        start = perf_counter()
        for segment in means:
            count = segment["count"]
            if not count:
                continue
            mean = (segment["total"] / count).astype(np.float32)
            # A valid identity estimate can still fail reprojection with
            # the common shape. Start from a pose we can actually render.
            basis = head.basis(mean)
            head.reset()
            for first in range(segment["first"], segment["last"] + 1):
                head.anchor = basis
                row = self.get(first)
                fit = head.project(row["glr"], row["camera"], False, None)
                if fit is not None:
                    break
            else:
                continue
            index, seed = first, None
            if first > segment["start"]:
                # Work back from a later usable pose over a leading profile.
                # Keep only the rigid state for the earliest reachable frame.
                last = fit[0], fit[2]
                for frame in range(first - 1, segment["start"] - 1, -1):
                    row = self.get(frame)
                    back = refit_pose(last, row["glr"], row["camera"])
                    if back is None:
                        break
                    index, seed, last = frame, last, back[0]
            self.starts[index] = mean, seed
            self.tracks.append(dict(start=segment["start"], observations=count,
                                    first_valid=first, apply_from=index))
        head.reset()
        self.inference += perf_counter() - start

    def get(self, i):
        self.cache.seek(i * self.dtype.itemsize)
        return np.frombuffer(self.cache.read(self.dtype.itemsize), dtype=self.dtype, count=1)[0]

    def replay(self, i, rgba):
        if i >= self.length or rgba.shape != self.size:
            raise ValueError("input changed between shot passes")
        row = self.get(i)
        if row["image"] != crc32(rgba):
            raise ValueError(f"input changed between shot passes at frame {i}")
        return (row["glr"] if row["present"] else None), bool(row["fresh"])


def run(args):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    start = perf_counter()
    tracker = Tracker(args.model_dir, args.threads, args.device, args.fp16) if args.model_dir else None
    modes = ["landmarks", "raster"] if args.mode == "both" else [args.mode]
    generator = Landmarks(args.model_dir) if "landmarks" in modes or "portrait" in modes else None
    guides = []
    if args.mask:
        guides.append(GuideMap(args.mask))
    if args.depth:
        guides.append(GuideMap(args.depth, depth=True))
    authored = metadata(args.timing) if args.timing else None
    anchors = {frame: None for frame in args.keyframe}
    for ref in args.reference:
        frame, sep, path = ref.partition("=")
        index, path = (int(frame), path) if sep and frame.isdigit() else (0, ref)
        if index in anchors:
            raise ValueError(f"multiple anchors for frame {index}")
        anchors[index] = Path(path)
    if len(set(args.keyframe)) != len(args.keyframe):
        raise ValueError("duplicate keyframe")
    if anchors and (generator is None or min(anchors) < 0):
        raise ValueError("anchors require landmarks and nonnegative frame numbers")
    missing, fallback, recovered = [], [], []
    plan = None
    inference = 0.0
    with ExitStack() as stack:
        decoder = stack.enter_context(ExitStack())
        frames, rate = inputs(args.source, decoder)
        if args.fps is not None:
            rate = args.fps
        if rate is None or rate <= 0 or max(rate.numerator, rate.denominator) > 0xffffffff:
            raise ValueError("provide a positive --fps fraction")
        args.output.mkdir(parents=True)
        tables = {}
        for mode in modes:
            folder = args.output / mode
            folder.mkdir()
            tables[mode] = stack.enter_context((folder / "timeline.tsv").open("x", newline=""))
        ready = perf_counter()
        if args.shot:
            cache = stack.enter_context(TemporaryFile(dir=args.output))
            plan = ShotPlan(cache, readings(frames, authored), tracker, generator, anchors)
            inference += plan.inference
            decoder.close()
            frames, _ = inputs(args.source, stack)
        last_missing = False
        for i, rgba, (tick, hold, cut, lens), camera in readings(frames, authored):
            height, width = rgba.shape[:2]
            before = perf_counter()
            if plan:
                glr, fresh = plan.replay(i, rgba)
            else:
                glr, fresh = tracker.track(rgba, cut) if tracker else (None, False)
            if tracker and glr is None:
                missing.append(i)
            key, fitted = i in anchors, None
            if generator is not None:
                if cut or fresh or key:
                    generator.reset()
                if plan and i in plan.starts:
                    shape, generator.last = plan.starts[i]
                    generator.anchor = generator.basis(shape)
                fitted = (generator.project(glr, camera, key, anchors.get(i))
                          if glr is not None else None)
                if fitted is None:
                    if key:
                        raise ValueError(f"cannot anchor frame {i} without a usable fit")
                    generator.reset()
                    fallback.append(i)
                elif generator.recovered:
                    recovered.append(i)
            if tracker:
                inference += perf_counter() - before
            if args.strict and (glr is None or (generator is not None and fitted is None)):
                raise ValueError(f"no usable fit for frame {i}")
            for mode, table in tables.items():
                base = args.output / mode / f"{i:07d}"
                reset = cut or fresh or i == 0
                if mode in ("raster", "scene"):
                    path = base.with_suffix(".rgba")
                    rgba.tofile(path)
                    for guide in guides:
                        guide.frame(i, rgba.shape[:2]).tofile(base.with_suffix(guide.suffix))
                    if glr is not None:
                        glr.tofile(base.with_suffix(".glr"))
                else:
                    path = base.with_suffix(".splat")
                    splats(rgba, fitted, camera).tofile(path)
                    if mode == "portrait":
                        path = base.with_suffix(".rgba")
                        rgba.tofile(path)
                    reset = reset or key or (fitted is None) != last_missing
                    last_missing = fitted is None
                values = [tick, hold, int(reset), *(format(float(v), ".9g") for v in lens), path.name]
                print(*values, sep="\t", file=table)
        if plan and plan.length != i + 1:
            raise ValueError("input changed between shot passes")
        if anchors and max(anchors) > i:
            raise ValueError("anchor beyond end of input")
        for guide in guides:
            guide.finish(i + 1)
    fitted_at = perf_counter()
    stats = dict(frames=i + 1, width=width, height=height,
                 fps=f"{rate.numerator}/{rate.denominator}", group=args.group,
                 missing_glr=missing, fallback_grid=fallback, pose_refit=recovered, modes=modes,
                 anchors=sorted(anchors), references=sorted(i for i, p in anchors.items() if p),
                 threads=args.threads, inference_seconds=inference,
                 landmark_device=args.device if tracker else None,
                 landmark_model=tracker.graph.name if tracker else None,
                 setup_seconds=ready - start, fit_and_write_seconds=fitted_at - ready)
    if plan:
        stats["shot_shapes"] = plan.tracks
    if guides:
        stats["maps"] = [guide.suffix for guide in guides]
    if args.splatreel:
        stats["pack"] = {}
        for mode in modes:
            target = args.output / f"{mode}.sreel"
            action = {
                "landmarks": ["pack", target, "32"],
                "raster": ["human-fit", target],
                "scene": ["scene-fit", target],
                "portrait": ["portrait-fit", target],
            }[mode]
            profile = args.codec or ("adaptive" if mode == "raster" else "human")
            if profile != "adaptive":
                action.insert(0, "--" + profile)
            command = [args.splatreel, "--threads", str(args.threads), *action, str(width),
                       str(height), stats["fps"], str(args.group), args.output / mode / "timeline.tsv"]
            if mode in ("raster", "scene") and args.raster_guide:
                command.append(args.raster_guide)
            before = perf_counter()
            subprocess.run(command, check=True)
            stats["pack"][mode] = dict(seconds=perf_counter() - before, bytes=target.stat().st_size,
                                       codec=profile)
    print(json.dumps(stats), flush=True)
    (args.output / "track.json").write_text(json.dumps(stats, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="local video, RGB(A) image, or image directory")
    parser.add_argument("output", type=Path, help="fresh output directory")
    parser.add_argument("--model-dir", type=Path, help="local GNM v4 Lite models for face tracking")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                        help="device for the image landmark network")
    parser.add_argument("--fp16", action="store_true",
                        help="use the smaller mixed-precision landmark model instead of full precision")
    parser.add_argument("--raster-guide", type=Path, help="registered .raw or timed .sreel guide for --splatreel")
    parser.add_argument("--mask", type=Path, help="full-size grayscale 8-bit detail map or directory, white protects detail")
    parser.add_argument("--depth", type=Path, help="full-size grayscale 16-bit Z in positive mm, one image or a directory")
    parser.add_argument("--mode", choices=["landmarks", "raster", "portrait", "both", "scene"],
                        help="scene with depth, raster with a mask, otherwise landmarks with models or raster without")
    parser.add_argument("--fps", type=Fraction, help="tick rate, e.g. 30000/1001")
    parser.add_argument("--timing", type=Path, help="one row per input: tick hold cut fx fy cx cy")
    parser.add_argument("--shot", action="store_true",
                        help="use all tracked frames for head shape and recover leading profiles in two passes")
    parser.add_argument("--keyframe", type=int, action="append", default=[], metavar="FRAME",
                        help="hold the shape predicted at this zero-based frame until a cut or loss")
    parser.add_argument("--reference", action="append", default=[], metavar="[FRAME=]FILE.splat",
                        help="also carry calibrated landmark geometry and scales (default frame 0)")
    parser.add_argument("--strict", action="store_true", help="stop on missing detections or failed fits")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--group", type=int, default=12)
    parser.add_argument("--splatreel", help="optionally pack with this local splatreel executable")
    parser.add_argument("--codec", choices=["adaptive", "human", "best", "ordered", "cuda"],
                        help="compression choice independent of the landmark device")
    args = parser.parse_args()
    if not args.mode:
        if args.depth:
            args.mode = "scene"
        elif args.mask or args.raster_guide or not args.model_dir:
            args.mode = "raster"
        else:
            args.mode = "landmarks"
    if bool(args.depth) != (args.mode == "scene"):
        parser.error("scene mode and --depth must be used together")
    if not args.model_dir and (args.mode not in ("raster", "scene") or args.strict or args.device == "cuda" or args.fp16):
        parser.error("face tracking requires --model-dir")
    if (args.raster_guide or args.mask) and args.mode not in ("raster", "both", "scene"):
        parser.error("--mask and --raster-guide apply to raster, scene or both mode")
    if args.raster_guide and not args.splatreel:
        parser.error("--raster-guide requires --splatreel")
    if args.shot and args.mode in ("raster", "scene"):
        parser.error("--shot requires landmarks, portrait or both mode")
    if args.codec and not args.splatreel:
        parser.error("--codec requires --splatreel")
    if not 1 <= args.group <= 64 or args.threads <= 0:
        parser.error("expected 1..64 for group and a positive thread count")
    try:
        run(args)
    except (ValueError, OSError, cv2.error, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
