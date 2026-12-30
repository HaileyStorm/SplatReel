"""Convert the pinned native 3DGS subset for a separate non-commercial control.
Run in a directory with the eight original PLYs. No redistribution of media.
"""
import hashlib
import json
from pathlib import Path
import numpy as np


def load(item):
    path = Path(item["name"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(f"Wrong source: {path}")
    fields = ["x", "y", "z", "nx", "ny", "nz"]
    fields += [f"f_dc_{i}" for i in range(3)] + [f"f_rest_{i}" for i in range(45)]
    fields += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    with path.open("rb") as f:
        def line():
            return f.readline(256).decode("ascii").strip()
        if line() != "ply" or line() != "format binary_little_endian 1.0":
            raise ValueError("Wrong PLY format")
        count = int(line().removeprefix("element vertex "))
        if not 0 < count <= 1_048_576:
            raise ValueError("Bad vertex count")
        if any(line() != f"property float {x}" for x in fields) or line() != "end_header":
            raise ValueError("Unexpected schema")
        a = np.fromfile(f, "<f4").reshape(count, len(fields))
    # Keep every vertex and the original order. Scale, color, opacity and
    # rotation conversion is a lossy adapter, outside the codec boundary.
    out = np.empty((count, 32), "u1")
    out.view("<f4")[:, :3] = a[:, :3]
    out.view("<f4")[:, 3:6] = np.exp(a[:, 55:58].astype("f8"))
    out[:, 24:27] = np.clip(np.rint(255*(0.5+0.28209479177387814*a[:, 6:9].astype("f8"))), 0, 255)
    out[:, 27] = np.rint(255/(1+np.exp(-a[:, 54].astype("f8"))))
    q = a[:, 58:62].astype("f8")
    length = np.linalg.norm(q, axis=1)
    if not np.all(length > 0):
        raise ValueError("Undefined rotation")
    out[:, 28:] = np.clip(np.rint(128+128*q/length[:, None]), 0, 255)
    return out.tobytes()


if __name__ == "__main__":
    folder = Path("kungfu")
    folder.mkdir()
    manifest = json.loads(Path(__file__).with_name("capture.json").read_text(encoding="utf8"))
    with (folder/"timeline.tsv").open("x") as timeline:
        for i, entry in enumerate(manifest["files"]):
            name = f"{i:07d}.splat"
            (folder/name).write_bytes(load(entry))
            print(i, 1, int(i == 0), 0, 0, 0, 0, name, file=timeline)
