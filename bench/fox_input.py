"""Sample the skinned Fox surface at fixed barycentric locations."""
import hashlib
import io
import json
import struct

import numpy as np
from PIL import Image

URL = "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/Fox/glTF-Binary/Fox.glb"
SOURCE = "https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/Fox/README.md"
CREDITS = ("Fox model: PixelMannen, 2014 (CC0 1.0). Rigging and animation: "
           "© 2014 tomkranis. glTF conversion: © 2017 @AsoboStudio and @scurest. "
           "Rig and conversion: https://creativecommons.org/licenses/by/4.0/ . "
           "Modified here by sampling Run and converting the textured mesh to surfel records.")
DIGEST = "d97044e701822bac5a62696459b27d7b375aada5de8574ed4362edbba94771f7"


def prepare(blob, folder):
    folder.mkdir()
    if hashlib.sha256(blob).hexdigest() != DIGEST:
        raise ValueError("Not the frozen Fox source")
    end = 20 + struct.unpack_from("<I", blob, 12)[0]
    g = json.loads(blob[20:end])
    binary = memoryview(blob)[end + 8:]

    def view(i):
        v = g["bufferViews"][i]
        offset = v["byteOffset"]
        return binary[offset:offset + v["byteLength"]]

    def array(i):
        a = g["accessors"][i]
        k = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
        t = {5126: "<f4", 5123: "<u2"}[a["componentType"]]
        data = np.frombuffer(view(a["bufferView"]), t, a["count"] * k, a.get("byteOffset", 0))
        return data.reshape(-1, k).astype(np.float64 if t == "<f4" else np.int32)


    anim = next(a for a in g["animations"] if a["name"] == "Run")
    tracks = []
    for channel in anim["channels"]:
        sampler = anim["samplers"][channel["sampler"]]
        assert sampler.get("interpolation", "LINEAR") == "LINEAR"
        target = channel["target"]
        tracks.append((target["node"], target["path"], array(sampler["input"]).ravel(),
                       array(sampler["output"])))
    times = tracks[0][2]
    assert all(np.array_equal(track[2], times) for track in tracks)
    skin = g["skins"][0]
    ibm = array(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    attr = g["meshes"][0]["primitives"][0]["attributes"]
    pos = array(attr["POSITION"])
    xyzw = np.column_stack((pos, np.ones(len(pos))))
    joints = array(attr["JOINTS_0"])
    weights = array(attr["WEIGHTS_0"])
    weights /= weights.sum(axis=1, keepdims=True)

    def vertices(t):
        nodes = [dict(n) for n in g["nodes"]]
        for idx, name, clock, keys in tracks:
            k = np.clip(clock.searchsorted(t, side="right"), 1, len(clock) - 1)
            u = (t - clock[k-1]) / (clock[k] - clock[k-1])
            a, b = keys[k-1], keys[k]
            if name == "translation":
                v = a + u * (b - a)
            else:
                assert name == "rotation"
                a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
                if a @ b < 0:
                    b = -b
                theta = np.arccos(np.clip(a @ b, 0, 1))
                v = ((1-u)*a + u*b if theta < 1e-7 else
                     (np.sin((1-u)*theta)*a + np.sin(u*theta)*b) / np.sin(theta))
            nodes[idx][name] = v
        world = np.empty((len(nodes), 4, 4))

        def visit(i, parent):
            n = nodes[i]
            q = np.array(n.get("rotation", [0, 0, 0, 1]))
            x, y, z, w = q / np.linalg.norm(q)
            rot = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                            [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                            [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
            local = np.eye(4)
            local[:3, :3] = rot * n.get("scale", [1, 1, 1])
            local[:3, 3] = n.get("translation", [0, 0, 0])
            world[i] = parent @ local
            for child in n.get("children", []):
                visit(child, world[i])

        for root in g["scenes"][g["scene"]]["nodes"]:
            visit(root, np.eye(4))
        palette = world[skin["joints"]] @ ibm
        return np.einsum("vj,vjkl,vl->vk", weights, palette[joints, :3, :], xyzw).reshape(-1, 3, 3)


    # Ten fixed interior points per triangle. No sorting or visibility filtering.
    bary = np.array([(i, j, 3-i-j) for i in range(4) for j in range(4-i)])
    bary = (bary + 1/3) / 4
    uv = (bary @ array(attr["TEXCOORD_0"]).reshape(-1, 3, 2)).reshape(-1, 2)
    image = Image.open(io.BytesIO(view(g["images"][0]["bufferView"]))).convert("RGBA")
    texel = np.floor((uv % 1) * image.size).astype(int)
    layout = np.dtype([("xyz", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("wxyz", "u1", 4)])
    out = np.empty(len(uv), dtype=layout)
    out["rgba"] = np.asarray(image)[texel[:, 1], texel[:, 0]]
    out["scale"] = [1.0, 1.0, 0.2]
    rows, frames = [], []
    digest = hashlib.sha256()
    for i, t in enumerate(np.linspace(times[0], times[-1], 24, endpoint=False)):
        tri = vertices(t)
        out["xyz"] = (bary @ tri).reshape(-1, 3)
        normal = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        length = np.linalg.norm(normal, axis=1)
        normal[length < 1e-10] = [0, 0, 1]
        x, y, z = (normal / np.linalg.norm(normal, axis=1)[:, None]).T
        # Shortest rotation from +Z to the face normal, WXYZ byte convention.
        q = np.column_stack((1 + z, -y, x, np.zeros_like(x)))
        q[np.linalg.norm(q, axis=1) < 1e-10] = [0, 1, 0, 0]
        q /= np.linalg.norm(q, axis=1)[:, None]
        out["wxyz"] = np.clip(np.rint(q * 128 + 128), 0, 255).astype("u1").repeat(len(bary), axis=0)
        assert np.isfinite(out["xyz"]).all() and out.itemsize == 32 and len(out) == 5760
        data = out.tobytes()
        name = f"{i:07d}.splat"
        with (folder/name).open("xb") as f:
            f.write(data)
        digest.update(data)
        rows.append(f"{i}\t1\t{int(i == 0)}\t0\t0\t0\t0\t{name}\n")
        frames.append(dict(file=name, t_seconds=t, sha256=hashlib.sha256(data).hexdigest(),
                           bounds=[out["xyz"].min(0).tolist(), out["xyz"].max(0).tolist()]))
    with (folder/"timeline.tsv").open("x", newline="") as f:
        f.writelines(rows)
    meta = dict(source=SOURCE, url=URL, sha256=DIGEST, credits=CREDITS, copyright=g["asset"]["copyright"],
                clip="Run", interval_seconds=[times[0], times[-1]], end_exclusive=True,
                frames=frames, records_per_drawing=len(out), raw_bytes=len(frames)*out.nbytes,
                raw_sha256=digest.hexdigest(), numpy=np.__version__, pillow=Image.__version__,
                notes="Skinned surface sample proxy, not a learned 3DGS or visual fidelity test. "
                      "Constant scales, nearest RGBA texel, normal-aligned quaternion, stable topology. "
                      "Double-precision NumPy then float32; content hashes identify this run, "
                      "not a cross-platform floating point reproducibility guarantee.")
    with (folder/"control.json").open("x", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(len(frames), len(out), meta["raw_bytes"], meta["raw_sha256"], len(set(x["sha256"] for x in frames)))
