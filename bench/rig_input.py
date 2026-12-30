"""One oriented surface sample per unique bind position, in source order."""
import hashlib
import io
import json
import struct

import numpy as np
from PIL import Image, __version__ as pillow_version


def local(n):
    if "matrix" in n:
        return np.array(n["matrix"]).reshape(4, 4).T
    q = np.array(n.get("rotation", [0, 0, 0, 1]))
    x, y, z, w = q / np.linalg.norm(q)
    rot = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                    [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                    [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    mat = np.eye(4)
    mat[:3, :3] = rot * n.get("scale", [1, 1, 1])
    mat[:3, 3] = n.get("translation", [0, 0, 0])
    return mat


def interpolate(clock, keys, path, t):
    i = np.clip(clock.searchsorted(t, side="right"), 1, len(clock)-1)
    u = np.clip((t-clock[i-1]) / (clock[i]-clock[i-1]), 0, 1)
    a, b = keys[i-1], keys[i]
    if path != "rotation":
        return (1-u)*a + u*b
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    if a @ b < 0:
        b = -b
    theta = np.arccos(np.clip(a @ b, 0, 1))
    if theta < 1e-7:
        return (1-u)*a + u*b
    return (np.sin((1-u)*theta)*a + np.sin(u*theta)*b) / np.sin(theta)


def prepare(m, blob, folder):
    end = 20 + struct.unpack_from("<I", blob, 12)[0]
    g = json.loads(blob[20:end])
    binary = memoryview(blob)[end+8:]

    def view(i):
        v = g["bufferViews"][i]
        start = v.get("byteOffset", 0)
        return binary[start:start+v["byteLength"]]

    def array(i):
        a = g["accessors"][i]
        k = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
        dt = np.dtype({5123: "<u2", 5126: "<f4"}[a["componentType"]])
        v = g["bufferViews"][a["bufferView"]]
        data = np.ndarray((a["count"], k), dt, view(a["bufferView"]), a.get("byteOffset", 0),
                          strides=(v.get("byteStride", k*dt.itemsize), dt.itemsize))
        return data.astype(np.float64 if dt.kind == "f" else np.int32)

    animation = g["animations"][m["animation"]]
    assert animation.get("name") == m["clip"]
    tracks = []
    for channel in animation["channels"]:
        s = animation["samplers"][channel["sampler"]]
        target = channel["target"]
        assert s.get("interpolation", "LINEAR") == "LINEAR"
        tracks.append((target["node"], target["path"], array(s["input"]).ravel(), array(s["output"])))
    skin, = g["skins"]
    ibm = array(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)

    def palette(t):
        nodes = [dict(n) for n in g["nodes"]]
        for idx, path, clock, keys in tracks:
            nodes[idx][path] = interpolate(clock, keys, path, t)
        world = np.full((len(nodes), 4, 4), np.nan)

        def visit(idx, parent):
            world[idx] = parent @ local(nodes[idx])
            for j in nodes[idx].get("children", []):
                visit(j, world[idx])

        for root in g["scenes"][g["scene"]]["nodes"]:
            visit(root, np.eye(4))
        # World-space skinning: joint-world * inverse-bind already includes
        # the mesh's bind transform. Do not apply the mesh node again.
        return world[skin["joints"]] @ ibm

    mesh, = g["meshes"]
    parts, faces, offset = [], [], 0
    for p in mesh["primitives"]:
        a = p["attributes"]
        pos = array(a["POSITION"])
        mat = g["materials"][p["material"]]["pbrMetallicRoughness"]
        if "baseColorTexture" in mat:
            tex = g["textures"][mat["baseColorTexture"]["index"]]
            image = Image.open(io.BytesIO(view(g["images"][tex["source"]]["bufferView"]))).convert("RGBA")
            x, y = np.floor((array(a["TEXCOORD_0"]) % 1)*image.size).astype(int).T
            rgba = np.asarray(image)[y, x]
        else:
            color = array(a["COLOR_0"]) if "COLOR_0" in a else np.ones((len(pos), 4))
            linear = np.clip(color * mat["baseColorFactor"], 0, 1)
            rgb = linear[:, :3]
            linear[:, :3] = np.where(rgb <= 0.0031308, 12.92*rgb, 1.055*rgb**(1/2.4)-0.055)
            rgba = np.rint(255*linear).astype("u1")
        faces.append(array(p["indices"]).reshape(-1, 3) + offset)
        parts.append((pos, array(a["NORMAL"]), array(a["JOINTS_0"]), array(a["WEIGHTS_0"]), rgba))
        offset += len(pos)
    pos, normal, joints, weights, rgba = [np.concatenate(c) for c in zip(*parts)]
    # Collapse UV, normal and material seams; preserve first occurrence.
    # These two models have identical joint/weight tuples at coincident positions.
    _, first, inverse = np.unique(pos, axis=0, return_index=True, return_inverse=True)
    order = first.argsort()
    remap = order.argsort()[inverse.ravel()]
    keep = first[order]
    assert len(keep) == m["vertices"]
    assert np.array_equal(joints[keep][remap], joints) and np.array_equal(weights[keep][remap], weights)
    pos, normal, joints, weights, rgba = [a[keep] for a in (pos, normal, joints, weights, rgba)]
    weights /= weights.sum(axis=1, keepdims=True)
    faces = remap[np.concatenate(faces)]
    xyzw = np.column_stack((pos, np.ones(len(pos))))
    out = np.empty(len(pos), dtype=[("xyz", "<f4", 3), ("scale", "<f4", 3),
                                    ("rgba", "u1", 4), ("wxyz", "u1", 4)])
    out["rgba"] = rgba
    folder.mkdir()
    frames, rows, digest = [], [], hashlib.sha256()
    for i in range(m["frames"]):
        t = (i+m["first_tick"])*m["fps"][1]/m["fps"][0]
        transform = np.einsum("vj,vjkl->vkl", weights, palette(t)[joints, :3])
        xyz = np.einsum("vij,vj->vi", transform, xyzw)
        out["xyz"] = xyz
        # Give each triangle corner one third of its deformed surface area.
        a, b, c = xyz[faces].transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(b-a, c-a), axis=1)/6
        radius = np.sqrt(np.bincount(faces.ravel(), weights=area.repeat(3), minlength=len(pos))/np.pi)
        out["scale"] = radius[:, None] * [1.0, 1.0, 0.2]
        n = np.linalg.solve(transform[:, :, :3].transpose(0, 2, 1), normal[:, :, None])[:, :, 0]
        x, y, z = (n / np.linalg.norm(n, axis=1)[:, None]).T
        q = np.column_stack((1+z, -y, x, np.zeros_like(x)))
        q[np.linalg.norm(q, axis=1) < 1e-10] = [0, 1, 0, 0]
        q /= np.linalg.norm(q, axis=1)[:, None]
        out["wxyz"] = np.clip(np.rint(128*q+128), 0, 255).astype("u1")
        assert np.isfinite(q).all() and np.isfinite(out["xyz"]).all() and out.itemsize == 32
        assert np.isfinite(out["scale"]).all() and (out["scale"] > 0).all()
        data = out.tobytes()
        name = f"{i:07d}.splat"
        with (folder/name).open("xb") as f:
            f.write(data)
        digest.update(data)
        rows.append(f"{i}\t1\t{int(i == 0)}\t0\t0\t0\t0\t{name}\n")
        frames.append(dict(file=name, t_seconds=t, sha256=hashlib.sha256(data).hexdigest()))
    assert len(set(f["sha256"] for f in frames)) == len(frames)
    with (folder/"timeline.tsv").open("x", newline="") as f:
        f.writelines(rows)
    meta = dict(source=m, records_per_drawing=len(pos), raw_bytes=len(frames)*out.nbytes,
                raw_sha256=digest.hexdigest(), frames=frames, numpy=np.__version__, pillow=pillow_version,
                notes="Stable vertex order; deformed area radii, first seam normal and color. "
                      "Hashes record this run, not a guarantee of identical floating point across systems.")
    with (folder/"control.json").open("x", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(m["id"], len(frames), len(pos), meta["raw_bytes"], meta["raw_sha256"])
