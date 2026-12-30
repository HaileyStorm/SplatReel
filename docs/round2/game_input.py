"""Read frozen game sprite sheets. No media is generated or downloaded."""
import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image


def frames(folder: Path, entry: dict) -> tuple[list[np.ndarray], set[int]]:
    """Read the explicit zero-based, row-major cells for each action."""
    blob = (folder / entry["file"]).read_bytes()
    if hashlib.sha256(blob).hexdigest() != entry["sha256"]:
        raise ValueError(f"Wrong source bytes for {entry['id']}")
    w, h = entry["cell"]
    scale = entry.get("scale", 1)
    out, cuts = [], set()
    for clip in entry["clips"]:
        if "member" in clip:
            with ZipFile(BytesIO(blob)) as z:
                png = z.read(clip["member"])
        else:
            png = blob
        with Image.open(BytesIO(png)) as image:
            sheet = np.asarray(image.convert("RGBA"), dtype=np.uint8)
        rows, cols = sheet.shape[0] // h, sheet.shape[1] // w
        if sheet.shape[:2] != (rows * h, cols * w):
            raise ValueError("Partial sprite cell")
        cuts.add(len(out))
        for i in clip["cells"]:
            if not 0 <= i < rows * cols:
                raise ValueError("Invalid sprite index")
            row, col = divmod(i, cols)
            frame = sheet[row*h:(row+1)*h, col*w:(col+1)*w]
            if scale > 1:
                frame = frame.repeat(scale, axis=0).repeat(scale, axis=1)
            out.append(frame.copy())
    return out, cuts
