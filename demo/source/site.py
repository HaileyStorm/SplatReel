"""Stage an allowlist of public player and optional in-browser fitter files."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from shutil import copyfile


DEMO = Path(__file__).resolve().parents[1]
ROOT = DEMO.parent
WEB = ROOT / "web"
GALLERY = "https://haileystorm.github.io/splatreel/"


def files(fitter):
    for name in ("index.html", "mark.svg", "player.css", "render.wgsl", "third-party.txt",
                 "player.mjs", "painter.mjs", "inspect.mjs", "scenes.mjs", "device.mjs",
                 "assets/NOTICE.txt", "assets/Apache-2.0.txt", "assets/portrait-source.mp4"):
        yield DEMO / name, name
    for scene in ("moon", "koi", "portrait"):
        for extension in ("sreel", "webp", "mp4"):
            name = f"assets/{scene}.{extension}"
            yield DEMO / name, name
    for name in ("reel.mjs", "worker.mjs", "gpu.mjs", "gpu.wgsl", "verify.wgsl",
                 "paint.mjs", "preview.mjs", "pkg/reel_wasm.js", "pkg/reel_wasm_bg.wasm"):
        yield WEB / name, "runtime/" + name
    yield ROOT / "LICENSE", "LICENSE.txt"
    yield ROOT / "NOTICE.md", "NOTICE.txt"
    if not fitter:
        return
    yield WEB / "human.html", "fit/index.html"
    yield WEB / "human.css", "fit/human.css"
    for module in ("human", "human-worker", "model-files", "gnm", "gnm-head", "refit",
                   "maps", "vision", "scene", "box", "study"):
        yield WEB / (module + ".mjs"), "runtime/" + module + ".mjs"
    # No model weights, stored selections or local input media. Only these
    # verified ORT files are staged, including both upstream notice files.
    for line in (DEMO / "source/ort.sha256").read_text().splitlines():
        digest, name = line.split()
        src = WEB / "ort" / name
        if not src.is_file() or sha256(src.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Missing or unexpected {src}. See docs/web.md for the pinned runtime.")
        yield src, "runtime/ort/" + name


def stage(folder, fitter=False):
    sources = list(files(fitter))
    for path, _ in sources:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Build the workers with web/build.sh first.")
    folder.mkdir(parents=True, exist_ok=False)
    for source, name in sources:
        path = folder / name.replace(".mjs", ".js")
        path.parent.mkdir(parents=True, exist_ok=True)
        if source.suffix in (".mjs", ".html") and source.parent != WEB / "ort":
            # GitHub Pages serves .js with a module-compatible MIME type.
            code = source.read_text(encoding="utf8")
            if name == "index.html":
                code = code.replace("../web/human.html", "./fit/" if fitter else GALLERY + "fit/")
            code = code.replace("../web/", "./runtime/").replace(".mjs", ".js")
            if name == "fit/index.html":
                code = code.replace("./human.js", "../runtime/human.js").replace("../demo/", "../")
            path.write_text(code, encoding="utf8")
        else:
            copyfile(source, path)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="New directory to create")
    parser.add_argument("--fitter", action="store_true", help="also stage the on-device fitter and ONNX Runtime")
    args = parser.parse_args()
    stage(args.folder, args.fitter)
