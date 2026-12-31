"""Stage only the public SplatReel player and its assets for a static host."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfile


DEMO = Path(__file__).resolve().parents[1]
ROOT = DEMO.parent


def files():
    # Keep the model picker, inference runtimes, input media and local
    # benchmarks out of the public player. No recursive directory copies.
    for name in ("index.html", "mark.svg", "player.css", "render.wgsl", "third-party.txt",
                 "player.mjs", "painter.mjs", "inspect.mjs", "scenes.mjs", "device.mjs",
                 "assets/NOTICE.txt", "assets/Apache-2.0.txt"):
        yield DEMO / name, name
    for scene in ("moon", "koi", "portrait"):
        for extension in ("sreel", "webp", "mp4"):
            name = f"assets/{scene}.{extension}"
            yield DEMO / name, name
    for name in ("reel.mjs", "worker.mjs", "gpu.mjs", "gpu.wgsl", "verify.wgsl",
                 "paint.mjs", "preview.mjs", "pkg/reel_wasm.js", "pkg/reel_wasm_bg.wasm"):
        yield ROOT / "web" / name, "runtime/" + name
    yield ROOT / "LICENSE", "LICENSE.txt"
    yield ROOT / "NOTICE.md", "NOTICE.txt"


def stage(folder):
    sources = list(files())
    for path, _ in sources:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Build the workers with web/build.sh first.")
    folder.mkdir(parents=True, exist_ok=False)
    for source, name in sources:
        path = folder / name.replace(".mjs", ".js")
        path.parent.mkdir(parents=True, exist_ok=True)
        if source.suffix in (".mjs", ".html"):
            # GitHub Pages serves .js with a module-compatible MIME type.
            code = source.read_text(encoding="utf8")
            code = code.replace("../web/", "./runtime/").replace(".mjs", ".js")
            path.write_text(code, encoding="utf8")
        else:
            copyfile(source, path)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="New directory to create")
    stage(parser.parse_args().folder)
