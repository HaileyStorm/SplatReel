"""Extract the frozen Tears of Steel windows for human/track.py. No model or codec required."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2


def extract(source, output):
    spec = json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf8"))
    if hashlib.sha256(source.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError("source differs from people.json")
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "protocol_whitelist;file"
    cap = cv2.VideoCapture(str(source.resolve()), cv2.CAP_FFMPEG,
                           [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE])
    try:
        if not cap.isOpened() or cap.get(cv2.CAP_PROP_FPS) != spec["fps"]:
            raise ValueError("cannot decode the pinned frame rate")
        output.mkdir(parents=True)
        index = 0
        for clip in spec["clips"]:
            folder = output / clip["id"]
            folder.mkdir()
            # Decode in presentation order, never seek approximately to a keyframe.
            while index < clip["first_frame"]:
                if not cap.grab():
                    raise ValueError(f"short source at frame {index}")
                index += 1
            digest = hashlib.sha256()
            for i in range(clip["frames"]):
                ok, bgr = cap.read()
                if (not ok or index != clip["first_frame"] + i
                        or list(bgr.shape[1::-1]) != spec["size"]):
                    raise ValueError(f"unexpected frame at {index}")
                digest.update(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA))
                if not cv2.imwrite(str(folder / f"{i:07d}.png"), bgr):
                    raise OSError(f"failed to write frame {index}")
                index += 1
            if digest.hexdigest() != clip["rgba_sha256"]:
                raise ValueError(f"decoded colors differ for {folder}. Check the OpenCV build.")
            print(folder, clip["frames"], "frames verified")
    finally:
        cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="local MP4 from people.json")
    parser.add_argument("output", type=Path, help="fresh directory for both PNG sequences")
    args = parser.parse_args()
    extract(args.source, args.output)
