"""Reference masks for the guide benchmark, with local SAM 2.1 Tiny weights."""
from argparse import ArgumentParser
from contextlib import ExitStack
import os
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
from transformers import Sam2VideoInferenceSession, Sam2VideoModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "human"))
import track


@torch.inference_mode()
def masks(source, output, checkpoint, box):
    cv.ocl.setUseOpenCL(False)
    cv.setNumThreads(1)
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    model = Sam2VideoModel.from_pretrained(checkpoint, local_files_only=True, use_safetensors=True).eval()
    output.mkdir(parents=True)
    with ExitStack() as stack:
        frames, _ = track.inputs(source, stack)
        for i, rgba, _, _ in track.readings(frames, None):
            h, w = rgba.shape[:2]
            if not i:
                left, top, right, bottom = box
                if not (0 <= left < right <= w and 0 <= top < bottom <= h):
                    raise ValueError("box outside the first frame")
                session = Sam2VideoInferenceSession(video_height=h, video_width=w, dtype=torch.float32)
                obj = session.obj_id_to_idx(1)
                xy = torch.tensor(box, dtype=torch.float32).reshape(1, 1, 2, 2) * torch.tensor([1024/w, 1024/h])
                session.add_point_inputs(obj, 0, {
                    "point_coords": xy, "point_labels": torch.tensor([[[2, 3]]], dtype=torch.int32),
                })
                session.obj_with_new_inputs = [1]
            rgb = cv.cvtColor(rgba, cv.COLOR_RGBA2RGB)
            x = torch.from_numpy(cv.resize(rgb, (1024, 1024), interpolation=cv.INTER_LINEAR)).float()
            x = (x/255 - torch.tensor([.485, .456, .406])) / torch.tensor([.229, .224, .225])
            result = model(inference_session=session, frame_idx=i, frame=x.permute(2, 0, 1).contiguous())
            session.processed_frames.clear()
            logits = torch.nn.functional.interpolate(result.pred_masks.float(), size=(h, w),
                                                       mode="bilinear", align_corners=False)[0, 0]
            mask = (logits.numpy() > 0).astype(np.uint8) * 255
            if not cv.imwrite(str(output / f"{i:07d}.png"), mask):
                raise OSError(f"cannot write mask {i}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("box", nargs=4, type=int, help="first-frame left top right bottom")
    args = parser.parse_args()
    masks(args.source, args.output, args.checkpoint, args.box)
