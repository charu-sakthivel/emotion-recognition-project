"""Extract speaker-masked scene frames and MiDaS depth maps.

The pickle output is a mapping from video basename to dictionaries containing
``context_frames`` (T, H, W, 3) and ``depth_maps`` (T, H, W) arrays.
"""

import argparse
import os
import pickle
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def process_dataset(dataset_path, output_pkl, image_size=64):
    import torch
    from torchvision import transforms
    from torchvision.models.segmentation import deeplabv3_resnet101

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    deeplab = deeplabv3_resnet101(weights="DEFAULT").eval().to(device)
    midas = torch.hub.load("intel-isl/MiDaS", "DPT_Large").eval().to(device)
    midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
    midas_transform = midas_transforms.dpt_transform
    segmentation_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    video_features = {}
    for root, _, files in os.walk(dataset_path):
        for filename in sorted(files):
            if Path(filename).suffix.lower() not in {".mp4", ".avi", ".mov"}:
                continue
            video_path = os.path.join(root, filename)
            video_name = Path(filename).stem
            cap = cv2.VideoCapture(video_path)
            context_frames, depth_maps = [], []
            try:
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil_image = Image.fromarray(frame_rgb)
                    with torch.no_grad():
                        segmentation = deeplab(
                            segmentation_transform(pil_image).unsqueeze(0).to(device)
                        )["out"][0].argmax(0).cpu().numpy()
                        depth = midas(midas_transform(frame_rgb).to(device))
                        depth = torch.nn.functional.interpolate(
                            depth.unsqueeze(1),
                            size=frame_rgb.shape[:2],
                            mode="bicubic",
                            align_corners=False,
                        )[0, 0].cpu().numpy()

                    # DeepLab's VOC label 15 is person; remove people to retain
                    # the situational scene without erasing other foreground.
                    scene = frame_rgb.copy()
                    scene[segmentation == 15] = 0
                    scene = cv2.resize(scene, (image_size, image_size),
                                       interpolation=cv2.INTER_AREA)
                    depth = cv2.resize(depth, (image_size, image_size),
                                       interpolation=cv2.INTER_AREA)
                    depth = np.nan_to_num(depth, copy=False).astype(np.float32)
                    depth_min, depth_max = float(depth.min()), float(depth.max())
                    if depth_max > depth_min:
                        depth = (depth - depth_min) / (depth_max - depth_min)
                    context_frames.append(scene.astype(np.uint8))
                    depth_maps.append(depth)
            finally:
                cap.release()

            if context_frames:
                video_features[video_name] = {
                    "context_frames": np.stack(context_frames),
                    "depth_maps": np.stack(depth_maps),
                }

    output_path = Path(output_pkl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as output_file:
        pickle.dump(video_features, output_file)
    print(f"Saved context features for {len(video_features)} videos to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_path", help="Directory containing source videos")
    parser.add_argument("output_pkl", help="Destination context-feature pickle")
    parser.add_argument("--image-size", type=int, default=64)
    cli_args = parser.parse_args()
    process_dataset(cli_args.dataset_path, cli_args.output_pkl, cli_args.image_size)
