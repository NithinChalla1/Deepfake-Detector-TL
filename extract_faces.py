"""CLI script for video frame sampling, face cropping, and tensor inspection."""

import argparse
from pathlib import Path

from PIL import Image

from src.face_extractor import (
    crop_faces_from_image,
    extract_faces_from_video,
    image_to_tensor_info,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract video frames, crop faces, and inspect PyTorch tensor shapes."
    )
    parser.add_argument("input_path", help="Path to an image or video file")
    parser.add_argument("--max-frames", type=int, default=10, help="Max frames to sample from a video")
    parser.add_argument("--margin", type=float, default=0.2, help="Extra padding around detected face")
    parser.add_argument("--output-dir", default="outputs", help="Folder to save cropped faces")
    args = parser.parse_args()

    path = Path(args.input_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    if path.suffix.lower() in IMAGE_EXTS:
        img = Image.open(path).convert("RGB")
        faces = crop_faces_from_image(img, margin=args.margin)
        out_dir = Path(args.output_dir) / "faces"
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"Image: {path.name} | Size: {img.size} | Faces detected: {len(faces)}")
        for i, (bbox, crop) in enumerate(faces, start=1):
            save_path = out_dir / f"{path.stem}_face_{i}.jpg"
            crop.save(save_path)
            t_info = image_to_tensor_info(crop)
            print(
                f"  Face {i}: box={bbox}, saved={save_path}, "
                f"tensor_shape={t_info['shape']} ({t_info['dtype']})"
            )
    else:
        summary = extract_faces_from_video(
            str(path),
            max_frames=args.max_frames,
            margin=args.margin,
            output_dir=args.output_dir,
        )
        print(
            f"Video: {path.name} | FPS: {summary['fps']} | "
            f"Sampled frames: {summary['sampled_frames']} | "
            f"Total faces cropped: {summary['total_faces_cropped']}"
        )
        for rec in summary["frames"]:
            print(
                f"  frame={rec['frame_index']:04d} (t={rec['timestamp_sec']}s) "
                f"-> faces={rec['faces_found']}, tensor={rec['tensor_info']}"
            )


if __name__ == "__main__":
    main()
