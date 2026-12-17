"""Tests for face cropping, video frame sampling, and tensor conversion."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.face_extractor import (
    crop_faces_from_image,
    expand_box,
    extract_faces_from_video,
    image_to_tensor_info,
)


def _create_dummy_video(path: Path, num_frames: int = 12, fps: float = 6.0) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (128, 128))
    assert writer.isOpened()
    try:
        for i in range(num_frames):
            frame = np.full((128, 128, 3), (i * 20) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def test_expand_box_stays_within_image() -> None:
    assert expand_box((10, 10, 90, 90), img_width=100, img_height=100, margin=0.25) == (0, 0, 100, 100)
    assert expand_box((100, 100, 200, 200), img_width=400, img_height=400, margin=0.2) == (80, 80, 220, 220)


def test_image_to_tensor_info_shape_and_range() -> None:
    sample = Image.fromarray(np.full((120, 120, 3), 128, dtype=np.uint8))
    info = image_to_tensor_info(sample, target_size=(224, 224))
    assert info["shape"] == (3, 224, 224)
    assert 0.0 <= float(info["min_val"]) <= float(info["max_val"]) <= 1.0


def test_blank_image_returns_no_faces() -> None:
    blank = Image.fromarray(np.full((128, 128, 3), 240, dtype=np.uint8))
    assert crop_faces_from_image(blank) == []


def test_extract_faces_from_video_samples_frames(tmp_path: Path) -> None:
    video_path = tmp_path / "test_clip.mp4"
    out_dir = tmp_path / "outputs"
    _create_dummy_video(video_path, num_frames=12, fps=6.0)

    summary = extract_faces_from_video(str(video_path), max_frames=5, output_dir=str(out_dir))
    assert summary["sampled_frames"] == 5
    assert summary["fps"] == 6.0
    assert len(list((out_dir / "frames").glob("*.jpg"))) == 5
