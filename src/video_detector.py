"""Video frame sampling, primary face cropping, and temporal score aggregation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.detector import DeepfakeDetector
from src.face_extractor import expand_box


def sample_video_frames(video_path: str | Path, num_frames: int = 16) -> list[Image.Image]:
    """Uniformly sample up to `num_frames` RGB frames from a video file."""
    if num_frames <= 0:
        raise ValueError("num_frames must be positive.")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            raise ValueError(f"Video has no frames: {video_path}")

        count = min(num_frames, total_frames)
        indices = {int(i * (total_frames - 1) / max(count - 1, 1)) for i in range(count)}

        frames: list[Image.Image] = []
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx in indices:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(Image.fromarray(rgb))
            idx += 1
        return frames
    finally:
        cap.release()


def crop_primary_face(image: Image.Image, padding: float = 0.2) -> Image.Image:
    """Detect and crop the largest face with padding; fall back to full frame if none found."""
    rgb_image = image.convert("RGB")
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        return rgb_image

    gray = cv2.cvtColor(np.array(rgb_image), cv2.COLOR_RGB2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
    if len(faces) == 0:
        return rgb_image

    x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
    padded = expand_box((int(x), int(y), int(x + w), int(y + h)), rgb_image.width, rgb_image.height, margin=padding)
    return rgb_image.crop(padded)


def _extract_fake_real_scores(scores: dict[str, Any]) -> tuple[float, float]:
    """Read Fake and Real percentages from detector score dictionary regardless of casing."""
    normalized = {str(k).strip().lower(): float(v) for k, v in scores.items()}
    fake_score = normalized.get("fake")
    real_score = normalized.get("real")

    if fake_score is None and real_score is not None:
        fake_score = 100.0 - real_score
    elif real_score is None and fake_score is not None:
        real_score = 100.0 - fake_score
    elif fake_score is None and real_score is None:
        fake_score, real_score = 0.0, 100.0

    return float(fake_score), float(real_score)


class VideoDeepfakeDetector:
    """Runs frame-by-frame face detection and deepfake classification on short videos."""

    def __init__(self, detector: DeepfakeDetector | None = None, num_frames: int = 16) -> None:
        self.detector = detector or DeepfakeDetector()
        self.num_frames = num_frames

    def predict_video(self, video_path: str | Path, num_frames: int | None = None) -> dict[str, Any]:
        """Sample frames, classify each face crop, and average Real/Fake scores across time."""
        n = num_frames or self.num_frames
        frames = sample_video_frames(video_path, num_frames=n)
        if not frames:
            raise ValueError(f"No frames sampled from {video_path}")

        per_frame: list[dict[str, Any]] = []
        fake_scores: list[float] = []
        real_scores: list[float] = []

        for i, frame in enumerate(frames):
            face_img = crop_primary_face(frame)
            pred = self.detector.predict(face_img)
            scores = pred.get("scores", {})
            fake_score, real_score = _extract_fake_real_scores(scores)

            fake_scores.append(fake_score)
            real_scores.append(real_score)
            per_frame.append({"frame": i, "label": pred.get("label"), "scores": scores})

        avg_fake = sum(fake_scores) / len(fake_scores)
        avg_real = sum(real_scores) / len(real_scores)
        label = "Fake" if avg_fake >= avg_real else "Real"
        confidence = round(max(avg_fake, avg_real), 2)

        return {
            "label": label,
            "confidence": confidence,
            "avg_scores": {"Fake": round(avg_fake, 2), "Real": round(avg_real, 2)},
            "frames_analyzed": len(frames),
            "per_frame": per_frame,
        }
