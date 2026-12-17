"""Simple face cropping, video frame sampling, and image-to-tensor utilities."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from torchvision import transforms


_TO_TENSOR = transforms.ToTensor()


def expand_box(
    box: Tuple[int, int, int, int],
    img_width: int,
    img_height: int,
    margin: float = 0.2,
) -> Tuple[int, int, int, int]:
    """Add a small margin around a face box so forehead and jawline are not cut off."""
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    pad_x = int(w * margin)
    pad_y = int(h * margin)

    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(img_width, x2 + pad_x),
        min(img_height, y2 + pad_y),
    )


def _detect_boxes_mediapipe(rgb_array: np.ndarray, min_confidence: float = 0.5) -> Optional[List[Tuple[int, int, int, int]]]:
    """Try MediaPipe Face Detection if installed; return None if unavailable."""
    try:
        import mediapipe as mp  # type: ignore

        if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "face_detection"):
            return None

        h, w = rgb_array.shape[:2]
        boxes: List[Tuple[int, int, int, int]] = []
        with mp.solutions.face_detection.FaceDetection(
            model_selection=1,
            min_detection_confidence=min_confidence,
        ) as detector:
            result = detector.process(rgb_array)
            if not result or not result.detections:
                return boxes
            for det in result.detections:
                rel = det.location_data.relative_bounding_box
                x1 = max(0, int(rel.xmin * w))
                y1 = max(0, int(rel.ymin * h))
                x2 = min(w, int((rel.xmin + rel.width) * w))
                y2 = min(h, int((rel.ymin + rel.height) * h))
                if x2 > x1 and y2 > y1:
                    boxes.append((x1, y1, x2, y2))
        return boxes
    except Exception:
        return None


def _detect_boxes_opencv(rgb_array: np.ndarray, min_size: int = 40) -> List[Tuple[int, int, int, int]]:
    """Detect faces using OpenCV's built-in Haar Cascade classifier."""
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        raise RuntimeError("Could not load OpenCV Haar cascade file.")

    gray = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)
    rects = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(min_size, min_size),
    )

    boxes: List[Tuple[int, int, int, int]] = []
    for (x, y, w, h) in rects:
        boxes.append((int(x), int(y), int(x + w), int(y + h)))
    return boxes


def crop_faces_from_image(
    image: Image.Image,
    margin: float = 0.2,
    min_size: int = 40,
) -> List[Tuple[Tuple[int, int, int, int], Image.Image]]:
    """Detect faces in a PIL image and return a list of (bbox, cropped_face)."""
    rgb_image = image.convert("RGB")
    rgb_array = np.array(rgb_image)
    height, width = rgb_array.shape[:2]

    boxes = _detect_boxes_mediapipe(rgb_array)
    if boxes is None:
        boxes = _detect_boxes_opencv(rgb_array, min_size=min_size)

    # Sort largest face first
    boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)

    crops: List[Tuple[Tuple[int, int, int, int], Image.Image]] = []
    for box in boxes:
        padded = expand_box(box, width, height, margin=margin)
        crops.append((padded, rgb_image.crop(padded)))
    return crops


def image_to_tensor_info(image: Image.Image, target_size: Tuple[int, int] = (224, 224)) -> Dict[str, object]:
    """Convert an RGB image to a normalized PyTorch tensor (C, H, W) and return its stats."""
    resized = image.convert("RGB").resize(target_size)
    tensor = _TO_TENSOR(resized)
    return {
        "shape": tuple(tensor.shape),
        "dtype": str(tensor.dtype),
        "min_val": round(float(tensor.min()), 4),
        "max_val": round(float(tensor.max()), 4),
    }


def extract_faces_from_video(
    video_path: str,
    max_frames: int = 10,
    margin: float = 0.2,
    output_dir: Optional[str] = None,
) -> Dict[str, object]:
    """Sample up to `max_frames` frames from a video and crop any detected faces."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path}")

    out_path = Path(output_dir) if output_dir else None
    if out_path:
        (out_path / "frames").mkdir(parents=True, exist_ok=True)
        (out_path / "faces").mkdir(parents=True, exist_ok=True)

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 0:
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        if total_frames > 0:
            count = min(max_frames, total_frames)
            indices = np.linspace(0, total_frames - 1, num=count, dtype=int).tolist()
            # Avoid duplicate indices on short clips
            indices = list(dict.fromkeys(indices))
        else:
            indices = list(range(max_frames))

        saved_frames = 0
        saved_faces = 0
        frame_records: List[Dict[str, object]] = []

        for idx in indices:
            if total_frames > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr_frame = cap.read()
            if not ok:
                continue

            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            pil_frame = Image.fromarray(rgb_frame)
            saved_frames += 1

            if out_path:
                pil_frame.save(out_path / "frames" / f"frame_{idx:04d}.jpg")

            faces = crop_faces_from_image(pil_frame, margin=margin)
            tensor_info = None
            if faces:
                _, first_crop = faces[0]
                tensor_info = image_to_tensor_info(first_crop)
                if out_path:
                    for face_num, (_, face_crop) in enumerate(faces, start=1):
                        face_crop.save(out_path / "faces" / f"frame_{idx:04d}_face_{face_num}.jpg")
                saved_faces += len(faces)

            frame_records.append(
                {
                    "frame_index": int(idx),
                    "timestamp_sec": round(float(idx) / fps, 2),
                    "faces_found": len(faces),
                    "tensor_info": tensor_info,
                }
            )

        return {
            "video": str(video_path),
            "fps": round(fps, 2),
            "total_frames": total_frames,
            "sampled_frames": saved_frames,
            "total_faces_cropped": saved_faces,
            "frames": frame_records,
        }
    finally:
        cap.release()
