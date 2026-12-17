# Deepfake Detector (Week 1)

This repo has my Week 1 work for the Deepfake Detector project. Before plugging in a pretrained model next week, I set up the Python environment and wrote the preprocessing script to sample frames from a video, detect and crop faces, and convert crops into PyTorch tensors.

## What is included

- `requirements.txt` - packages for OpenCV, Pillow, NumPy, PyTorch, Torchvision, HuggingFace `transformers`, and `pytest`.
- `src/face_extractor.py` - detects faces using MediaPipe (if available) or OpenCV Haar Cascades (`haarcascade_frontalface_default.xml`), adds a 20% margin around the face box so the forehead and jawline are not cut off, samples frames evenly from a video, and converts crops into `(3, 224, 224)` PyTorch tensors (`image_to_tensor_info`).
- `extract_faces.py` - CLI script that runs the pipeline on an image or video, saves the frames/crops into `outputs/`, and prints the tensor shapes.
- `tests/test_face_extractor.py` - unit tests for bounding-box padding, tensor conversion, and video frame sampling.

## Libraries used

- `opencv-python-headless`: video reading, frame sampling, and Haar Cascade face detection
- `pillow`: loading, cropping, and saving images
- `numpy`: array handling and frame index calculation
- `torch` and `torchvision`: converting face crops into normalized `(C, H, W)` tensors
- `transformers`: installed for loading HuggingFace models in Week 2
- `pytest`: running tests

## How to run

Set up a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Extract faces from a single image:

```bash
python extract_faces.py path/to/image.jpg --output-dir outputs
```

Sample frames and crop faces from a short video:

```bash
python extract_faces.py path/to/video.mp4 --max-frames 10 --output-dir outputs
```

Run tests:

```bash
pytest -v
```
