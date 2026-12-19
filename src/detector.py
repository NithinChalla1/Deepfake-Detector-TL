from PIL import Image
from transformers import pipeline

DEFAULT_MODEL = "dima806/deepfake_vs_real_image_detection"


class DeepfakeDetector:
    def __init__(self, model_name=DEFAULT_MODEL):
        self.model_name = model_name
        self.pipe = pipeline("image-classification", model=model_name)

    def predict(self, img):
        if not isinstance(img, Image.Image):
            img = Image.open(img)
        if img.mode != "RGB":
            img = img.convert("RGB")

        preds = self.pipe(img)
        scores = {p["label"].title(): round(float(p["score"]) * 100, 2) for p in preds}
        best = max(preds, key=lambda p: p["score"])

        return {
            "label": best["label"].title(),
            "confidence": round(float(best["score"]) * 100, 2),
            "scores": scores,
        }
