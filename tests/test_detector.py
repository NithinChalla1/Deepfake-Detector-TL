from unittest.mock import patch
from PIL import Image
from src.detector import DeepfakeDetector

def test_fake_image_prediction():
    expected_result = [
        {"label": "Fake", "score": 0.82},
        {"label": "Real", "score": 0.18}
    ]
    with patch("src.detector.pipeline") as mock_model:
        mock_model.return_value = lambda image: expected_result
        detector = DeepfakeDetector(model_name="dummy-model")
        test_image = Image.new("RGB", (64, 64), color="white")
        prediction = detector.predict(test_image)
        
    assert prediction["label"] == "Fake"
    assert prediction["confidence"] == 82.0
    assert prediction["scores"] == {
        "Fake": 82.0,
        "Real": 18.0
    }