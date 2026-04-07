import time
import torch
from typing import Dict, Any

from app.services.model.model_prediction import PredictionRequest, PredictionResult
from core.utils import standard_response
from core.logging import setup_logging
from core.exceptions import handle_exception
from app.core.model_registry import get_model, DEVICE

logger = setup_logging(name="prediction_service", level="INFO")

CLASS_LABELS = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]


def predict_from_tensor(data: Dict[str, Any]) -> Dict[str, Any]:
    try:
        parsed = PredictionRequest.from_json(data)
        if parsed is None:
            logger.warning("Invalid input data for prediction")
            return standard_response(False, error="Invalid input", status_code=400)

        tensor = parsed.tensor
        model_name = parsed.model

        model = get_model(model_name)
        if model is None:
            logger.error(f"Model not found: {model_name}")
            return standard_response(False, error="Model not loaded", status_code=500)

        tensor = tensor.to(DEVICE)

        start_time = time.time()

        with torch.no_grad():
            outputs = model(tensor)
            probs = torch.softmax(outputs, dim=1)

            confidence, predicted_class = torch.max(probs, dim=1)

        inference_time_ms = (time.time() - start_time) * 1000

        predicted_class_int = int(predicted_class.item())
        confidence_float = float(confidence.item())
        probabilities_list = probs.squeeze().tolist()

        topk_probs, topk_indices = torch.topk(probs, k=3)

        top_k = [
            {"class": int(idx), "confidence": float(prob)}
            for prob, idx in zip(topk_probs.squeeze(), topk_indices.squeeze())
        ]

        warning = None
        if confidence_float < 0.6:
            warning = "Low confidence prediction"

        result = PredictionResult(
            predicted_class=predicted_class_int,
            confidence=confidence_float,
            probabilities=probabilities_list,
            class_label=CLASS_LABELS[predicted_class_int],
            inference_time_ms=inference_time_ms,
            model_used=model_name,
            top_k=top_k,
            warning=warning,
        )

        logger.info(f"Prediction successful using model: {model_name}")

        return standard_response(True, data=result.__dict__, status_code=200)

    except Exception as exc:
        return handle_exception(logger, exc, context="prediction_service")
