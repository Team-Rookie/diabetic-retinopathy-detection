from typing import Optional, Any, Dict

from core.utils import standard_response
from core.logging import setup_logging
from core.exceptions import handle_exception

from app.services.preprocessing import prepare_image_for_inference
from app.services.prediction import predict_from_tensor

from .model.model_inference import InferenceRequest

logger = setup_logging(name="core.inference_pipeline", level="INFO")


def run_inference_pipeline(payload: Dict[str, Any]) -> Dict[str, Any]:

    try:
        logger.info("Received inference pipeline request")

        request: Optional[InferenceRequest] = InferenceRequest.from_json(payload)

        if request is None:
            logger.warning("Invalid inference request payload")
            return standard_response(
                False, error="Invalid input payload", status_code=400
            )

        logger.info(f"Processing model: {request.model_name}")

        preprocess_payload = {"image": request.image, "model_name": request.model_name}

        preprocess_response = prepare_image_for_inference(preprocess_payload)

        if not preprocess_response.get("success"):
            logger.warning("Preprocessing failed")
            return standard_response(
                False,
                error=preprocess_response.get("error", "Preprocessing failed"),
                status_code=preprocess_response.get("status_code", 500),
            )

        preprocess_data = preprocess_response.get("data", {})

        tensor = preprocess_data.get("tensor")
        profile = preprocess_data.get("profile")

        if tensor is None:
            logger.error("Tensor missing after preprocessing")
            return standard_response(
                False, error="Preprocessing output invalid", status_code=500
            )

        logger.info(f"Preprocessing completed using profile: {profile}")

        prediction_payload = {
            "tensor": tensor,
            "model": request.model_name,
            "profile": profile,
        }

        prediction_response = predict_from_tensor(prediction_payload)

        if not prediction_response.get("success"):
            logger.warning("Prediction failed")
            return standard_response(
                False,
                error=prediction_response.get("error", "Prediction failed"),
                status_code=prediction_response.get("status_code", 500),
            )

        prediction_data = prediction_response.get("data", {})

        logger.info("Inference pipeline completed successfully")

        return standard_response(
            True,
            data={
                "model": request.model_name,
                "profile": profile,
                "prediction": prediction_data,
            },
            status_code=200,
        )

    except Exception as exc:
        return handle_exception(logger, exc, context="run_inference_pipeline")
