from fastapi import APIRouter, UploadFile, File, Form
from fastapi.responses import JSONResponse
from typing import Literal

from core.utils import standard_response
from core.logging import setup_logging
from core.exceptions import handle_exception

from app.services.inference import run_inference_pipeline

from schema.pydantic_inference import StandardResponseModel

logger = setup_logging(name="core.inference_endpoint", level="INFO")

router = APIRouter(prefix="/predict", tags=["Prediction"])


@router.post(
    "",
    response_model=StandardResponseModel,
    operation_id="runInferencePrediction",
    summary="Run inference on uploaded image",
    description="""
    Accepts a `.jpg` image and model name, performs preprocessing + inference pipeline,
    and returns prediction results.
    """,
)
async def predict_endpoint(
    file: UploadFile = File(..., description="Input image file (.jpg only)"),
    model_name: Literal[
        "custom_cnn_v1",
        "custom_cnn_v2",
        "custom_cnn_v3",
        "resnet50_transfer",
        "efficientnet_b0_transfer",
        "efficientnet_b4_advanced",
    ] = Form(..., description="Model identifier for inference"),
):
    try:
        logger.info("Received /predict request")

        if not file.filename.lower().endswith(".jpg"):
            logger.warning("Invalid file type uploaded")
            result = standard_response(
                False,
                error="Only .jpg files are supported",
                status_code=400,
            )
            return JSONResponse(content=result, status_code=result["status_code"])

        try:
            image_bytes = await file.read()
            if not image_bytes:
                raise ValueError("Empty file received")
        except Exception:
            logger.error("Failed to read uploaded file")
            result = standard_response(
                False,
                error="Failed to read uploaded file",
                status_code=400,
            )
            return JSONResponse(content=result, status_code=result["status_code"])

        payload = {
            "image": image_bytes,
            "model_name": model_name,
        }

        result = run_inference_pipeline(payload)

        return JSONResponse(
            content=result,
            status_code=result.get("status_code", 200),
        )

    except Exception as exc:
        return handle_exception(
            logger,
            exc,
            context="predict_endpoint",
        )
