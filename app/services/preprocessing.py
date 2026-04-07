from typing import Optional, Any, Dict
from io import BytesIO

import numpy as np
from PIL import Image
import cv2
from torchvision import transforms

from app.services.model.model_preprocessing import PreprocessingRequest

from core.utils import standard_response
from core.logging import setup_logging
from core.exceptions import handle_exception


logger = setup_logging(name="core.preprocessing_service", level="INFO")


def crop_black(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    coords = cv2.findNonZero(gray)

    if coords is None:
        return image  # fallback

    x, y, w, h = cv2.boundingRect(coords)
    return image[y : y + h, x : x + w]


def apply_clahe(image: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)

    merged = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


MODEL_PROFILE_MAP = {
    "custom_cnn_v3": "medical_enhanced",
    "efficientnet_b4_advanced": "high_res",
    "resnet50_transfer": "standard",
    "efficientnet_b0_transfer": "standard",
    "custom_cnn_v1": "standard",
    "custom_cnn_v2": "standard",
}

STANDARD_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

HIGH_RES_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((380, 380)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def prepare_image_for_inference(payload: Dict[str, Any]) -> Dict[str, Any]:

    try:
        logger.info("Received preprocessing request")

        request: Optional[PreprocessingRequest] = PreprocessingRequest.from_json(
            payload
        )

        if request is None:
            logger.warning("Invalid preprocessing request payload")
            return standard_response(
                False, error="Invalid input payload", status_code=400
            )

        model_name = request.model_name
        image_input = request.image

        profile = MODEL_PROFILE_MAP.get(model_name)

        if profile is None:
            logger.warning(f"Unsupported model: {model_name}")
            return standard_response(
                False, error=f"Unsupported model: {model_name}", status_code=400
            )

        logger.info(f"Using preprocessing profile: {profile}")

        if isinstance(image_input, Image.Image):
            pil_image = image_input.convert("RGB")

        elif isinstance(image_input, np.ndarray):
            pil_image = Image.fromarray(image_input).convert("RGB")

        elif isinstance(image_input, (bytes, bytearray, memoryview)):
            try:
                pil_image = Image.open(BytesIO(bytes(image_input))).convert("RGB")
            except Exception:
                logger.warning("Failed to decode image bytes")
                return standard_response(
                    False, error="Invalid image format", status_code=400
                )

        else:
            try:
                pil_image = Image.open(image_input).convert("RGB")
            except Exception:
                logger.warning("Failed to decode image input")
                return standard_response(
                    False, error="Invalid image format", status_code=400
                )

        if profile == "standard":
            tensor = STANDARD_TRANSFORM(pil_image)

        elif profile == "high_res":
            tensor = HIGH_RES_TRANSFORM(pil_image)

        elif profile == "medical_enhanced":
            try:
                image_np = np.array(pil_image)

                image_np = crop_black(image_np)
                image_np = apply_clahe(image_np)

                pil_image = Image.fromarray(image_np)

                tensor = STANDARD_TRANSFORM(pil_image)

            except Exception as e:
                logger.exception("Medical preprocessing failed")
                return standard_response(
                    False, error="Medical preprocessing failed", status_code=500
                )

        else:
            logger.warning(f"Unhandled profile: {profile}")
            return standard_response(
                False, error="Invalid preprocessing profile", status_code=500
            )

        tensor = tensor.unsqueeze(0)  # [1, 3, H, W]

        logger.info("Preprocessing successful")

        return standard_response(
            True,
            data={
                "tensor": tensor,
                "shape": list(tensor.shape),
                "model": model_name,
                "profile": profile,
            },
            status_code=200,
        )

    except Exception as exc:
        return handle_exception(logger, exc, context="prepare_image_for_inference")
