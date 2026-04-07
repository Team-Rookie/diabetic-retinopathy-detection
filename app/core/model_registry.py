import os
import torch
from typing import Dict
from collections import OrderedDict

from core.logging import setup_logging
from core.exceptions import handle_exception

from app.model.cnn import CustomCNN
from app.model.resnet import ResNet50Model
from app.model.efficientnet import EfficientNetB0, EfficientNetB4


logger = setup_logging(name="model_registry", level="INFO")


MODEL_REGISTRY: Dict[str, torch.nn.Module] = {}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "model")


def _extract_state_dict(raw_checkpoint: object) -> Dict[str, torch.Tensor]:
    if isinstance(raw_checkpoint, dict):
        if "state_dict" in raw_checkpoint and isinstance(
            raw_checkpoint["state_dict"], dict
        ):
            return raw_checkpoint["state_dict"]
        return raw_checkpoint

    raise ValueError("Unsupported checkpoint format: expected state_dict dictionary.")


def _strip_prefix(
    state_dict: Dict[str, torch.Tensor], prefix: str
) -> Dict[str, torch.Tensor]:
    return OrderedDict(
        (k[len(prefix) :], v) if k.startswith(prefix) else (k, v)
        for k, v in state_dict.items()
    )


def _add_prefix(
    state_dict: Dict[str, torch.Tensor], prefix: str
) -> Dict[str, torch.Tensor]:
    return OrderedDict(
        (k if k.startswith(prefix) else f"{prefix}{k}", v)
        for k, v in state_dict.items()
    )


def _load_state_dict_model(model: torch.nn.Module, filename: str) -> torch.nn.Module:
    try:
        full_path = os.path.join(MODEL_DIR, filename)

        if not os.path.exists(full_path):
            raise FileNotFoundError(f"Model file not found: {full_path}")

        logger.info(f"Loading model: {filename}")

        raw_checkpoint = torch.load(full_path, map_location=DEVICE)
        state_dict = _extract_state_dict(raw_checkpoint)

        model_state_keys = list(model.state_dict().keys())
        loaded_keys = list(state_dict.keys())

        candidate_state_dicts = [state_dict]

        stripped_module_state_dict = _strip_prefix(state_dict, "module.")
        if stripped_module_state_dict != state_dict:
            candidate_state_dicts.append(stripped_module_state_dict)

        model_expects_model_prefix = any(
            k.startswith("model.") for k in model_state_keys
        )
        loaded_has_model_prefix = any(k.startswith("model.") for k in loaded_keys)

        if model_expects_model_prefix and not loaded_has_model_prefix:
            candidate_state_dicts.append(
                _add_prefix(stripped_module_state_dict, "model.")
            )

        if not model_expects_model_prefix and loaded_has_model_prefix:
            candidate_state_dicts.append(
                _strip_prefix(stripped_module_state_dict, "model.")
            )

        last_error = None
        for candidate in candidate_state_dicts:
            try:
                model.load_state_dict(candidate, strict=True)
                last_error = None
                break
            except RuntimeError as exc:
                last_error = exc

        if last_error is not None:
            raise last_error

        model.to(DEVICE)
        model.eval()

        logger.info(f"Loaded successfully: {filename}")

        return model

    except Exception as exc:
        logger.exception(f"Failed loading model: {filename}")
        raise exc  # Fail fast


def load_all_models() -> None:
    global MODEL_REGISTRY

    try:
        if MODEL_REGISTRY:
            logger.warning("Models already loaded. Skipping reload.")
            return

        logger.info("🚀 Starting model loading...")

        # CNN MODELS
        MODEL_REGISTRY["custom_cnn_v1"] = _load_state_dict_model(
            CustomCNN(), "cnn_v1_best.pth"
        )

        MODEL_REGISTRY["custom_cnn_v2"] = _load_state_dict_model(
            CustomCNN(), "cnn_v2_best.pth"
        )

        MODEL_REGISTRY["custom_cnn_v3"] = _load_state_dict_model(
            CustomCNN(), "cnn_v3_best.pth"
        )

        # RESNET
        MODEL_REGISTRY["resnet50_transfer"] = _load_state_dict_model(
            ResNet50Model(), "resnet50_best.pth"
        )

        # EFFICIENTNET
        MODEL_REGISTRY["efficientnet_b0_transfer"] = _load_state_dict_model(
            EfficientNetB0(), "efficientnet_b0_best.pth"
        )

        MODEL_REGISTRY["efficientnet_b4_advanced"] = _load_state_dict_model(
            EfficientNetB4(), "efficientnet_b4_best.pth"
        )

        logger.info(f"✅ All models loaded. Total models: {len(MODEL_REGISTRY)}")

    except Exception as exc:
        handle_exception(logger, exc, context="model_registry_startup")
        raise RuntimeError("❌ Model loading failed. Server startup aborted.")


def get_model(model_name: str) -> torch.nn.Module:
    model = MODEL_REGISTRY.get(model_name)

    if model is None:
        logger.warning(f"Model not found in registry: {model_name}")

    return model
