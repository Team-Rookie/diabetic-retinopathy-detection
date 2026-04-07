from dataclasses import dataclass
from typing import Optional, Any, Dict


@dataclass
class PreprocessingRequest:
    image: Any
    model_name: str

    @classmethod
    def from_json(cls, data: Dict[str, Any]) -> Optional["PreprocessingRequest"]:
        if not isinstance(data, dict):
            return None

        image = data.get("image")
        model_name = data.get("model_name")

        if image is None or model_name is None:
            return None

        if not isinstance(model_name, str) or not model_name.strip():
            return None

        return cls(image=image, model_name=model_name.strip())
