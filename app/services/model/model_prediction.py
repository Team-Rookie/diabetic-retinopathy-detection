from dataclasses import dataclass
from typing import Optional, Any, Dict, List


@dataclass
class PredictionRequest:
    tensor: Any
    model: str
    profile: Optional[str] = None

    @classmethod
    def from_json(cls, data: Dict[str, Any]) -> Optional["PredictionRequest"]:
        if not isinstance(data, dict):
            return None

        tensor = data.get("tensor")
        model = data.get("model")
        profile = data.get("profile")

        if tensor is None or model is None:
            return None

        return cls(tensor=tensor, model=model, profile=profile)


@dataclass
class PredictionResult:
    predicted_class: int
    confidence: float
    probabilities: List[float]
    class_label: str
    inference_time_ms: float
    model_used: str
    top_k: Optional[List[Dict[str, Any]]] = None
    warning: Optional[str] = None
