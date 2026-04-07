from pydantic import BaseModel, Field
from typing import Optional, Any, Dict


class InferenceResponseData(BaseModel):
    model: Optional[str] = Field(None, description="Model used for inference")
    profile: Optional[str] = Field(None, description="Preprocessing profile used")
    prediction: Optional[Dict[str, Any]] = Field(
        None, description="Prediction output from model"
    )


class StandardResponseModel(BaseModel):
    success: bool = Field(..., description="Indicates if request was successful")
    error: Optional[str] = Field(None, description="Error message if any")
    data: Optional[InferenceResponseData] = Field(None, description="Response payload")
    status_code: int = Field(..., description="HTTP status code")
