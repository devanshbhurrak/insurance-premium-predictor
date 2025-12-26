from pydantic import BaseModel, Field
from typing import Dict

class PredictionResponse(BaseModel):

    predicted_category: str = Field(
        ...,
        description="The prediction insurance premium category",
        example='High'
    )
    confidence: float = Field(
        ...,
        description="Model's confidence score for the predicted class (range: 0 to 1)",
        example=8.32
    )
    class_probabilities: Dict[str, float] = Field(
        ...,
        description="Probability Distribution across all classes",
        example={"Low":0.01, "Medium":0.15, "High":0.84}
    )