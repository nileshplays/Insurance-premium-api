from pydantic import BaseModel, Field
from typing import Dict

class PredictionResponse(BaseModel):
    predicted_category: str = Field(..., description='The predicted insurance premium category', examples=['high'])

    confidence: float = Field(..., description='Models confidence score for the predicted class 0-1', examples=[0.8741])

    class_probabilities: Dict[str, float] = Field(..., description='Probability distribution across all possible classes', examples=[{'Low': 0.15, 'Medium': 0.35, 'High':0.50}])