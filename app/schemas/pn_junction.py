from pydantic import BaseModel
from typing import List

class PNTrainRequest(BaseModel):
    #added so values could be changed for debugging purposes
    epochs: int = 1000
    learning_rate: float = 0.001
    batch_size: int = 32

class PNPredictRequest(BaseModel):
    x: list[float]

class PNPredictResponse(BaseModel):
    phi: List[float]
    n: List[float]
    p: List[float]