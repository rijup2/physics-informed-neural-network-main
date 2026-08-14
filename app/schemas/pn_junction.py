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

from typing import Optional, List
from pydantic import BaseModel


class PNPredictFullRequest(BaseModel):
    # Either provide explicit x list OR define a grid
    x: Optional[List[float]] = None
    x_min: Optional[float] = 0.0
    x_max: Optional[float] = 1e-6
    num_points: Optional[int] = 200

class PNPredictFullResponse(BaseModel):
    x: List[float]          # physical positions (m)
    phi: List[float]        # potential (V)
    n: List[float]          # electron concentration (cm⁻³)
    p: List[float]          # hole concentration (cm⁻³)
    E: List[float]          # electric field (V/m)