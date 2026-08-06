from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from src.training.pn_junction_trainer import PNJunctionTrainer
from src.models.pn_junction_pinn import PNPINN
from app.schemas.pn_junction import PNPredictRequest, PNPredictResponse, PNTrainRequest
from src.utils.config_parser import load_config
import traceback
from src.utils.logger import (
    log_api_request,
    log_api_response,
    log_api_error,
    log_training_start,
    log_training_progress,
    log_training_complete
)
import torch
import os
import time

router = APIRouter()

# Load default configuration
CONFIG_PATH = "configs/equations/pn_junction_equation.yaml"
default_config = load_config(CONFIG_PATH)

class TrainResponse(BaseModel):
    message: str
    final_loss: float
    training_time: float
    epochs: int
    config_used: dict

@router.post("/train", response_model=TrainResponse)
async def train_pn_junction(request: PNTrainRequest):
    """Train the Heat PINN model.
    
    Args:
        request: Training configuration including epochs and learning rate
        
    Returns:
        TrainResponse containing training metrics and status
        
    Raises:
        HTTPException: If training fails or config file is missing
    """
    endpoint = "/pn_junction/train"
    log_api_request(endpoint, request.dict())
    
    try:
        # Load and update configuration
        config = load_config(CONFIG_PATH)
        print("PN CONFIG PATH:", CONFIG_PATH)
        print("PN CONFIG:", config)
        config["training"]["epochs"] = request.epochs
        config["training"]["learning_rate"] = request.learning_rate
        
        # Log training start
        log_training_start("PN_Junction", config)
        
        start_time = time.time()
        trainer = PNJunctionTrainer()
        
        # Override trainer's logging to use our logger
        def log_progress(epoch: int, loss: float):
            log_training_progress("PNJunction", epoch, loss)
        trainer.log_progress = log_progress
        
        final_loss, training_time = trainer.train(epochs=request.epochs, lr=request.learning_rate)
        
        # Log training completion
        log_training_complete("PNJunction", final_loss, training_time)
        
        response = TrainResponse(
            message="Training completed successfully",
            final_loss=final_loss,
            training_time=training_time,
            epochs=request.epochs,
            config_used=config
        )
        
        log_api_response(endpoint, response.dict(), 200)
        return response
        
    except FileNotFoundError:
        error = f"Configuration file not found at {CONFIG_PATH}"
        log_api_error(endpoint, error, 500)
        raise HTTPException(status_code=500, detail=error)
    except Exception as e:
        log_api_error(endpoint, e, 500)
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/predict", response_model=PNPredictResponse)
async def predict_pn_junction(request: PNPredictRequest):
    """Make predictions using the trained Heat PINN model.
    
    Args:
        request: Prediction inputs including spatial and temporal coordinates
        
    Returns:
        HeatPredictResponse containing model predictions
        
    Raises:
        HTTPException: If model is not found or prediction fails
    """
    endpoint = "/heat/predict"
    log_api_request(endpoint, request.dict())
    
    model_path = os.path.join("results", "PN", "models", "model.pth")
    if not os.path.exists(model_path):
        error = "Model not found. Please train the model first."
        log_api_error(endpoint, error, 404)
        raise HTTPException(status_code=404, detail=error)

    try:
        model = PNPINN()
        model.load_state_dict(torch.load(model_path))
        model.eval()
        
        x = torch.tensor(request.x, dtype=torch.float32).view(-1, 1)
        #t = torch.tensor(request.t, dtype=torch.float32).view(-1, 1)
        
        with torch.no_grad():
            prediction = model.predict(x)
        
        prediction_list = prediction.squeeze().tolist()
        if not isinstance(prediction_list, list):
            prediction_list = [prediction_list]

        with torch.no_grad():
            prediction = model(x)

        phi = prediction[:,0].tolist()
        n = prediction[:,1].tolist()
        p = prediction[:, 2].tolist()
        
        response = PNPredictResponse(phi=phi,n=n,p=p)
        log_api_response(endpoint, response.dict(), 200)
        return response
        
    except Exception as e:
        log_api_error(endpoint, e, 500)
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))