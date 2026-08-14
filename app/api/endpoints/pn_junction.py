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
    endpoint = "/pn/train"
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
    endpoint = "/pn/predict"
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
        
        x_phys = torch.tensor(request.x, dtype=torch.float32).view(-1, 1)
        #t = torch.tensor(request.t, dtype=torch.float32).view(-1, 1)
        L = 1e-6

        if (x_phys < 0).any() or (x_phys > L).any():
            raise ValueError(f"x must be within [0, {L}] metres.")

        x_norm = x_phys / L

        with torch.no_grad():
            prediction = model.predict(x_norm)
        
        #prediction_list = prediction.squeeze().tolist()
        #if not isinstance(prediction_list, list):
        #    prediction_list = [prediction_list]

        #with torch.no_grad():
        #    prediction = model(x)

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

    # At the top, add import for the new schemas
from app.schemas.pn_junction import PNPredictFullRequest, PNPredictFullResponse

# Add a global model cache
_model = None

def get_model():
    global _model
    if _model is None:
        model_path = os.path.join("results", "PN", "models", "model.pth")
        if not os.path.exists(model_path):
            raise FileNotFoundError("Trained model not found. Please train first.")
        model = PNPINN()
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        model.eval()
        _model = model
    return _model

@router.post("/predict_full", response_model=PNPredictFullResponse)
async def predict_pn_junction_full(request: PNPredictFullRequest):
    """
    Predict φ(x), n(x), p(x) and E(x) on a spatial grid.
    The model is already trained for a fixed doping and equilibrium.
    """
    endpoint = "/pn/predict_full"
    log_api_request(endpoint, request.dict())

    try:
        # 1. Generate the spatial grid
        if request.x is not None:
            x_phys = torch.tensor(request.x, dtype=torch.float32).view(-1, 1)
        else:
            x_min = request.x_min if request.x_min is not None else 0.0
            x_max = request.x_max if request.x_max is not None else 1e-6
            num = request.num_points if request.num_points is not None else 200
            x_phys = torch.linspace(x_min, x_max, num).view(-1, 1)

        # Ensure points are within the trained domain [0, L]
        L = 1e-6
        if (x_phys < 0).any() or (x_phys > L).any():
            raise ValueError(f"x must be within [0, {L}] metres.")

        # 2. Get the model (cached)
        model = get_model()

        # 3. Normalise input and enable gradient for electric field computation
        x_norm = (x_phys / L).requires_grad_(True)

        # 4. Forward pass (model outputs: phi, n_dimless, p_dimless)
        pred = model(x_norm)          # shape (N, 3)
        phi = pred[:, 0:1]            # dimensionless (V, because Vref=1)
        n_dimless = pred[:, 1:2]      # exp(out) – dimensionless
        p_dimless = pred[:, 2:3]      # exp(out) – dimensionless

        # 5. Compute electric field via automatic differentiation
        #    dphi/dx_norm
        phi_grad_norm = torch.autograd.grad(
            phi.sum(), x_norm, create_graph=False
        )[0]                          # shape (N,1)
        # Convert to physical derivative: dphi/dx_phys = (dphi/dx_norm) / L
        dphi_dx_phys = phi_grad_norm / L
        E = -dphi_dx_phys             # V/m

        # 6. Convert to physical units
        Nref = 1e16                   # reference concentration (cm⁻³)
        n_phys = n_dimless * Nref
        p_phys = p_dimless * Nref
        # phi is already in volts (Vref=1)
        # E is in V/m

        # 7. Detach and convert to lists for JSON
        x_list = x_phys.detach().squeeze().tolist()
        phi_list = phi.detach().squeeze().tolist()
        n_list = n_phys.detach().squeeze().tolist()
        p_list = p_phys.detach().squeeze().tolist()
        E_list = E.detach().squeeze().tolist()

        # Ensure they are lists (for single points)
        if not isinstance(x_list, list):
            x_list = [x_list]
            phi_list = [phi_list]
            n_list = [n_list]
            p_list = [p_list]
            E_list = [E_list]

        response = PNPredictFullResponse(
            x=x_list,
            phi=phi_list,
            n=n_list,
            p=p_list,
            E=E_list
        )

        log_api_response(endpoint, response.dict(), 200)
        return response

    except FileNotFoundError as e:
        log_api_error(endpoint, str(e), 404)
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        log_api_error(endpoint, str(e), 400)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        log_api_error(endpoint, str(e), 500)
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))