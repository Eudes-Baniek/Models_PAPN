from contextlib import asynccontextmanager
from typing import Dict, List
from fastapi import FastAPI, HTTPException

from app.model_loader import registry
from app.schemas import (
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge metadata.json et les 8 pipelines .joblib au démarrage de l'API."""
    registry.load_all()
    yield


app = FastAPI(
    title="API Prédiction PAPN",
    description="API FastAPI exposant les 8 modèles d'aide à la décision portuaire (4 régressions, 4 classifications).",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["Système"])
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        models_loaded=len(registry.pipelines),
    )


@app.get("/models", response_model=List[ModelInfoResponse], tags=["Modèles"])
def list_models() -> List[ModelInfoResponse]:
    models_dict = registry.list_models()
    return [
        ModelInfoResponse(
            model_key=key,
            target=info["target"],
            task=info["task"],
            estimator=info["estimator"],
            features=info["features"],
            classes=info.get("classes"),
        )
        for key, info in models_dict.items()
    ]


@app.post("/predict", response_model=PredictResponse, tags=["Prédiction"])
def predict(payload: PredictRequest) -> PredictResponse:
    if payload.model_key not in registry.pipelines:
        raise HTTPException(
            status_code=404,
            detail=f"Modèle '{payload.model_key}' introuvable ou non chargé.",
        )

    info = registry.models_meta[payload.model_key]
    expected_features: List[str] = info.get("features", [])
    missing_features = [col for col in expected_features if col not in payload.features]

    try:
        pred_value, _ = registry.predict(payload.model_key, payload.features)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors de la prédiction pour '{payload.model_key}' : {exc}",
        ) from exc

    return PredictResponse(
        model_key=payload.model_key,
        target=info.get("target", payload.model_key),
        task=info.get("task", "unknown"),
        estimator=info.get("estimator", "unknown"),
        prediction=pred_value,
        missing_features_filled_with_none=missing_features,
    )