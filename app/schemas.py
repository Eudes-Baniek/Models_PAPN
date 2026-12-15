from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """Requête envoyée à l'endpoint POST /predict."""

    model_key: Literal[
        "duree_escale",
        "duree_en_rade",
        "tonne_m_lineaire",
        "tonne_heure_op",
        "nb_remorqueurs_entree",
        "nb_remorqueurs_sortie",
        "nb_fournitures_entree",
        "nb_fournitures_sortie",
    ] = Field(
        ...,
        description="Clé de l'une des 8 cibles à prédire (correspondant à metadata.json)."
    )
    features: Dict[str, Any] = Field(
        ...,
        description="Dictionnaire des variables explicatives (navire, météo, manœuvre, etc.).",
        examples=[
            {
                "Longueur": 185.0,
                "Largeur": 28.0,
                "Tirant_eau": 10.2,
                "Tonnage": 24500.0,
                "vitesse_vent": 7.5,
                "nb_heure_manoeuvre_entree": 1.5,
                "Type": "Cargo",
                "Client": "CLIENT_A",
            }
        ],
    )


class PredictResponse(BaseModel):
    """Réponse renvoyée par l'endpoint POST /predict."""

    model_key: str
    target: str
    task: str
    estimator: str
    prediction: Any
    missing_features_filled_with_none: List[str] = Field(default_factory=list)


class ModelInfoResponse(BaseModel):
    """Description d'un modèle disponible."""

    model_key: str
    target: str
    task: str
    estimator: str
    features: List[str]
    classes: Optional[List[Any]] = None


class HealthResponse(BaseModel):
    """État de santé de l'API."""

    status: str
    models_loaded: int