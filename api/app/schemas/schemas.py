from pydantic import BaseModel, Field, field_validator
from typing import Optional


# ── Requêtes ────────────────────────────────────────────────────────────────
class CustomerInput(BaseModel):
    age     : float = Field(..., ge=18, le=80,   description="Âge du client (18-80 ans)")
    income  : float = Field(..., ge=1,  le=200,  description="Revenu annuel (k$)")
    score   : float = Field(..., ge=1,  le=100,  description="Score de dépense (1-100)")
    freq    : float = Field(..., ge=1,  le=20,   description="Fréquence d'achat mensuelle")
    recency : int   = Field(..., ge=1,  le=365,  description="Jours depuis le dernier achat")

    model_config = {
        "json_schema_extra": {
            "example": {
                "age"    : 32,
                "income" : 88,
                "score"  : 85,
                "freq"   : 10,
                "recency": 7,
            }
        }
    }

class BatchInput(BaseModel):
    customers: list[CustomerInput] = Field(..., min_length=1, max_length=1000)


# ── Réponses ─────────────────────────────────────────────────────────────────
class PredictionResponse(BaseModel):
    cluster         : int
    segment_metier  : str
    rfm_score       : float
    probabilities   : Optional[list[float]] = None
    input           : Optional[CustomerInput] = None

class BatchPredictionResponse(BaseModel):
    count  : int
    results: list[PredictionResponse]

class SegmentStat(BaseModel):
    n           : int
    pct         : float
    rfm_score   : float
    age_mean    : float
    income_mean : float
    score_mean  : float
    freq_mean   : float
    recency_mean: float

class ModelInfoResponse(BaseModel):
    algorithm         : str
    n_clusters        : int
    features          : list[str]
    silhouette        : float
    davies_bouldin    : float
    calinski_harabasz : float

class HealthResponse(BaseModel):
    status  : str
    version : str
    model   : str
    loaded  : bool
