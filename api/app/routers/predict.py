from fastapi import APIRouter, HTTPException
from app.schemas.schemas import (
    CustomerInput, PredictionResponse,
    BatchInput, BatchPredictionResponse
)
from app.services.model_service import model_service

router = APIRouter(prefix="/predict", tags=["Prédiction"])


@router.post(
    "/",
    response_model=PredictionResponse,
    summary="Prédire le segment d'un client",
    description="""
Prédit le segment de clustering d'un nouveau client à partir de ses caractéristiques RFM.

**Features requises :**
- `age` : âge du client (18–80)
- `income` : revenu annuel en k$ (1–200)
- `score` : score de dépense (1–100)
- `freq` : fréquence d'achat mensuelle (1–20)
- `recency` : jours depuis le dernier achat (1–365)

**Retour :** cluster assigné, label métier, rfm_score, probabilités d'appartenance.
""",
)
def predict_single(customer: CustomerInput):
    try:
        result = model_service.predict(
            age=customer.age,
            income=customer.income,
            score=customer.score,
            freq=customer.freq,
            recency=customer.recency,
        )
        result["input"] = customer
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/batch",
    response_model=BatchPredictionResponse,
    summary="Prédiction par lot (jusqu'à 1 000 clients)",
)
def predict_batch(payload: BatchInput):
    results = []
    for c in payload.customers:
        try:
            res = model_service.predict(
                age=c.age, income=c.income,
                score=c.score, freq=c.freq, recency=c.recency,
            )
            res["input"] = c
            results.append(res)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Erreur sur {c}: {e}")
    return {"count": len(results), "results": results}
