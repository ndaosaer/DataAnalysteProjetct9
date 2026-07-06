from fastapi import APIRouter
from app.schemas.schemas import ModelInfoResponse, HealthResponse
from app.services.model_service import model_service
from app.core.config import settings

router = APIRouter(prefix="/model", tags=["Modèle"])


@router.get(
    "/info",
    response_model=ModelInfoResponse,
    summary="Informations sur le modèle de clustering",
    description="Retourne l'algorithme utilisé, le nombre de clusters, les features et les métriques de validation.",
)
def get_model_info():
    return model_service.get_model_info()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Statut de santé de l'API",
)
def health_check():
    return {
        "status" : "ok",
        "version": settings.APP_VERSION,
        "model"  : model_service.metadata["algorithm"] if model_service._loaded else "non chargé",
        "loaded" : model_service._loaded,
    }
