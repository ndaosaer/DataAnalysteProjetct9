from fastapi import APIRouter, HTTPException, Query
from typing import Optional
from app.services.model_service import model_service

router = APIRouter(prefix="/segments", tags=["Segments"])


@router.get(
    "/",
    summary="Statistiques de tous les segments",
    description="Retourne les KPI agrégés (n, pct, rfm_score moyen, age, income...) pour chaque segment métier.",
)
def get_all_segments():
    return model_service.get_segments_stats()


@router.get(
    "/scatter",
    summary="Données pour scatter plot PCA (visualisation)",
    description="Retourne les coordonnées PCA 2D de chaque client pour les visualisations front-end.",
)
def get_scatter(
    segment: Optional[str] = Query(None, description="Filtrer par segment métier"),
    limit  : int           = Query(500,  ge=1, le=2000, description="Nombre max de points"),
):
    return model_service.get_scatter_data(segment=segment, limit=limit)


@router.get(
    "/customers",
    summary="Liste paginée des clients segmentés",
)
def list_customers(
    segment  : Optional[str] = Query(None),
    page     : int           = Query(1, ge=1),
    page_size: int           = Query(50, ge=1, le=200),
):
    return model_service.search_customers(
        segment=segment, page=page, page_size=page_size
    )


@router.get(
    "/customers/{customer_id}",
    summary="Détail d'un client par ID",
)
def get_customer(customer_id: str):
    customer = model_service.get_customer(customer_id)
    if not customer:
        raise HTTPException(status_code=404, detail=f"Client '{customer_id}' introuvable")
    return customer
