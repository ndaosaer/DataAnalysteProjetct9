from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager

from app.core.config import settings
from app.services.model_service import model_service
from app.routers import predict, segments, model_info


# ── Lifespan : chargement du modèle au démarrage ─────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🚀 Chargement du modèle ML...")
    model_service.load()
    print(f"✅ Modèle '{model_service.metadata['algorithm']}' chargé — "
          f"{model_service.metadata['n_clusters']} clusters | "
          f"silhouette={model_service.metadata['silhouette']}")
    yield
    print("🛑 Arrêt de l'API")


# ── Application ───────────────────────────────────────────────────────────────
app = FastAPI(
    title       = settings.APP_NAME,
    version     = settings.APP_VERSION,
    description = settings.APP_DESCRIPTION,
    lifespan    = lifespan,
    docs_url    = "/docs",
    redoc_url   = "/redoc",
    openapi_url = "/openapi.json",
)

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins     = settings.CORS_ORIGINS,
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(predict.router)
app.include_router(segments.router)
app.include_router(model_info.router)


# ── Root ──────────────────────────────────────────────────────────────────────
@app.get("/", tags=["Root"], summary="Bienvenue")
def root():
    return {
        "api"    : settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs"   : "/docs",
        "endpoints": {
            "POST /predict/"           : "Prédire le segment d'un client",
            "POST /predict/batch"      : "Prédiction par lot",
            "GET  /segments/"          : "Stats de tous les segments",
            "GET  /segments/scatter"   : "Données PCA pour visualisation",
            "GET  /segments/customers" : "Liste paginée des clients",
            "GET  /model/info"         : "Informations sur le modèle",
            "GET  /model/health"       : "Statut de santé",
        }
    }
