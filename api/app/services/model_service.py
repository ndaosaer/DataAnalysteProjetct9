import pickle
import json
import numpy as np
import pandas as pd
from pathlib import Path
from functools import lru_cache
from app.core.config import settings


class ModelService:
    """Service centralisé pour le modèle de clustering."""

    def __init__(self):
        self.scaler = None
        self.model = None
        self.metadata = None
        self.df_customers = None
        self._loaded = False

    def load(self):
        if self._loaded:
            return
        with open(settings.SCALER_PATH, "rb") as f:
            self.scaler = pickle.load(f)
        with open(settings.MODEL_PATH, "rb") as f:
            self.model = pickle.load(f)
        with open(settings.META_PATH, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)
        self.df_customers = pd.read_csv(settings.DATA_PATH)
        self._loaded = True

    # ── Feature engineering ───────────────────────────────────────────────────
    def _build_features(self, age, income, score, freq, recency) -> np.ndarray:
        rfm_monetary = income * score / 100
        score_max  = self.df_customers["score"].max()
        freq_max   = self.df_customers["freq"].max()
        rec_max    = self.df_customers["recency"].max()
        rfm_score  = (
            (score   / score_max) * 0.4 +
            (freq    / freq_max)  * 0.3 +
            (1 - recency / rec_max) * 0.3
        ) * 100
        return np.array([[age, income, score, freq, recency, rfm_monetary, rfm_score]])

    # ── Prédiction d'un client unique ─────────────────────────────────────────
    def predict(self, age: float, income: float, score: float,
                freq: float, recency: int) -> dict:
        X_raw = self._build_features(age, income, score, freq, recency)
        X_sc  = self.scaler.transform(X_raw)

        if hasattr(self.model, "predict"):
            cluster = int(self.model.predict(X_sc)[0])
        else:
            dists   = np.linalg.norm(self.model.cluster_centers_ - X_sc, axis=1)
            cluster = int(np.argmin(dists))

        segment = self.metadata["metier_labels"].get(str(cluster), f"Cluster {cluster}")
        rfm     = round(float(X_raw[0, 6]), 2)

        # Probabilités (distance inverse normalisée)
        if hasattr(self.model, "cluster_centers_"):
            dists = np.linalg.norm(self.model.cluster_centers_ - X_sc, axis=1)
            inv   = 1 / (dists + 1e-9)
            probs = (inv / inv.sum()).tolist()
        else:
            probs = None

        return {
            "cluster"        : cluster,
            "segment_metier" : segment,
            "rfm_score"      : rfm,
            "probabilities"  : probs,
        }

    # ── Stats globales ────────────────────────────────────────────────────────
    def get_segments_stats(self) -> dict:
        return self.metadata.get("segment_stats", {})

    def get_model_info(self) -> dict:
        return {
            "algorithm"         : self.metadata["algorithm"],
            "n_clusters"        : self.metadata["n_clusters"],
            "features"          : self.metadata["features"],
            "silhouette"        : self.metadata["silhouette"],
            "davies_bouldin"    : self.metadata["davies_bouldin"],
            "calinski_harabasz" : self.metadata["calinski_harabasz"],
        }

    # ── Données pour visualisation ────────────────────────────────────────────
    def get_scatter_data(self, segment: str = None, limit: int = 500) -> list:
        df = self.df_customers.copy()
        if segment:
            df = df[df["Segment_Metier"] == segment]
        df = df.head(limit)
        return df[["CustomerID", "PCA1", "PCA2", "Cluster",
                   "Segment_Metier", "age", "income",
                   "score", "freq", "recency", "rfm_score"]].to_dict(orient="records")

    def get_customer(self, customer_id: str) -> dict | None:
        row = self.df_customers[self.df_customers["CustomerID"] == customer_id]
        if row.empty:
            return None
        return row.iloc[0].to_dict()

    def search_customers(self, segment: str = None, page: int = 1,
                         page_size: int = 50) -> dict:
        df = self.df_customers.copy()
        if segment:
            df = df[df["Segment_Metier"] == segment]
        total = len(df)
        start = (page - 1) * page_size
        end   = start + page_size
        records = df.iloc[start:end].to_dict(orient="records")
        return {
            "total"     : total,
            "page"      : page,
            "page_size" : page_size,
            "pages"     : (total + page_size - 1) // page_size,
            "data"      : records,
        }


# Singleton
model_service = ModelService()
