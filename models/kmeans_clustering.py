
# Práctica Final - Machine Learning
# Agrupación de vídeos mediante K-Means

import pickle
from pathlib import Path

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.cluster import KMeans


class KMeansClustering:

    def __init__(self, n_clusters=2):
        """Configura el modelo de clusterización."""

        self.modelo = Pipeline([
            ("logaritmo", FunctionTransformer(np.log1p)),
            ("escalador", StandardScaler()),
            ("clusterizador", KMeans(
                n_clusters=n_clusters,
                random_state=42,
                n_init=10
            ))
        ])

    def fit(self, X, y=None):
        """Entrena K-Means con las características de los vídeos."""
        self.modelo.fit(X)
        return self

    def predict(self, X):
        """Asigna un grupo a cada vídeo."""
        return self.modelo.predict(X)

    def save(self, ruta):
        """Guarda el modelo entrenado y sus transformaciones."""

        ruta = Path(ruta)
        ruta.parent.mkdir(parents=True, exist_ok=True)

        with open(ruta, "wb") as archivo:
            pickle.dump(self.modelo, archivo)

    def load(self, ruta):
        """Recupera el modelo previamente entrenado."""

        with open(ruta, "rb") as archivo:
            self.modelo = pickle.load(archivo)

        return self