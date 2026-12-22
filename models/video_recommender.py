
# Práctica Final - Machine Learning
# Sistema de recomendación de vídeos mediante TF-IDF y KNN

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


class VideoRecommender:

    def __init__(self):
        """Configura el recomendador de vídeos."""

        self.vectorizador = TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 4),
            max_features=15000,
            min_df=2,
            dtype=np.float32
        )

        self.modelo = NearestNeighbors(
            metric="cosine",
            algorithm="brute",
            n_jobs=2
        )

        self.catalogo = None
        self.matriz = None
        self.indices = None

    def fit(self, datos, y=None):
        """Prepara el catálogo y entrena el recomendador."""

        columnas = [
            "video_id", "title", "category_name", "texto"
        ]

        self.catalogo = datos[columnas].copy()
        self.catalogo = self.catalogo.drop_duplicates(
            subset=["video_id"]
        ).reset_index(drop=True)

        self.catalogo["texto"] = (
            self.catalogo["texto"].fillna("")
        )

        # Convertir los textos a vectores TF-IDF
        self.matriz = self.vectorizador.fit_transform(
            self.catalogo["texto"]
        )

        # Preparar la búsqueda de vecinos cercanos
        self.modelo.fit(self.matriz)

        # Relacionar cada ID de vídeo con su posición
        self.indices = {
            video_id: i
            for i, video_id in enumerate(
                self.catalogo["video_id"]
            )
        }

        return self

    def predict(self, video_id, n_recomendaciones=5):
        """Devuelve vídeos similares al vídeo indicado."""

        if self.catalogo is None:
            raise ValueError("El recomendador no está entrenado.")

        if video_id not in self.indices:
            raise ValueError("El vídeo no existe en el catálogo.")

        indice = self.indices[video_id]

        cantidad = min(
            n_recomendaciones + 1,
            len(self.catalogo)
        )

        distancias, vecinos = self.modelo.kneighbors(
            self.matriz[indice],
            n_neighbors=cantidad
        )

        recomendaciones = []

        for posicion, distancia in zip(
            vecinos[0],
            distancias[0]
        ):

            # No recomendar el mismo vídeo
            if posicion == indice:
                continue

            video = self.catalogo.iloc[posicion]

            recomendaciones.append({
                "video_id": video["video_id"],
                "Título": video["title"],
                "Categoría": video["category_name"],
                "Similitud": round(1 - distancia, 4)
            })

            if len(recomendaciones) == n_recomendaciones:
                break

        return pd.DataFrame(recomendaciones)

    def save(self, ruta):
        """Guarda el recomendador y su catálogo."""

        ruta = Path(ruta)
        ruta.parent.mkdir(parents=True, exist_ok=True)

        with open(ruta, "wb") as archivo:
            pickle.dump(self, archivo)

    def load(self, ruta):
        """Recupera el recomendador guardado."""

        with open(ruta, "rb") as archivo:
            modelo_cargado = pickle.load(archivo)

        self.__dict__.update(modelo_cargado.__dict__)

        return self
