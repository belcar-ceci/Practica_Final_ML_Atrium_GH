
# Práctica Final - Machine Learning
# Clasificador de categorías de vídeos mediante SVM

import pickle
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC


class SVMClassifier:

    def __init__(self, C=1.0):
        """Configura el modelo de clasificación."""

        self.modelo = Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=12000,
                min_df=3,
                max_df=0.95
            )),
            ("clasificador", LinearSVC(
                C=C,
                max_iter=3000,
                random_state=42
            ))
        ])

    def fit(self, X, y):
        """Entrena el modelo con textos y categorías."""
        self.modelo.fit(X, y)
        return self

    
    def predict(self, X):
        """Predice la categoría de uno o varios vídeos."""

        # Si recibimos un solo texto, convertirlo en una lista
        if isinstance(X, str):
            X = [X]

        return self.modelo.predict(X)


    def save(self, ruta):
        """Guarda el modelo entrenado utilizando pickle."""
        ruta = Path(ruta)
        ruta.parent.mkdir(parents=True, exist_ok=True)

        with open(ruta, "wb") as archivo:
            pickle.dump(self.modelo, archivo)

    def load(self, ruta):
        """Recupera el modelo entrenado desde un archivo."""
        with open(ruta, "rb") as archivo:
            self.modelo = pickle.load(archivo)

        return self
