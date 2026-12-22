
# Práctica Final - Machine Learning
# Modelo Random Forest para predecir likes

import pickle
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor


class RandomForestLikesRegressor:

    def __init__(self, n_estimators=100, max_depth=16,
                 min_samples_leaf=5):
        """Configura el modelo de regresión."""

        preprocesador = ColumnTransformer([
            ("numericas", "passthrough", ["views"]),
            ("categoricas", OneHotEncoder(
                handle_unknown="ignore"
            ), ["region", "category_name"])
        ])

        self.modelo = Pipeline([
            ("preprocesador", preprocesador),
            ("regresor", RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                n_jobs=2,
                random_state=42
            ))
        ])

    def fit(self, X, y):
        """Entrena el modelo para predecir likes."""

        self.modelo.fit(X, y)
        return self

    def predict(self, X):
        """Predice el número de likes."""

        return self.modelo.predict(X)

    def save(self, ruta):
        """Guarda el modelo entrenado."""

        ruta = Path(ruta)
        ruta.parent.mkdir(parents=True, exist_ok=True)

        with open(ruta, "wb") as archivo:
            pickle.dump(self.modelo, archivo)

    def load(self, ruta):
        """Carga un modelo previamente entrenado."""

        with open(ruta, "rb") as archivo:
            self.modelo = pickle.load(archivo)

        return self