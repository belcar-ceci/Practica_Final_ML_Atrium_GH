
# Práctica Final - Machine Learning
# Inferencia utilizando modelos previamente entrenados

import argparse
from pathlib import Path

import pandas as pd

from models.svm_classifier import SVMClassifier
from models.random_forest_regressor import RandomForestLikesRegressor
from models.kmeans_clustering import KMeansClustering
from models.video_recommender import VideoRecommender


ROOT = Path(__file__).resolve().parent


def comprobar_columnas(datos, columnas):
    """Comprueba que existan las columnas necesarias."""

    faltantes = [
        columna for columna in columnas
        if columna not in datos.columns
    ]

    if faltantes:
        raise ValueError(
            f"Faltan columnas en el archivo: {faltantes}"
        )


def realizar_inferencia(tipo_modelo, ruta_pesos, ruta_datos):
    """Carga un modelo y genera predicciones sin entrenarlo."""

    tipos = {
        "classification": SVMClassifier,
        "regression": RandomForestLikesRegressor,
        "clustering": KMeansClustering,
        "recommendation": VideoRecommender
    }

    # 1. Cargar el modelo guardado
    modelo = tipos[tipo_modelo]()
    modelo.load(ruta_pesos)

    print("Modelo cargado correctamente:", tipo_modelo)

    # 2. Leer los datos de entrada
    datos = pd.read_csv(ruta_datos)

    print("Registros recibidos:", len(datos))

    # 3. Clasificación
    if tipo_modelo == "classification":

        comprobar_columnas(datos, ["title", "tags"])

        texto = (
            datos["title"].fillna("").astype(str)
            + " "
            + datos["tags"].fillna("").astype(str)
                .str.replace("|", " ", regex=False)
                .str.replace('"', "", regex=False)
        )

        datos["prediction"] = modelo.predict(texto)

        print("\nCategorías predichas:")
        display_columns = ["title", "prediction"]
        print(datos[display_columns].head(10).to_string(index=False))

    # 4. Regresión
    elif tipo_modelo == "regression":

        columnas = ["views", "region", "category_name"]
        comprobar_columnas(datos, columnas)

        datos["category_name"] = datos["category_name"].fillna(
            "Sin categoría identificada"
        )

        datos["prediction"] = modelo.predict(datos[columnas])

        print("\nLikes estimados:")
        print(
            datos[["views", "prediction"]]
            .head(10)
            .round(2)
            .to_string(index=False)
        )

    # 5. Clusterización
    elif tipo_modelo == "clustering":

        columnas = [
            "views", "likes", "dislikes", "comment_count"
        ]

        comprobar_columnas(datos, columnas)

        datos["prediction"] = modelo.predict(datos[columnas])

        print("\nGrupos asignados:")
        print(
            datos[columnas + ["prediction"]]
            .head(10)
            .to_string(index=False)
        )

    # 6. Recomendación
    elif tipo_modelo == "recommendation":

        comprobar_columnas(datos, ["video_id"])

        print("\nRecomendaciones:")
        
        for video_id in datos["video_id"].dropna().astype(str):
    
            print("\nVídeo de referencia:", video_id)

            try:
                recomendaciones = modelo.predict(
                    video_id,
                    n_recomendaciones=5
                )

                print(recomendaciones.to_string(index=False))

            except ValueError as error:
                print("No se pudieron obtener recomendaciones:", error)

    print("\nInferencia finalizada.")


def main():

    parser = argparse.ArgumentParser(
        description="Inferencia con modelos de Machine Learning"
    )

    parser.add_argument(
        "--model",
        required=True,
        choices=[
            "classification",
            "regression",
            "clustering",
            "recommendation"
        ],
        help="Tipo de modelo"
    )

    parser.add_argument(
        "--weights",
        required=True,
        help="Ruta del modelo guardado (.pkl)"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Archivo CSV con los datos de entrada"
    )

    args = parser.parse_args()

    ruta_pesos = ROOT / args.weights
    ruta_datos = ROOT / args.input

    if not ruta_pesos.is_file():
        raise FileNotFoundError(
            f"No existe el modelo: {ruta_pesos}"
        )

    if not ruta_datos.is_file():
        raise FileNotFoundError(
            f"No existe el archivo de entrada: {ruta_datos}"
        )

    # Cargar únicamente modelos generados por este proyecto
    realizar_inferencia(
        args.model,
        ruta_pesos,
        ruta_datos
    )


if __name__ == "__main__":
    main()
