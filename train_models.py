
# Práctica Final - Machine Learning
# Entrenamiento de los cuatro modelos de YouTube

import argparse
import configparser
from pathlib import Path

import pandas as pd

from models.svm_classifier import SVMClassifier
from models.random_forest_regressor import RandomForestLikesRegressor
from models.kmeans_clustering import KMeansClustering
from models.video_recommender import VideoRecommender


# Carpeta principal del proyecto
ROOT = Path(__file__).resolve().parent


def validar_ids(df):
    """Conserva identificadores con el formato de YouTube."""
    mascara = df["video_id"].str.fullmatch(
        r"[A-Za-z0-9_-]{11}", na=False
    )
    return df[mascara].copy()


def entrenar_clasificacion(ruta_datos, carpeta_modelos, config):
    """Entrena y guarda el clasificador SVM."""

    print("\n--- CLASIFICACIÓN ---")

    df = pd.read_csv(
        ruta_datos,
        usecols=["video_id", "title", "tags", "category_name"]
    )

    df = df.dropna(
        subset=["video_id", "title", "category_name"]
    ).copy()

    df = validar_ids(df)

    # Excluir vídeos asociados a diferentes categorías
    categorias_por_video = (
        df.groupby("video_id")["category_name"].nunique()
    )

    ids_conflictivos = categorias_por_video[
        categorias_por_video > 1
    ].index

    df = df[
        ~df["video_id"].isin(ids_conflictivos)
    ].copy()

    # Conservar un registro por vídeo
    df = df.drop_duplicates(subset=["video_id"])

    # Excluir categorías con muy pocos ejemplos
    minimo = config.getint(
        "classification", "min_category_examples"
    )

    frecuencias = df["category_name"].value_counts()
    categorias_validas = frecuencias[
        frecuencias >= minimo
    ].index

    df = df[
        df["category_name"].isin(categorias_validas)
    ].copy()

    # Preparar los textos
    df["texto"] = (
        df["title"].fillna("") + " " +
        df["tags"].fillna("")
        .str.replace("|", " ", regex=False)
        .str.replace('"', "", regex=False)
    )

    modelo = SVMClassifier(
        C=config.getfloat("classification", "C")
    )

    modelo.fit(df["texto"], df["category_name"])

    ruta = carpeta_modelos / config.get(
        "classification", "model_file"
    )

    modelo.save(ruta)

    print("Vídeos utilizados:", len(df))
    print("Categorías:", df["category_name"].nunique())
    print("Modelo guardado:", ruta)


def entrenar_regresion(ruta_datos, carpeta_modelos, config):
    """Entrena y guarda Random Forest para predecir likes."""

    print("\n--- REGRESIÓN ---")

    columnas = [
        "video_id", "trending_date", "views", "likes",
        "region", "category_name", "ratings_disabled",
        "video_error_or_removed"
    ]

    df = pd.read_csv(ruta_datos, usecols=columnas)

    df = df[
        (~df["ratings_disabled"]) &
        (~df["video_error_or_removed"])
    ].copy()

    df = validar_ids(df)

    df["fecha_tendencia"] = pd.to_datetime(
        df["trending_date"],
        format="%y.%d.%m",
        errors="coerce"
    )

    df = (
        df.sort_values(
            ["fecha_tendencia", "views"],
            na_position="first"
        )
        .drop_duplicates(subset=["video_id"], keep="last")
        .reset_index(drop=True)
    )

    df["category_name"] = df["category_name"].fillna(
        "Sin categoría identificada"
    )

    X = df[["views", "region", "category_name"]]
    y = df["likes"]

    modelo = RandomForestLikesRegressor(
        n_estimators=config.getint("regression", "n_estimators"),
        max_depth=config.getint("regression", "max_depth"),
        min_samples_leaf=config.getint(
            "regression", "min_samples_leaf"
        )
    )

    modelo.fit(X, y)

    ruta = carpeta_modelos / config.get(
        "regression", "model_file"
    )

    modelo.save(ruta)

    print("Vídeos utilizados:", len(df))
    print("Modelo guardado:", ruta)


def entrenar_clusterizacion(ruta_datos, carpeta_modelos, config):
    """Entrena y guarda K-Means."""

    print("\n--- CLUSTERIZACIÓN ---")

    columnas = [
        "video_id", "views", "likes", "dislikes",
        "comment_count", "ratings_disabled",
        "comments_disabled", "video_error_or_removed"
    ]

    df = pd.read_csv(ruta_datos, usecols=columnas)

    df = df[
        (~df["ratings_disabled"]) &
        (~df["comments_disabled"]) &
        (~df["video_error_or_removed"])
    ].copy()

    df = validar_ids(df)
    df = df.drop_duplicates(subset=["video_id"])

    tamano = min(
        config.getint("clustering", "sample_size"),
        len(df)
    )

    df = df.sample(
        n=tamano,
        random_state=config.getint("general", "random_state")
    )

    X = df[["views", "likes", "dislikes", "comment_count"]]

    modelo = KMeansClustering(
        n_clusters=config.getint("clustering", "n_clusters")
    )

    modelo.fit(X)

    ruta = carpeta_modelos / config.get(
        "clustering", "model_file"
    )

    modelo.save(ruta)

    print("Vídeos utilizados:", len(df))
    print("Modelo guardado:", ruta)


def entrenar_recomendacion(ruta_datos, carpeta_modelos, config):
    """Prepara y guarda el recomendador de vídeos."""

    print("\n--- RECOMENDACIÓN ---")

    columnas = [
        "video_id", "trending_date", "title",
        "tags", "description", "category_name"
    ]

    df = pd.read_csv(ruta_datos, usecols=columnas)

    df = df.dropna(
        subset=["video_id", "title"]
    ).copy()

    df = validar_ids(df)

    df["fecha_tendencia"] = pd.to_datetime(
        df["trending_date"],
        format="%y.%d.%m",
        errors="coerce"
    )

    df = (
        df.sort_values("fecha_tendencia")
        .drop_duplicates(subset=["video_id"], keep="last")
        .reset_index(drop=True)
    )

    tamano = min(
        config.getint("recommendation", "sample_size"),
        len(df)
    )

    df = df.sample(
        n=tamano,
        random_state=config.getint("general", "random_state")
    ).reset_index(drop=True)

    df["tags"] = (
        df["tags"].fillna("")
        .replace("[none]", "")
        .str.replace("|", " ", regex=False)
        .str.replace('"', "", regex=False)
    )

    df["description"] = (
        df["description"].fillna("").str.slice(0, 500)
    )

    df["texto"] = (
        df["title"].fillna("") + " " +
        df["tags"] + " " +
        df["description"]
    ).str.strip()

    modelo = VideoRecommender()
    modelo.fit(df)

    ruta = carpeta_modelos / config.get(
        "recommendation", "model_file"
    )

    modelo.save(ruta)

    print("Vídeos utilizados:", len(df))
    print("Modelo guardado:", ruta)


def main():
    """Lee la configuración y ejecuta el entrenamiento."""

    parser = argparse.ArgumentParser(
        description="Entrenamiento de modelos de YouTube"
    )

    parser.add_argument(
        "--config",
        default="train.conf",
        help="Archivo de configuración"
    )

    parser.add_argument(
        "--model",
        required=True,
        choices=[
            "classification",
            "regression",
            "clustering",
            "recommendation",
            "all"
        ],
        help="Modelo que se desea entrenar"
    )

    args = parser.parse_args()

    config = configparser.ConfigParser()

    ruta_config = ROOT / args.config

    if not config.read(ruta_config):
        raise FileNotFoundError(
            f"No se encontró la configuración: {ruta_config}"
        )

    ruta_datos = ROOT / config.get("general", "data_file")
    carpeta_modelos = ROOT / config.get("general", "models_dir")

    if not ruta_datos.is_file():
        raise FileNotFoundError(
            f"No se encontró el dataset: {ruta_datos}"
        )

    carpeta_modelos.mkdir(parents=True, exist_ok=True)

    funciones = {
        "classification": entrenar_clasificacion,
        "regression": entrenar_regresion,
        "clustering": entrenar_clusterizacion,
        "recommendation": entrenar_recomendacion
    }

    seleccion = (
        list(funciones)
        if args.model == "all"
        else [args.model]
    )

    for nombre in seleccion:
        funciones[nombre](
            ruta_datos, carpeta_modelos, config
        )

    print("\nEntrenamiento finalizado correctamente.")


if __name__ == "__main__":
    main()