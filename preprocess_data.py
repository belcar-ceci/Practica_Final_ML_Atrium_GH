
# Práctica Final - Machine Learning
# Preprocesamiento del dataset YouTube Trending Videos

import argparse
import json
from pathlib import Path

import pandas as pd


def preprocess_data(input_dir, output_file):
    """Unifica y prepara los datos de las regiones de YouTube."""

    ruta_origen = Path(input_dir)
    ruta_destino = Path(output_file)

    archivos_csv = sorted(ruta_origen.glob("*videos.csv"))

    if not archivos_csv:
        raise FileNotFoundError("No se encontraron archivos CSV.")

    datos_regiones = []

    for archivo in archivos_csv:

        region = archivo.name[:2]
        ruta_json = ruta_origen / f"{region}_category_id.json"

        # Cargar los nombres de las categorías
        with open(ruta_json, encoding="utf-8") as f:
            categorias_json = json.load(f)

        mapa_categorias = {
            int(item["id"]): item["snippet"]["title"]
            for item in categorias_json["items"]
        }

        # Leer los datos de la región
        try:
            df = pd.read_csv(archivo, encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(archivo, encoding="latin-1")

        # Añadir región y nombre de categoría
        df["region"] = region
        df["category_name"] = df["category_id"].map(
            mapa_categorias
        )

        # Completar las descripciones ausentes
        df["description"] = df["description"].fillna("")

        datos_regiones.append(df)

    # Unificar todas las regiones
    df_final = pd.concat(datos_regiones, ignore_index=True)

    registros_originales = len(df_final)

    # Eliminar únicamente los duplicados exactos
    df_final = df_final.drop_duplicates().reset_index(drop=True)

    duplicados_eliminados = registros_originales - len(df_final)

    # Guardar el dataset preparado
    ruta_destino.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_csv(ruta_destino, index=False, encoding="utf-8")

    print("Preprocesamiento completado.")
    print("Regiones procesadas:", len(archivos_csv))
    print("Registros originales:", registros_originales)
    print("Duplicados exactos eliminados:", duplicados_eliminados)
    print("Registros finales:", len(df_final))
    print("Categorías sin correspondencia:",
          df_final["category_name"].isna().sum())
    print("Archivo generado:", ruta_destino)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Preprocesamiento de datos de YouTube"
    )

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    preprocess_data(args.input, args.output)
