# Práctica Final - Machine Learning

## 1. Descripción del proyecto

Esta práctica utiliza el dataset YouTube Trending Videos para resolver cuatro problemas de Machine Learning:

- **Clasificación:** predecir la categoría de un vídeo.
- **Regresión:** estimar el número de likes.
- **Clusterización:** agrupar vídeos según sus visualizaciones e interacciones.
- **Recomendación:** encontrar vídeos con contenido similar.

Se han probado y comparado diferentes algoritmos para seleccionar los modelos más adecuados entre los evaluados.

## 2. Herramientas utilizadas

El proyecto está desarrollado en Python 3.12 utilizando principalmente:

- Pandas y NumPy para preparar los datos.
- Scikit-learn para entrenar y evaluar los modelos.
- Matplotlib y Seaborn para las visualizaciones.
- Jupyter para el análisis exploratorio.

Las bibliotecas se pueden instalar con:

`python -m pip install -r requirements.txt`

## 3. Estructura del proyecto

- `exploratory_analysis.ipynb`: análisis de datos, comparación de algoritmos y resultados.
- `preprocess_data.py`: limpieza y unificación de los datos.
- `train_models.py`: entrenamiento de los cuatro modelos.
- `inference_model.py`: predicciones utilizando modelos guardados.
- `train.conf`: parámetros de configuración.
- `models/`: clases Python de los cuatro modelos.
- `saved_models/`: modelos entrenados.
- `data/raw/youtube/`: archivos CSV y JSON originales.
- `data/processed/`: dataset procesado.
- `data/test/`: archivos de entrada utilizados en las pruebas.

## 4. Preparación de los datos

Los datos originales corresponden a diez regiones y contienen 375.942 registros.

Durante el preprocesamiento se unifican los CSV, se relacionan las categorías con sus respectivos JSON, se completan las descripciones ausentes y se eliminan duplicados exactos.

El resultado inicial contiene 363.372 registros.

Para ejecutar el preprocesamiento:

`python preprocess_data.py --input data/raw/youtube --output data/processed/youtube_clean.csv`

## 5. Modelos seleccionados

| Problema | Modelo |
|---|---|
| Clasificación | TF-IDF y SVM lineal |
| Regresión | Random Forest Regressor |
| Clusterización | K-Means |
| Recomendación | TF-IDF por caracteres y KNN |

En clusterización también se aplicó PCA para visualizar los grupos y comparar su relación con las categorías originales.

## 6. Entrenamiento

El script `train_models.py` lee los parámetros de `train.conf`.

Para entrenar todos los modelos:

`python train_models.py --config train.conf --model all`

También se puede entrenar un modelo individual utilizando las opciones `classification`, `regression`, `clustering` o `recommendation`.

Los modelos se guardan en la carpeta `saved_models/`.

## 7. Inferencia

El script `inference_model.py` permite utilizar un modelo guardado sin volver a entrenarlo.

Recibe tres argumentos:

- `--model`: tipo de modelo.
- `--weights`: archivo del modelo entrenado.
- `--input`: archivo CSV con los datos de entrada.

Ejemplo de clasificación:

`python inference_model.py --model classification --weights saved_models/svm_classifier.pkl --input data/test/classification_input.csv`

Los otros modelos se ejecutan con sus respectivos archivos `.pkl` y CSV de entrada.

## 8. Evaluación de los modelos

En el notebook `exploratory_analysis.ipynb` se documentan los experimentos, las métricas y los criterios utilizados para seleccionar los modelos.

Los resultados finales de clasificación y regresión se obtuvieron utilizando conjuntos de prueba reservados.

Para clusterización se compararon diferentes valores de K, así como K-Means y Agglomerative Clustering.

El recomendador se evaluó comparando diferentes representaciones TF-IDF y revisando las coincidencias de categoría de los vídeos recomendados.

## 9. Guardado y recuperación

Las cuatro clases incluyen los métodos:

- `__init__()`
- `fit()`
- `predict()`
- `save()`
- `load()`

Se comprobó que los modelos podían guardarse, cargarse y producir los mismos resultados sin volver a entrenarlos.

Los archivos `pickle` deben cargarse únicamente si proceden de fuentes de confianza.

## 10. Ejercicios opcionales

También se realizaron dos ejercicios adicionales para ampliar el análisis.

### Clasificación de comentarios y valoraciones deshabilitados

Se utilizaron modelos de regresión logística para predecir si los comentarios o las valoraciones de un vídeo estaban deshabilitados.

Como había pocos ejemplos de vídeos deshabilitados, se probaron modelos con clases equilibradas y diferentes umbrales de probabilidad.

Resultados finales:

| Variable | Precision | Recall | F1 |
|---|---:|---:|---:|
| Comentarios deshabilitados | 0,5973 | 0,3853 | 0,4684 |
| Valoraciones deshabilitadas | 0,4593 | 0,2868 | 0,3531 |

Los resultados muestran que el modelo puede identificar parte de los casos minoritarios, aunque todavía deja vídeos sin detectar.

### Predicción de la ratio likes/dislikes

Se compararon regresión lineal, Random Forest y Random Forest con transformación logarítmica.

Se seleccionó Random Forest con logaritmo porque obtuvo el menor MAE durante la validación.

En la evaluación final se obtuvieron:

- MAE: 27,47
- RMSE: 65,71
- R²: 0,0014

Aunque el modelo mejoró los resultados de la predicción basada en la mediana, su capacidad para explicar las diferencias entre las ratios fue limitada.

Los experimentos y sus resultados están documentados en el notebook `exploratory_analysis.ipynb`.
