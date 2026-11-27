"""Formación de perfiles de remojo y germinación por K-means."""

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from generar_calidad_malta import CO2, OXIGENO


VARIABLES = [
    "duracion_remojo_h",
    "humedad_fin_remojo_pct",
    OXIGENO,
    CO2,
    "duracion_germinacion_h",
    "temp_media_lecho_c",
    "dispersion_termica_lecho_c",
]


def ajustar_perfiles(malta):
    """Ajusta el preprocesamiento y compara dos, tres y cuatro grupos."""
    entradas = malta[VARIABLES].copy()
    humedad = "humedad_fin_remojo_pct"
    entradas[humedad] = entradas[humedad].where(entradas[humedad].between(0, 100))
    preparacion = Pipeline([
        ("imputar", SimpleImputer(strategy="median")),
        ("escalar", StandardScaler()),
    ])
    escaladas = preparacion.fit_transform(entradas)
    resultados = []
    modelos = {}
    with threadpool_limits(limits=1):
        for k in (2, 3, 4):
            modelo = KMeans(n_clusters=k, n_init=20, random_state=42).fit(escaladas)
            modelos[k] = modelo
            resultados.append({"k": k, "silhouette": silhouette_score(escaladas, modelo.labels_)})

    comparacion = pd.DataFrame(resultados)
    elegido = int(comparacion.loc[comparacion["silhouette"].idxmax(), "k"])
    return Pipeline([*preparacion.steps, ("kmeans", modelos[elegido])]), comparacion
