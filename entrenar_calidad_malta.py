"""Entrena y evalúa la predicción de viscosidad de laboratorio de la malta."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from generar_calidad_malta import (
    ARCHIVO_DATOS, CO2, FECHA, HUMEDAD, LIMITE_CP, LOTE, OBJETIVO, OXIGENO, RAIZ, simular_calidad_malta,
)
from perfiles_malteado import VARIABLES, ajustar_perfiles


SALIDA = RAIZ / "resultados" / "calidad_malta"
MODELO = SALIDA / "modelo_calidad_malta.joblib"
ETIQUETAS = dict(zip(VARIABLES, (
    "Duración del remojo", "Humedad final del remojo", "Oxígeno disuelto en remojo húmedo",
    "CO₂ en extracción durante remojo seco",
    "Duración de la germinación",
    "Temperatura media del lecho", "Dispersión térmica del lecho",
), strict=True))


def preparar_entradas(datos):
    entradas = datos[VARIABLES].replace([np.inf, -np.inf], np.nan).copy()
    for variable in (HUMEDAD, CO2):
        entradas[variable] = entradas[variable].where(entradas[variable].between(0, 100))
    for variable in ("duracion_remojo_h", "duracion_germinacion_h"):
        entradas[variable] = entradas[variable].where(entradas[variable] > 0)
    for variable in ("dispersion_termica_lecho_c", OXIGENO):
        entradas[variable] = entradas[variable].where(entradas[variable] >= 0)
    return entradas


def separar_lotes(datos):
    if datos[LOTE].isna().any() or datos[LOTE].duplicated().any():
        raise ValueError("Se requiere un identificador único por lote de malta.")
    if datos[FECHA].isna().any() or not (np.isfinite(datos[OBJETIVO]) & datos[OBJETIVO].gt(0)).all():
        raise ValueError("Cada lote requiere fecha y un resultado de ensayo válido.")
    fechas = sorted(datos[FECHA].unique())
    if len(fechas) < 10:
        raise ValueError("Se requieren al menos diez fechas para la validación cronológica.")
    corte = fechas[int(len(fechas) * 0.8)]
    ordenados = datos.sort_values([FECHA, LOTE]).reset_index(drop=True)
    return ordenados[ordenados[FECHA] < corte], ordenados[ordenados[FECHA] >= corte]


def validar_modelos(x, y, fechas):
    fechas_unicas = fechas.drop_duplicates().to_numpy()
    rondas = [
        (np.flatnonzero(fechas.isin(fechas_unicas[train])), np.flatnonzero(fechas.isin(fechas_unicas[val])))
        for train, val in TimeSeriesSplit(n_splits=4).split(fechas_unicas)
    ]
    candidatos = [
        ("Mediana de referencia", make_pipeline(DummyRegressor(strategy="median")), {}),
        ("Ridge", make_pipeline(SimpleImputer(), StandardScaler(),
                               PolynomialFeatures(include_bias=False), Ridge()),
         {"polynomialfeatures__degree": [1, 2], "ridge__alpha": [0.1, 1, 10]}),
        ("Árbol de decisión", make_pipeline(SimpleImputer(), DecisionTreeRegressor(random_state=42)),
         {"decisiontreeregressor__max_depth": [2, 4, 6], "decisiontreeregressor__min_samples_leaf": [4, 10]}),
        ("Bosque aleatorio", make_pipeline(SimpleImputer(), RandomForestRegressor(
            n_estimators=80, random_state=42
        )), {"randomforestregressor__max_depth": [3, 6, None], "randomforestregressor__min_samples_leaf": [3, 8]}),
    ]
    filas = []
    ajustes = {}
    for nombre, estimador, parametros in candidatos:
        busqueda = GridSearchCV(estimador, parametros, cv=rondas, scoring="neg_mean_absolute_error", error_score="raise")
        busqueda.fit(x, y)
        ajustes[nombre] = busqueda.best_estimator_
        for i, config in enumerate(busqueda.cv_results_["params"]):
            filas.append({
                "Modelo": nombre,
                "Configuración": ", ".join(f"{k.split('__')[-1]}={v}" for k, v in config.items()) or "Mediana",
                "MAE validación (cP)": -float(busqueda.cv_results_["mean_test_score"][i]),
                **{f"Ronda {j + 1} (cP)": -float(busqueda.cv_results_[f"split{j}_test_score"][i])
                   for j in range(len(rondas))},
            })
    tabla = pd.DataFrame(filas).sort_values("MAE validación (cP)").reset_index(drop=True)
    ganador = tabla.loc[~tabla["Modelo"].eq("Mediana de referencia"), "Modelo"].iloc[0]
    return ganador, ajustes[ganador], ajustes["Mediana de referencia"], tabla


def medir(y, pred, pred_base, muestra):
    alto = y >= LIMITE_CP
    alerta = pred >= LIMITE_CP
    return {
        "Muestra": muestra,
        "Lotes": len(y),
        "MAE (cP)": mean_absolute_error(y, pred),
        "MAE mediana (cP)": mean_absolute_error(y, pred_base),
        "R²": r2_score(y, pred),
        "En o sobre el límite": int(alto.sum()),
        "Detectados": int((alto & alerta).sum()),
        "Casos altos omitidos": int((alto & ~alerta).sum()),
        "Falsas alertas": int((~alto & alerta).sum()),
    }


def resumir_desarrollo(desarrollo, x):
    numericas = x.assign(**{OBJETIVO: desarrollo[OBJETIVO]})
    q1, q3 = numericas.quantile(0.25), numericas.quantile(0.75)
    iqr = q3 - q1
    tabla = numericas.describe().T.rename(columns={"mean": "Media", "std": "Desviación estándar", "50%": "Mediana"})
    tabla["Faltantes de registro"] = desarrollo[numericas.columns].isna().sum()
    tabla["Inválidos tratados como faltantes"] = numericas.isna().sum() - tabla["Faltantes de registro"]
    tabla["Atípicos Tukey"] = (numericas.lt(q1 - 1.5 * iqr) | numericas.gt(q3 + 1.5 * iqr)).sum()
    tabla["Límite inferior Tukey"] = q1 - 1.5 * iqr
    tabla["Límite superior Tukey"] = q3 + 1.5 * iqr
    tabla["Correlación con viscosidad"] = numericas.corr()[OBJETIVO]
    return tabla.reset_index(names="Variable")


def inspeccionar_dataset(datos):
    """Registra la estructura y calidad inicial de toda la base, antes de limpiar."""
    return pd.DataFrame({
        "Columna": datos.columns,
        "Tipo de dato": [str(datos[col].dtype) for col in datos],
        "Filas": len(datos),
        "Valores presentes": datos.notna().sum().to_numpy(),
        "Valores faltantes": datos.isna().sum().to_numpy(),
        "Valores distintos": datos.nunique(dropna=True).to_numpy(),
        "Filas duplicadas completas": int(datos.duplicated().sum()),
        "Identificadores de lote repetidos": int(datos[LOTE].duplicated().sum()),
    })


def entrenar(datos):
    desarrollo, prueba = separar_lotes(datos)
    x = preparar_entradas(desarrollo)
    y = desarrollo[OBJETIVO]
    x_prueba = preparar_entradas(prueba)
    nueva = simular_calidad_malta(2027)
    if set(nueva[LOTE]) & set(datos[LOTE]):
        nueva = simular_calidad_malta(2028)
    x_nueva = preparar_entradas(nueva)
    ganador, modelo, mediana, validacion = validar_modelos(x, y, desarrollo[FECHA])
    pred_prueba, pred_nueva = modelo.predict(x_prueba), modelo.predict(x_nueva)
    metricas = pd.DataFrame([
        medir(prueba[OBJETIVO], pred_prueba, mediana.predict(x_prueba), "Prueba cronológica"),
        medir(nueva[OBJETIVO], pred_nueva, mediana.predict(x_nueva), "Simulación independiente"),
    ])

    aportes = []
    for variable in VARIABLES:
        restantes = [col for col in VARIABLES if col != variable]
        reducido = clone(modelo).fit(x[restantes], y)
        aportes.append({
            "Parámetro": ETIQUETAS[variable],
            "Aumento del MAE en prueba (cP)": (
                mean_absolute_error(prueba[OBJETIVO], reducido.predict(x_prueba[restantes]))
                - metricas.loc[0, "MAE (cP)"]
            ),
            "Aumento del MAE en muestra nueva (cP)": (
                mean_absolute_error(nueva[OBJETIVO], reducido.predict(x_nueva[restantes]))
                - metricas.loc[1, "MAE (cP)"]
            ),
        })
    importancia = pd.DataFrame(aportes).sort_values("Aumento del MAE en muestra nueva (cP)", ascending=False)
    agrupador, silhouette = ajustar_perfiles(x)
    perfiles = x.assign(Viscosidad=y, Perfil=agrupador["kmeans"].labels_ + 1)
    grupos = perfiles.groupby("Perfil")
    resumen_perfiles = grupos.mean().rename(columns=ETIQUETAS)
    resumen_perfiles.insert(0, "Lotes", grupos.size())
    return {
        "modelo": modelo,
        "nombre_modelo": ganador,
        "limite": LIMITE_CP,
        "rangos": x.agg(["min", "max"]),
        "desarrollo": x.assign(**{OBJETIVO: y}),
        "lotes_prueba": prueba[[LOTE, FECHA, OBJETIVO]].join(x_prueba).assign(estimada=pred_prueba),
        "validacion": validacion,
        "metricas": metricas,
        "importancia": importancia,
        "exploracion": resumir_desarrollo(desarrollo, x),
        "inspeccion_dataset": inspeccionar_dataset(datos),
        "perfiles": resumen_perfiles.reset_index(),
        "silhouette": silhouette,
        "lotes_desarrollo": len(desarrollo),
        "fecha_corte": prueba[FECHA].min().date().isoformat(),
        "semilla_adicional": int(nueva[LOTE].iloc[0].split("-")[1]),
    }


def main():
    contenido = ARCHIVO_DATOS.read_bytes()
    datos = pd.read_csv(BytesIO(contenido), parse_dates=[FECHA])
    resultados = entrenar(datos)
    resultados["sha256_datos"] = sha256(contenido).hexdigest()
    SALIDA.mkdir(parents=True, exist_ok=True)
    tablas = ("lotes_prueba", "validacion", "metricas", "importancia", "exploracion",
              "inspeccion_dataset", "perfiles", "silhouette")
    with TemporaryDirectory(dir=SALIDA) as temporal:
        trabajo = Path(temporal)
        for nombre in tablas:
            resultados[nombre].to_csv(trabajo / f"{nombre}.csv", index=False, float_format="%.8f")
        dump(resultados, trabajo / MODELO.name, compress=3)
        for nombre in tablas:
            (trabajo / f"{nombre}.csv").replace(SALIDA / f"{nombre}.csv")
        (trabajo / MODELO.name).replace(MODELO)
    print(resultados["nombre_modelo"])
    print(resultados["metricas"].round(4).to_string(index=False))
    print(resultados["importancia"].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
