"""Compara regresores mediante validación cronológica agrupada por malta."""

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from agrupar_malta import VARIABLES, ajustar_perfiles
from explorar_datos import RAIZ, VISCOSIDAD, revisar_calidad, separar_desarrollo


IDENTIFICADOR = "id_lote_malta"
NUMERICAS = [
    "relacion_agua_grano_l_kg", "fraccion_fina_molienda_pct",
    "temp_media_maceracion_c", "duracion_maceracion_min", "extracto_fin_maceracion_plato",
]
VARIANTES = ("maceracion", "maceracion_y_perfil")


def candidatos():
    yield "Mediana", "-", DummyRegressor(strategy="median")
    yield "Regresion lineal", "alpha=0", LinearRegression()
    for alpha in (0.1, 1.0, 10.0):
        yield "Regresion lineal", f"alpha={alpha:g}", Ridge(alpha=alpha)
    for profundidad in (3, 5, None):
        for hoja in (4, 10):
            configuracion = f"profundidad={profundidad}, hoja={hoja}"
            yield "Arbol", configuracion, DecisionTreeRegressor(
                max_depth=profundidad, min_samples_leaf=hoja, random_state=42
            )
            yield "Random Forest", configuracion, RandomForestRegressor(
                n_estimators=100, max_depth=profundidad, min_samples_leaf=hoja, random_state=42
            )


def preparar_regresor(estimador, nombre, variante):
    numericas = [("imputar", SimpleImputer(strategy="median"))]
    if nombre == "Regresion lineal":
        numericas.append(("escalar", StandardScaler()))
    categorias = ["familia_receta"]
    if variante == VARIANTES[1]:
        categorias.append("perfil_malteado")
    preprocesador = ColumnTransformer([
        ("numericas", Pipeline(numericas), NUMERICAS),
        ("categorias", Pipeline([
            ("imputar", SimpleImputer(strategy="constant", fill_value="Sin registro")),
            ("codificar", OneHotEncoder(handle_unknown="ignore")),
        ]), categorias),
    ])
    return Pipeline([("preprocesar", preprocesador), ("estimar", estimador)])


def agregar_perfiles(mosto, maltas, agrupador):
    entradas = maltas[VARIABLES].copy()
    revisar_calidad(entradas, "malta", {"humedad_fin_remojo_pct"})
    etiquetas = agrupador.predict(entradas)
    perfiles = pd.Series([f"Grupo {i + 1}" for i in etiquetas], index=maltas[IDENTIFICADOR])
    resultado = mosto.assign(perfil_malteado=mosto[IDENTIFICADOR].map(perfiles))
    if resultado["perfil_malteado"].isna().any():
        raise ValueError("Faltan perfiles para las maceraciones de la partición.")
    return resultado


def crear_particiones(malta, mosto):
    particiones = []
    for train, validacion in TimeSeriesSplit(n_splits=4).split(malta):
        maltas_train, maltas_val = malta.iloc[train], malta.iloc[validacion]
        mosto_train = mosto[mosto[IDENTIFICADOR].isin(maltas_train[IDENTIFICADOR])]
        mosto_val = mosto[mosto[IDENTIFICADOR].isin(maltas_val[IDENTIFICADOR])]
        if (set(mosto_train[IDENTIFICADOR]) & set(mosto_val[IDENTIFICADOR])
                or mosto_train["fecha_fin_maceracion"].max() >= mosto_val["fecha_fin_maceracion"].min()):
            raise ValueError("La partición comparte maltas o solapa fechas.")
        agrupador, _ = ajustar_perfiles(maltas_train)
        datos = {
            VARIANTES[0]: (mosto_train, mosto_val),
            VARIANTES[1]: (agregar_perfiles(mosto_train, maltas_train, agrupador),
                           agregar_perfiles(mosto_val, maltas_val, agrupador)),
        }
        particiones.append((datos, agrupador["kmeans"].n_clusters))
    return particiones


def predecir_final(maltas, desarrollo, prueba, resumen, salida):
    agrupador, _ = ajustar_perfiles(maltas[0])
    datos = {
        VARIANTES[0]: (desarrollo, prueba),
        VARIANTES[1]: (agregar_perfiles(desarrollo, maltas[0], agrupador),
                       agregar_perfiles(prueba, maltas[1], agrupador)),
    }
    estimadores = {(nombre, config): modelo for nombre, config, modelo in candidatos()}
    seleccion = resumen.loc[resumen["modelo"] != "Mediana"].drop_duplicates("variante")
    ganador = seleccion.iloc[0]["variante"]
    umbral = desarrollo[VISCOSIDAD].quantile(0.9)
    metricas = []
    predicciones = prueba[["id_lote_mosto", IDENTIFICADOR, VISCOSIDAD]].copy()

    for variante, nombre, config, _ in seleccion.itertuples(index=False, name=None):
        train, test = datos[variante]
        modelo = preparar_regresor(estimadores[nombre, config], nombre, variante)
        modelo.fit(train, train[VISCOSIDAD])
        pred = modelo.predict(test)
        predicciones[variante] = pred
        altos = test[VISCOSIDAD] >= umbral
        metricas.append({
            "variante": variante, "modelo": nombre, "configuracion": config,
            "mae": mean_absolute_error(test[VISCOSIDAD], pred),
            "r2": r2_score(test[VISCOSIDAD], pred),
            "lotes_altos": int(altos.sum()),
            "altos_detectados": int((altos & (pred >= umbral)).sum()),
            "falsas_alertas": int((~altos & (pred >= umbral)).sum()),
        })
        if variante == ganador:
            columnas = NUMERICAS + ["familia_receta"]
            if variante == VARIANTES[1]:
                columnas.append("perfil_malteado")
            importancia = permutation_importance(
                modelo, test[columnas], test[VISCOSIDAD],
                scoring="neg_mean_absolute_error", n_repeats=20, random_state=42,
            )
            pd.DataFrame({
                "variable": columnas, "aumento_mae_medio": importancia.importances_mean,
                "desviacion": importancia.importances_std,
            }).sort_values("aumento_mae_medio", ascending=False).to_csv(
                salida / "importancia.csv", index=False, float_format="%.6f"
            )
            dump({"regresor": modelo, "variante": variante, "umbral_mPa_s": float(umbral),
                  "agrupador": agrupador if variante == VARIANTES[1] else None},
                 salida / "modelo_viscosidad.joblib")

    mediana = desarrollo[VISCOSIDAD].median()
    predicciones["mediana"] = mediana
    pred_base = np.full(len(prueba), mediana)
    metricas.append({
        "variante": "referencia", "modelo": "Mediana", "configuracion": "-",
        "mae": mean_absolute_error(prueba[VISCOSIDAD], pred_base),
        "r2": r2_score(prueba[VISCOSIDAD], pred_base),
        "lotes_altos": int((prueba[VISCOSIDAD] >= umbral).sum()),
        "altos_detectados": 0, "falsas_alertas": 0,
    })
    predicciones.to_csv(salida / "predicciones_prueba.csv", index=False, float_format="%.6f")
    tabla = pd.DataFrame(metricas)
    tabla.to_csv(salida / "prueba_final.csv", index=False, float_format="%.6f")
    print(f"Variante seleccionada por validación: {ganador}. Umbral ficticio: {umbral:.4f} mPa·s.")
    print(tabla.to_string(index=False))


def main():
    malta = pd.read_csv(RAIZ / "datos/lotes_malta.csv", parse_dates=["fecha_fin_germinacion"])
    mosto = pd.read_csv(RAIZ / "datos/lotes_mosto.csv", parse_dates=["fecha_fin_maceracion"])
    revisar_calidad(mosto, "mosto", {"fraccion_fina_molienda_pct"})
    malta_dev, desarrollo = separar_desarrollo(malta, mosto)
    malta_prueba = malta.loc[~malta[IDENTIFICADOR].isin(malta_dev[IDENTIFICADOR])]
    prueba = mosto.loc[~mosto[IDENTIFICADOR].isin(malta_dev[IDENTIFICADOR])]
    filas = []
    for numero, (datos, k) in enumerate(crear_particiones(malta_dev, desarrollo), 1):
        for variante, (train, validacion) in datos.items():
            for nombre, config, estimador in candidatos():
                modelo = preparar_regresor(estimador, nombre, variante)
                modelo.fit(train, train[VISCOSIDAD])
                filas.append({
                    "ronda": numero, "variante": variante, "modelo": nombre,
                    "configuracion": config, "k": k if variante == VARIANTES[1] else None,
                    "mae": mean_absolute_error(validacion[VISCOSIDAD], modelo.predict(validacion)),
                })

    salida = RAIZ / "resultados" / "regresion"
    salida.mkdir(parents=True, exist_ok=True)
    detalle = pd.DataFrame(filas)
    detalle.to_csv(salida / "validacion_rondas.csv", index=False, float_format="%.6f")
    resumen = (detalle.groupby(["variante", "modelo", "configuracion"], as_index=False)["mae"]
               .mean().sort_values("mae", kind="stable"))
    resumen.to_csv(salida / "validacion_resumen.csv", index=False, float_format="%.6f")
    print(resumen.drop_duplicates(["variante", "modelo"]).to_string(index=False))
    predecir_final((malta_dev, malta_prueba), desarrollo, prueba, resumen, salida)


if __name__ == "__main__":
    main()
