"""Aplicación de evaluación temprana de viscosidad por lote de malta."""

from hashlib import sha256

import altair as alt
import pandas as pd
import streamlit as st
from joblib import load

from entrenar_calidad_malta import ETIQUETAS, MODELO
from generar_calidad_malta import ARCHIVO_DATOS, FECHA, LOTE, OBJETIVO
from simular_remojo import decimal, formatear_parametro, mostrar_simulacion


@st.cache_resource
def cargar_resultados(version_modelo):
    datos = load(MODELO)
    if sha256(ARCHIVO_DATOS.read_bytes()).hexdigest() != datos["sha256_datos"]:
        raise ValueError("La base cambió. Ejecuta entrenar_calidad_malta.py para actualizar el modelo.")
    return datos


def presentar_lote(lote, limite):
    registro = lote.iloc[0]
    estimada = registro["estimada"]
    medida = registro[OBJETIVO]
    primera, segunda, tercera = st.columns(3)
    primera.metric("Viscosidad estimada", f"{decimal(estimada, 4)} cP")
    segunda.metric("Ensayo simulado después del secado", f"{decimal(medida, 4)} cP")
    distancia = estimada - limite
    posicion = "por debajo" if distancia < 0 else "por encima"
    diferencia = f"{decimal(abs(distancia), 4)} cP"
    tercera.metric("Distancia estimada al límite", diferencia,
                   delta=posicion if distancia else "En el límite", delta_color="off")

    if estimada >= limite:
        st.warning("Priorizar ensayo. La estimación alcanza o supera 1,60 cP.")
    else:
        st.info("La estimación está bajo 1,60 cP. El resultado de laboratorio confirma la condición del lote.")
    if estimada < limite <= medida:
        st.warning("En esta prueba simulada, el modelo omitió un lote cuyo ensayo alcanzó o superó el límite.")

    medidas = pd.DataFrame([
        (nombre, "Sin registro válido" if pd.isna(registro[col]) else formatear_parametro(col, registro[col]))
        for col, nombre in ETIQUETAS.items()
    ], columns=["Medición antes del secado", "Valor del lote"])
    st.dataframe(medidas, hide_index=True)


def presentar_prueba(datos):
    st.subheader("Desempeño del modelo")
    st.caption(
        f"{datos['nombre_modelo']} · {datos['lotes_desarrollo']} lotes de desarrollo · "
        f"Prueba a partir de {datos['fecha_corte']}"
    )
    st.dataframe(datos["metricas"].round(4), hide_index=True)
    cronologica = datos["metricas"].iloc[0]
    st.caption(
        f"El modelo detectó {cronologica['Detectados']} de "
        f"{cronologica['En o sobre el límite']} lotes altos en la prueba cronológica."
    )
    st.caption("La segunda prueba usa lotes nuevos generados con una semilla independiente y los mismos supuestos sintéticos.")

    lotes = datos["lotes_prueba"]
    escala = alt.Scale(domain=[
        min(lotes[OBJETIVO].min(), lotes["estimada"].min()) - 0.01,
        max(lotes[OBJETIVO].max(), lotes["estimada"].max()) + 0.01,
    ])
    puntos = alt.Chart(lotes).mark_circle(size=65, opacity=0.72, color="#087f75").encode(
        x=alt.X(f"{OBJETIVO}:Q", title="Ensayo simulado (cP)", scale=escala),
        y=alt.Y("estimada:Q", title="Viscosidad estimada (cP)", scale=escala),
        tooltip=[LOTE, OBJETIVO, "estimada"],
    )
    referencias = pd.DataFrame({"límite": [datos["limite"]]})
    corte = alt.Chart(referencias).mark_rule(strokeDash=[4, 4], color="#99631a")
    st.altair_chart(
        puntos + corte.encode(x="límite:Q") + corte.encode(y="límite:Q"),
        width="stretch",
    )
    st.caption("Las líneas indican el criterio de revisión de 1,60 cP.")

    st.subheader("Aporte de cada parámetro")
    st.caption("Un mayor aumento del MAE indica que retirar esa entrada y reajustar empeoró el pronóstico.")
    st.dataframe(datos["importancia"].round(5), hide_index=True)
    with st.expander("Configuraciones y rondas de validación"):
        st.dataframe(datos["validacion"].round(5), hide_index=True)


def presentar_datos(datos):
    st.subheader("Exploración del bloque de desarrollo")
    columnas = {**ETIQUETAS, OBJETIVO: "Viscosidad de ensayo (cP)"}
    tabla = datos["exploracion"].copy()
    tabla["Variable"] = tabla["Variable"].map(columnas)
    st.dataframe(tabla.round(4), hide_index=True)
    histograma = alt.Chart(datos["desarrollo"]).mark_bar(color="#087f75").encode(
        x=alt.X(f"{OBJETIVO}:Q", bin=alt.Bin(maxbins=22), title="Viscosidad de ensayo (cP)"),
        y=alt.Y("count():Q", title="Lotes"),
    )
    st.altair_chart(histograma, width="stretch")
    variable = st.selectbox("Comparar con la viscosidad", list(ETIQUETAS), format_func=ETIQUETAS.get)
    relacion = alt.Chart(datos["desarrollo"].dropna(subset=[variable])).mark_circle(
        size=45, color="#087f75", opacity=0.65,
    ).encode(
        x=alt.X(f"{variable}:Q", title=ETIQUETAS[variable], scale=alt.Scale(zero=False)),
        y=alt.Y(f"{OBJETIVO}:Q", title="Viscosidad de ensayo (cP)", scale=alt.Scale(zero=False)),
        tooltip=[variable, OBJETIVO],
    )
    st.altair_chart(relacion, width="stretch")

    st.subheader("Perfiles de remojo y germinación")
    st.caption("K-means agrupa los lotes por sus mediciones de proceso. La viscosidad se resume después de formar los grupos.")
    st.dataframe(datos["perfiles"].round(4), hide_index=True)
    with st.expander("Comparación por Silhouette"):
        st.dataframe(datos["silhouette"].round(4), hide_index=True)


def main():
    st.set_page_config(page_title="Calidad de la malta por viscosidad", layout="wide")
    st.title("Calidad de la malta por viscosidad")
    st.caption(
        "Estimación antes del secado · Mosto de ensayo por maceración isotérmica a 65 °C · Resultado referido a 8,6 °P"
    )
    st.info(
        "Demostración con datos sintéticos. La referencia de 1,60 cP para malta clara de cebada "
        "sirve para priorizar ensayos."
    )
    try:
        version = (MODELO.stat().st_mtime_ns, ARCHIVO_DATOS.stat().st_mtime_ns)
        datos = cargar_resultados(version)
    except FileNotFoundError:
        st.error("Ejecuta generar_calidad_malta.py y entrenar_calidad_malta.py para preparar la aplicación.")
        st.stop()
    except ValueError as error:
        st.error(str(error))
        st.stop()

    lotes_prueba = datos["lotes_prueba"]
    codigo = st.selectbox("Lote de malta para evaluar", lotes_prueba[LOTE])
    lote = lotes_prueba.loc[lotes_prueba[LOTE].eq(codigo)]
    st.caption(f"Fin de germinación: {lote[FECHA].iloc[0]:%d-%m-%Y}")

    evaluacion, simulacion, prueba, exploracion = st.tabs([
        "Evaluar un lote", "Simular cambios", "Resultados de prueba", "Datos y perfiles",
    ])
    with evaluacion:
        presentar_lote(lote, datos["limite"])
    with simulacion:
        mostrar_simulacion(lote, datos)
    with prueba:
        presentar_prueba(datos)
    with exploracion:
        presentar_datos(datos)


if __name__ == "__main__":
    main()
