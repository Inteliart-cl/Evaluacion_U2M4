"""Demostración local de la evaluación U2M4 con datos sintéticos."""

import altair as alt
import pandas as pd
import streamlit as st
from joblib import load

from entrenar_viscosidad import IDENTIFICADOR, agregar_perfiles
from explorar_datos import RAIZ, VISCOSIDAD, revisar_calidad


RESULTADOS = RAIZ / "resultados" / "regresion"


@st.cache_resource
def cargar_modelo():
    return load(RESULTADOS / "modelo_viscosidad.joblib")


@st.cache_data
def cargar_datos():
    malta = pd.read_csv(RAIZ / "datos/lotes_malta.csv")
    mosto = pd.read_csv(RAIZ / "datos/lotes_mosto.csv")
    predicciones = pd.read_csv(RESULTADOS / "predicciones_prueba.csv")
    importancia = pd.read_csv(RESULTADOS / "importancia.csv")
    lotes_prueba = mosto[mosto["id_lote_mosto"].isin(predicciones["id_lote_mosto"])].copy()
    return malta, lotes_prueba, predicciones, importancia


def formatear(valor):
    return f"{valor:.4f}".replace(".", ",")


def mostrar_lote(malta, mosto, modelo):
    # Streamlit puede invertir la lista para ajustarla al espacio disponible.
    # Anclarla al campo mantiene las métricas visibles durante la selección.
    st.html("""
        <style>
        @supports (top: anchor(bottom)) {
            .st-key-selector_lote [data-testid="stSelectbox"] div:has(> input[role="combobox"]) {
                anchor-name: --selector-lote;
            }
            [data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="Lote de mosto de la prueba final"]) {
                position-anchor: --selector-lote;
                top: calc(anchor(bottom) + 4px) !important;
                bottom: 0.5rem !important;
                left: anchor(left) !important;
                transform: none !important;
                max-height: 12rem;
            }
            [data-testid="stSelectboxVirtualDropdown"] [role="listbox"][aria-label="Lote de mosto de la prueba final"] {
                max-height: 100%;
            }
        }
        </style>
    """)
    resultados = st.container()
    codigo = st.selectbox("Lote de mosto de la prueba final", mosto["id_lote_mosto"], key="selector_lote")
    lote = mosto.loc[mosto["id_lote_mosto"].eq(codigo)].copy()
    revisar_calidad(lote, "mosto", {"fraccion_fina_molienda_pct"})
    if modelo["agrupador"] is not None:
        malta_lote = malta.loc[malta[IDENTIFICADOR].isin(lote[IDENTIFICADOR])]
        lote = agregar_perfiles(lote, malta_lote, modelo["agrupador"])
        resultados.caption(f"Malta {lote[IDENTIFICADOR].iloc[0]} · {lote['perfil_malteado'].iloc[0]}")

    estimada = modelo["regresor"].predict(lote)[0]
    observada = lote[VISCOSIDAD].iloc[0]
    umbral = modelo["umbral_mPa_s"]
    estimacion, observacion, limite = resultados.columns(3)
    estimacion.metric("Viscosidad estimada", f"{formatear(estimada)} mPa·s")
    observacion.metric("Medición simulada", f"{formatear(observada)} mPa·s")
    limite.metric("Umbral ficticio", f"{formatear(umbral)} mPa·s")
    if estimada >= umbral:
        resultados.warning("La estimación supera o iguala el umbral. El lote se marca para revisión.")
    else:
        resultados.info("La estimación queda bajo el umbral de revisión.")
    if observada >= umbral and estimada < umbral:
        resultados.caption("En este lote, la medición simulada sí alcanza el umbral. Es un caso de viscosidad alta que el modelo dejó pasar.")


def mostrar_resultados(predicciones, importancia, variante):
    datos = predicciones.rename(columns={VISCOSIDAD: "observada", variante: "estimada"})
    limites = datos[["observada", "estimada"]].to_numpy()
    rango = [float(limites.min()) - 0.02, float(limites.max()) + 0.02]
    escala = alt.Scale(domain=rango)
    puntos = alt.Chart(datos).mark_circle(size=65, opacity=0.65, color="#087f75").encode(
        x=alt.X("observada:Q", title="Viscosidad observada (mPa·s)", scale=escala),
        y=alt.Y("estimada:Q", title="Viscosidad estimada (mPa·s)", scale=escala),
        tooltip=["id_lote_mosto", "observada", "estimada"],
    )
    referencia = alt.Chart(pd.DataFrame({"observada": rango, "estimada": rango})).mark_line(
        color="#687681", strokeDash=[5, 4]
    ).encode(x="observada:Q", y="estimada:Q")
    st.subheader("Observadas frente a estimadas")
    st.altair_chart(referencia + puntos, width="stretch")
    st.caption("La línea discontinua indica coincidencia entre observación y estimación.")

    etiquetas = {
        "extracto_fin_maceracion_plato": "Extracto al final de la maceración",
        "familia_receta": "Familia de receta",
        "perfil_malteado": "Perfil de malteado",
        "relacion_agua_grano_l_kg": "Relación agua/grano",
        "fraccion_fina_molienda_pct": "Fracción fina de molienda",
        "temp_media_maceracion_c": "Temperatura media de maceración",
        "duracion_maceracion_min": "Duración de maceración",
    }
    importancia = importancia.assign(variable=importancia["variable"].map(etiquetas))
    barras = alt.Chart(importancia).mark_bar(color="#087f75").encode(
        x=alt.X("aumento_mae_medio:Q", title="Aumento medio del MAE (mPa·s)"),
        y=alt.Y("variable:N", title=None, sort="-x", axis=alt.Axis(labelLimit=260)),
        tooltip=["variable", "aumento_mae_medio", "desviacion"],
    )
    st.subheader("Importancia por permutación")
    st.altair_chart(barras, width="stretch")


def main():
    st.set_page_config(page_title="Viscosidad del mosto", layout="wide")
    st.html("""
        <style>
        [data-testid="stMainBlockContainer"] {
            padding-top: 2rem;
        }
        </style>
    """)
    st.title("Viscosidad del mosto cervecero")
    st.caption("Evaluación U2M4 · Lotes completamente sintéticos")
    try:
        modelo = cargar_modelo()
        malta, mosto, predicciones, importancia = cargar_datos()
    except FileNotFoundError:
        st.error("Faltan las bases o el modelo. Ejecuta generar_datos.py y entrenar_viscosidad.py.")
        st.stop()

    lote, resultados = st.tabs(["Estimar un lote", "Resultados de prueba"])
    with lote:
        mostrar_lote(malta, mosto, modelo)
    with resultados:
        mostrar_resultados(predicciones, importancia, modelo["variante"])


if __name__ == "__main__":
    main()
