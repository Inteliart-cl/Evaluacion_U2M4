"""Analiza el bloque de desarrollo de la base sintética U2M4."""

from pathlib import Path

import altair as alt
import pandas as pd


RAIZ = Path(__file__).resolve().parent
VISCOSIDAD = "viscosidad_mPa_s"


def separar_desarrollo(malta, mosto):
    """Reserva el último 20 % de las maltas con todas sus maceraciones."""
    malta = malta.sort_values("fecha_fin_germinacion")
    corte = int(len(malta) * 0.8)
    malta_desarrollo = malta.iloc[:corte].copy()
    en_desarrollo = mosto["id_lote_malta"].isin(malta_desarrollo["id_lote_malta"])
    mosto_desarrollo = mosto.loc[en_desarrollo].copy()
    fechas_prueba = mosto.loc[~en_desarrollo, "fecha_fin_maceracion"]
    if mosto_desarrollo["fecha_fin_maceracion"].max() >= fechas_prueba.min():
        raise ValueError("Las fechas de desarrollo y prueba se solapan.")
    return malta_desarrollo, mosto_desarrollo


def revisar_calidad(datos, tabla, porcentajes):
    filas = []
    for columna in datos:
        serie = datos[columna]
        invalidos = pd.Series(False, index=datos.index)
        if columna in porcentajes:
            invalidos = serie.notna() & ~serie.between(0, 100)
        filas.append({
            "tabla": tabla,
            "variable": columna,
            "faltantes_originales": int(serie.isna().sum()),
            "invalidos": int(invalidos.sum()),
        })
        datos.loc[invalidos, columna] = float("nan")
    return filas


def main():
    malta = pd.read_csv(RAIZ / "datos/lotes_malta.csv", parse_dates=["fecha_fin_germinacion"])
    mosto = pd.read_csv(RAIZ / "datos/lotes_mosto.csv", parse_dates=["fecha_fin_maceracion"])
    malta_dev, mosto_dev = separar_desarrollo(malta, mosto)
    salida = RAIZ / "resultados" / "exploracion"
    salida.mkdir(parents=True, exist_ok=True)

    calidad = revisar_calidad(malta_dev, "malta", {"humedad_fin_remojo_pct", "friabilidad_malta_pct"})
    calidad += revisar_calidad(mosto_dev, "mosto", {"fraccion_fina_molienda_pct"})
    pd.DataFrame(calidad).to_csv(salida / "calidad.csv", index=False)

    for nombre, datos in (("malta", malta_dev), ("mosto", mosto_dev)):
        numericas = datos.select_dtypes(include="number")
        q1 = numericas.quantile(0.25)
        q3 = numericas.quantile(0.75)
        margen = 1.5 * (q3 - q1)
        fuera = numericas.lt(q1 - margen) | numericas.gt(q3 + margen)
        pd.DataFrame({"limite_inferior": q1 - margen, "limite_superior": q3 + margen,
                      "atipicos": fuera.sum()}).to_csv(salida / f"atipicos_{nombre}.csv", float_format="%.6f")
        numericas.describe().T.assign(mediana=numericas.median()).to_csv(
            salida / f"estadisticas_{nombre}.csv", float_format="%.4f"
        )
        print(f"{nombre}: {len(datos)} filas, {datos.duplicated().sum()} filas duplicadas")

    correlaciones = mosto_dev.select_dtypes(include="number").corr()[VISCOSIDAD].drop(VISCOSIDAD)
    correlaciones.to_csv(salida / "correlaciones_viscosidad.csv", float_format="%.4f")
    print(correlaciones.round(3).to_string())

    histograma = alt.Chart(mosto_dev, title="Distribución de viscosidad").mark_bar().encode(
        x=alt.X(f"{VISCOSIDAD}:Q", bin=alt.Bin(maxbins=20), title="Viscosidad (mPa·s)"),
        y=alt.Y("count():Q", title="Lotes de mosto"),
        tooltip=[alt.Tooltip("count():Q", title="Lotes")],
    )
    dispersion = alt.Chart(mosto_dev, title="Extracto y viscosidad").mark_circle(size=45).encode(
        x=alt.X("extracto_fin_maceracion_plato:Q", title="Extracto (°P)", scale=alt.Scale(zero=False)),
        y=alt.Y(f"{VISCOSIDAD}:Q", title="Viscosidad (mPa·s)", scale=alt.Scale(zero=False)),
        color=alt.Color("familia_receta:N", title="Receta"),
        tooltip=["id_lote_mosto", "familia_receta", "extracto_fin_maceracion_plato", VISCOSIDAD],
    ).interactive()
    termica = alt.Chart(malta_dev, title="Humedad y dispersión térmica").mark_circle(size=45).encode(
        x=alt.X("humedad_fin_remojo_pct:Q", title="Humedad (%)", scale=alt.Scale(zero=False)),
        y=alt.Y("dispersion_termica_lecho_c:Q", title="Dispersión térmica (°C)"),
        tooltip=["id_lote_malta", "humedad_fin_remojo_pct", "dispersion_termica_lecho_c"],
    ).interactive()
    alt.vconcat(*(grafico.properties(width=640, height=260) for grafico in (
        histograma, dispersion, termica
    ))).save(salida / "graficos.html")
    print(f"Prueba reservada: {len(malta) - len(malta_dev)} maltas y {len(mosto) - len(mosto_dev)} maceraciones.")


if __name__ == "__main__":
    main()
