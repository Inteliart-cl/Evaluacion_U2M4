"""Compara perfiles de malteado con K-means en el bloque de desarrollo."""

import altair as alt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from explorar_datos import RAIZ, revisar_calidad, separar_desarrollo


VARIABLES = [
    "duracion_remojo_h",
    "humedad_fin_remojo_pct",
    "duracion_germinacion_h",
    "temp_media_lecho_c",
    "dispersion_termica_lecho_c",
]
ENSAYOS = ["friabilidad_malta_pct", "beta_glucanos_mosto_ensayo_mg_l"]


def ajustar_perfiles(malta):
    """Ajusta el preprocesamiento y elige k con las maltas recibidas."""
    entradas = malta[VARIABLES].copy()
    revisar_calidad(entradas, "malta", {"humedad_fin_remojo_pct"})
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


def main():
    malta = pd.read_csv(RAIZ / "datos/lotes_malta.csv", parse_dates=["fecha_fin_germinacion"])
    mosto = pd.read_csv(RAIZ / "datos/lotes_mosto.csv", parse_dates=["fecha_fin_maceracion"])
    desarrollo, _ = separar_desarrollo(malta, mosto)
    modelo, comparacion = ajustar_perfiles(desarrollo)
    revisar_calidad(desarrollo, "malta", {"humedad_fin_remojo_pct"})
    desarrollo["perfil_malteado"] = ["Grupo " + str(i + 1) for i in modelo["kmeans"].labels_]

    grupos = desarrollo.groupby("perfil_malteado")
    resumen = grupos[VARIABLES + ENSAYOS].mean()
    resumen.insert(0, "lotes", grupos.size())
    salida = RAIZ / "resultados" / "agrupamiento"
    salida.mkdir(parents=True, exist_ok=True)
    comparacion.to_csv(salida / "silhouette.csv", index=False, float_format="%.4f")
    resumen.to_csv(salida / "perfiles.csv", float_format="%.4f")
    desarrollo[["id_lote_malta", "perfil_malteado"]].to_csv(salida / "asignaciones.csv", index=False)

    grafico = alt.Chart(desarrollo, title="Perfiles de malteado en el bloque de desarrollo").mark_circle(size=65).encode(
        x=alt.X("humedad_fin_remojo_pct:Q", title="Humedad al final del remojo (%)", scale=alt.Scale(zero=False)),
        y=alt.Y("dispersion_termica_lecho_c:Q", title="Dispersión térmica del lecho (°C)"),
        color=alt.Color("perfil_malteado:N", title="Perfil"),
        tooltip=["id_lote_malta", "perfil_malteado", "humedad_fin_remojo_pct", "dispersion_termica_lecho_c"],
    ).properties(width=720, height=420).interactive()
    grafico.save(salida / "perfiles.html")
    print(comparacion.round(4).to_string(index=False))
    print(resumen.round(2).to_string())


if __name__ == "__main__":
    main()
