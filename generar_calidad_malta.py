"""Simula datos por lote de malta para el ensayo de viscosidad."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent
ARCHIVO_DATOS = RAIZ / "datos" / "calidad_malta.csv"
LOTE = "id_lote_malta"
FECHA = "fecha_fin_germinacion"
OBJETIVO = "viscosidad_ensayo_cP"
LIMITE_CP = 1.60
HUMEDAD = "humedad_fin_remojo_pct"
OXIGENO = "oxigeno_disuelto_remojo_humedo_mg_l"
CO2 = "co2_extraccion_remojo_seco_pct_vol"


def simular_calidad_malta(semilla, cantidad=240):
    """Genera un ensayo de laboratorio sintético por lote, con secado comparable."""
    rng = np.random.default_rng(semilla)
    hidratacion = rng.normal(size=cantidad)
    remojo = 40 - 1.5 * hidratacion + rng.normal(0, 2.2, cantidad)
    humedad = 44 + 0.85 * hidratacion + rng.normal(0, 0.48, cantidad)
    germinacion = 96 - 1.8 * hidratacion + rng.normal(0, 4.0, cantidad)
    temperatura = np.clip(rng.normal(16, 0.65, cantidad), 14, 18)
    dispersion = rng.lognormal(np.log(1.50), 0.27, cantidad)
    # Secuencia propia para conservar las demás variables y los errores de registro.
    rng_oxigeno = np.random.default_rng(np.random.SeedSequence(semilla, spawn_key=(1,)))
    oxigeno = np.clip(rng_oxigeno.normal(5.2, 1.15, cantidad), 1.0, 8.5)
    rng_co2 = np.random.default_rng(np.random.SeedSequence(semilla, spawn_key=(2,)))
    co2 = np.clip(rng_co2.normal(0.30, 0.12, cantidad), 0.04, 0.80)

    # Supuestos del ejercicio. Los coeficientes y el ruido no representan una planta real.
    variacion_no_observada = rng.normal(0, 0.026, cantidad)
    viscosidad = (
        1.57 - 0.030 * (humedad - 44) - 0.0017 * (remojo - 40)
        - 0.0022 * (germinacion - 96) + 0.019 * (temperatura - 16) ** 2
        + 0.042 * (dispersion - 1.50) + 0.008 * (5.2 - oxigeno)
        + 0.040 * (co2 - 0.30)
        + variacion_no_observada
    )
    datos = pd.DataFrame({
        LOTE: [f"MAL-{semilla}-{i:03d}" for i in range(1, cantidad + 1)],
        FECHA: pd.date_range("2024-01-01", periods=cantidad, freq="3D"),
        "duracion_remojo_h": remojo,
        HUMEDAD: humedad,
        OXIGENO: oxigeno,
        CO2: co2,
        "duracion_germinacion_h": germinacion,
        "temp_media_lecho_c": temperatura,
        "dispersion_termica_lecho_c": dispersion,
        OBJETIVO: viscosidad,
    })
    numericas = datos.select_dtypes(include="number").columns
    datos[numericas] = datos[numericas].round(4)

    # Los errores de captura afectan las entradas registradas después de simular el ensayo.
    filas = rng.permutation(cantidad)
    faltantes = cantidad // 30
    datos.loc[filas[:faltantes], HUMEDAD] = np.nan
    datos.loc[filas[faltantes:faltantes + 2], HUMEDAD] = 110
    datos.loc[filas[faltantes + 2:2 * faltantes + 2], "temp_media_lecho_c"] = np.nan
    datos.loc[rng_oxigeno.choice(cantidad, size=cantidad // 48, replace=False), OXIGENO] = np.nan
    datos.loc[rng_co2.choice(cantidad, size=cantidad // 48, replace=False), CO2] = np.nan
    return datos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semilla", type=int, default=42)
    args = parser.parse_args()
    datos = simular_calidad_malta(args.semilla)
    ARCHIVO_DATOS.parent.mkdir(parents=True, exist_ok=True)
    datos.to_csv(ARCHIVO_DATOS, index=False, float_format="%.4f", date_format="%Y-%m-%d")
    print(f"{len(datos)} lotes sintéticos guardados en {ARCHIVO_DATOS}")


if __name__ == "__main__":
    main()
