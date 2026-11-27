"""Genera dos tablas ficticias para la evaluación U2M4."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def simular_lotes(semilla):
    rng = np.random.default_rng(semilla)
    n_malta = 200
    fechas_malta = pd.date_range("2024-01-01 08:00", periods=n_malta, freq="7D")
    hidratacion = rng.normal(0, 1, n_malta)
    variacion_termica = rng.normal(0, 1, n_malta)
    modificacion = 0.55 * hidratacion - 0.4 * variacion_termica + rng.normal(0, 0.6, n_malta)

    malta = pd.DataFrame({
        "id_lote_malta": [f"MAL-{i:03d}" for i in range(1, n_malta + 1)],
        "fecha_fin_germinacion": fechas_malta,
        "duracion_remojo_h": 40 - 2.0 * hidratacion + rng.normal(0, 2, n_malta),
        "humedad_fin_remojo_pct": 44 + 0.9 * hidratacion + rng.normal(0, 0.5, n_malta),
        "duracion_germinacion_h": 96 - 3 * hidratacion + rng.normal(0, 5, n_malta),
        "temp_media_lecho_c": 16 + 0.4 * variacion_termica + rng.normal(0, 0.4, n_malta),
        "dispersion_termica_lecho_c": np.exp(0.4 + 0.3 * variacion_termica + rng.normal(0, 0.2, n_malta)),
        "friabilidad_malta_pct": np.clip(84 + 3 * modificacion + rng.normal(0, 2, n_malta), 0, 100),
        "beta_glucanos_mosto_ensayo_mg_l": np.exp(5.1 - 0.2 * modificacion + rng.normal(0, 0.14, n_malta)),
    })

    # Cada malta se utiliza entre dos y cuatro veces dentro de su semana.
    cantidades = rng.permutation(np.repeat([2, 3, 4], [65, 70, 65]))
    indices = np.repeat(np.arange(n_malta), cantidades)
    dias = np.concatenate([np.arange(2, cantidad + 2) for cantidad in cantidades])
    n_mosto = len(indices)
    receta = rng.integers(0, 3, n_mosto)
    agua = 3.3 + 0.17 * receta + rng.normal(0, 0.2, n_mosto)
    molienda = np.clip(27 + 2 * receta + rng.normal(0, 4, n_mosto), 10, 50)
    temperatura = 65 + 0.6 * receta + rng.normal(0, 0.85, n_mosto)
    duracion = 62 + 3 * receta + rng.normal(0, 6, n_mosto)
    extracto = 14 + 0.75 * receta - 1.2 * (agua - 3.3) + rng.normal(0, 0.6, n_mosto)
    viscosidad = (
        1.72 + 0.065 * (extracto - 14) + 0.006 * (molienda - 27)
        - 0.003 * (duracion - 62) + 0.016 * (temperatura - 65) ** 2
        - 0.045 * modificacion[indices] + rng.normal(0, 0.065, n_mosto)
    )

    mosto = pd.DataFrame({
        "id_lote_mosto": [f"MOS-{i:03d}" for i in range(1, n_mosto + 1)],
        "id_lote_malta": malta["id_lote_malta"].to_numpy()[indices],
        "fecha_fin_maceracion": fechas_malta[indices] + pd.to_timedelta(dias, unit="D"),
        "familia_receta": np.array(["Receta A", "Receta B", "Receta C"])[receta],
        "relacion_agua_grano_l_kg": agua,
        "fraccion_fina_molienda_pct": molienda,
        "temp_media_maceracion_c": temperatura,
        "duracion_maceracion_min": duracion,
        "extracto_fin_maceracion_plato": extracto,
        "viscosidad_mPa_s": viscosidad,
    })

    # Alteraciones de registro posteriores a la generación de la viscosidad.
    filas_malta = rng.choice(n_malta, 10, replace=False)
    malta.loc[filas_malta[:8], "humedad_fin_remojo_pct"] = np.nan
    malta.loc[filas_malta[8:], "humedad_fin_remojo_pct"] = 110
    filas_mosto = rng.choice(n_mosto, 30, replace=False)
    mosto.loc[filas_mosto[:16], "extracto_fin_maceracion_plato"] = np.nan
    mosto.loc[filas_mosto[16:25], "familia_receta"] = None
    mosto.loc[filas_mosto[25:], "fraccion_fina_molienda_pct"] = 120
    return malta, mosto


def verificar_lotes(malta, mosto):
    if len(malta) != 200 or len(mosto) != 600:
        raise ValueError("Los conteos de lotes no coinciden con el diseño.")
    if not malta["id_lote_malta"].is_unique or not mosto["id_lote_mosto"].is_unique:
        raise ValueError("Hay identificadores duplicados.")
    vinculados = mosto.merge(malta, on="id_lote_malta", how="left", validate="many_to_one")
    dias = (vinculados["fecha_fin_maceracion"] - vinculados["fecha_fin_germinacion"]).dt.days
    if not dias.between(2, 5).all():
        raise ValueError("Hay vínculos ausentes o maceraciones fuera de la ventana de su malta.")
    if not mosto["viscosidad_mPa_s"].gt(0).all():
        raise ValueError("Hay viscosidades faltantes o no positivas.")
    ventanas = mosto.groupby("id_lote_malta", sort=False)["fecha_fin_maceracion"].agg(["min", "max"])
    ventanas = ventanas.sort_values("min")
    diferencias = ventanas["min"] - ventanas["max"].shift()
    if not diferencias.iloc[1:].gt(pd.Timedelta(0)).all():
        raise ValueError("Las ventanas de maceración de distintas maltas se solapan.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semilla", type=int, default=42)
    parser.add_argument("--salida", type=Path, default=Path(__file__).parent / "datos")
    args = parser.parse_args()
    malta, mosto = simular_lotes(args.semilla)
    verificar_lotes(malta, mosto)
    args.salida.mkdir(parents=True, exist_ok=True)
    malta.to_csv(args.salida / "lotes_malta.csv", index=False, float_format="%.4f")
    mosto.to_csv(args.salida / "lotes_mosto.csv", index=False, float_format="%.4f")
    print(f"Verificados y guardados {len(malta)} lotes de malta y {len(mosto)} de mosto.")


if __name__ == "__main__":
    main()
