"""Compara ajustes hipotéticos de remojo y germinación."""

import pandas as pd
import streamlit as st

from entrenar_calidad_malta import ETIQUETAS
from generar_calidad_malta import CO2, OXIGENO


HUMEDAD = "humedad_fin_remojo_pct"
DURACION = "duracion_remojo_h"
GERMINACION = "duracion_germinacion_h"
TEMPERATURA = "temp_media_lecho_c"
DISPERSION = "dispersion_termica_lecho_c"

# Nombre, unidad del ajuste, valor inicial, paso y conversión a la unidad del modelo.
AJUSTES = {
    HUMEDAD: ("Humedad final del remojo", "puntos porcentuales", 1.0, 0.1, 1),
    DURACION: ("Duración del remojo", "min", 10, 1, 1 / 60),
    OXIGENO: (ETIQUETAS[OXIGENO], "mg/L", 0.0, 0.1, 1),
    CO2: (ETIQUETAS[CO2], "puntos de % v/v", 0.0, 0.01, 1),
    GERMINACION: ("Duración de la germinación", "h", 0.0, 0.5, 1),
    TEMPERATURA: ("Temperatura media del lecho", "°C", 0.0, 0.1, 1),
    DISPERSION: ("Dispersión térmica del lecho", "°C", 0.0, 0.1, 1),
}
AYUDAS = {
    OXIGENO: "Promedio de oxígeno en el agua durante las inmersiones. Excluye los descansos en aire.",
    CO2: "Promedio en el ducto durante los descansos en aire con extracción activa. "
         "Un ajuste de +0,10 pasa, por ejemplo, de 0,30 a 0,40 % v/v.",
}


def comparar_escenarios(modelo, lote, objetivos):
    variantes = pd.concat([
        lote,
        *(lote.assign(**{variable: valor}) for variable, valor in objetivos.items()),
        lote.assign(**objetivos),
    ], ignore_index=True)
    return modelo.predict(variantes)


def horas_minutos(horas):
    horas, minutos = divmod(round(horas * 60), 60)
    return f"{horas} h {minutos:02d} min"


def decimal(valor, decimales):
    return f"{valor:.{decimales}f}".replace(".", ",")


def formatear_parametro(variable, valor):
    if variable in (DURACION, GERMINACION):
        return horas_minutos(valor)
    unidad = {HUMEDAD: "%", OXIGENO: "mg/L", CO2: "% v/v"}.get(variable, "°C")
    return f"{decimal(valor, 2)} {unidad}"


def describir_cambio(delta):
    if abs(delta) < 0.000005:
        return "Sin cambio a esta precisión"
    direccion = "Baja" if delta < 0 else "Sube"
    return f"{direccion} {decimal(abs(delta), 5)} cP"


def estado_viscosidad(valor, limite):
    if valor < limite:
        return "Bajo la referencia"
    return "Priorizar ensayo"


def mostrar_simulacion(registro, resultados):
    modelo = resultados["modelo"]
    limite = resultados["limite"]
    rangos = resultados["rangos"]
    modo = st.radio("Punto de partida", ["Datos del lote", "Ejemplo 44 % y 40 h"], horizontal=True)
    lote = registro[list(ETIQUETAS)].copy()
    if modo == "Ejemplo 44 % y 40 h":
        lote = lote.assign(**{HUMEDAD: 44.0, DURACION: 40.0})
        st.caption("El ejemplo usa las demás mediciones del lote seleccionado.")

    faltantes = [col for col in lote.columns if lote[col].isna().iloc[0]]
    if faltantes:
        medianas = dict(zip(ETIQUETAS, modelo.named_steps["simpleimputer"].statistics_, strict=True))
        lote = lote.fillna(medianas)
        etiquetas = ", ".join(ETIQUETAS[col].lower() for col in faltantes)
        st.info(f"Se usó la mediana de entrenamiento para los datos faltantes o inválidos de {etiquetas}.")

    valores_iniciales = lote.iloc[0]
    st.caption("Ingresa aumentos o reducciones respecto del valor inicial. Usa 0 para dejar un parámetro igual.")
    remojo, germinacion = st.columns(2)
    remojo.markdown("**Remojo**")
    germinacion.markdown("**Germinación**")
    objetivos = {}
    for variable, (nombre, unidad, defecto, paso, factor) in AJUSTES.items():
        columna = remojo if variable in (HUMEDAD, DURACION, OXIGENO, CO2) else germinacion
        inicial = valores_iniciales[variable]
        cambio = columna.number_input(
            f"{nombre} · ajuste ({unidad})",
            value=defecto,
            step=paso,
            key=f"ajuste_{variable}",
            help=AYUDAS.get(variable),
        )
        objetivos[variable] = inicial + cambio * factor
        columna.caption(
            f"{formatear_parametro(variable, inicial)} → {formatear_parametro(variable, objetivos[variable])}"
        )

    if not 0 <= objetivos[HUMEDAD] <= 100:
        st.error("La humedad final debe estar entre 0 % y 100 %.")
        return
    if objetivos[OXIGENO] < 0:
        st.error("El oxígeno disuelto debe ser cero o positivo.")
        return
    if not 0 <= objetivos[CO2] <= 100:
        st.error("La concentración de CO₂ en la extracción debe estar entre 0 y 100 % v/v.")
        return
    if objetivos[DURACION] <= 0 or objetivos[GERMINACION] <= 0 or objetivos[DISPERSION] < 0:
        st.error("Los tiempos deben ser mayores que cero y la dispersión térmica debe ser cero o positiva.")
        return

    fuera = [
        AJUSTES[variable][0] for variable, objetivo in objetivos.items()
        if any(not rangos.loc["min", variable] <= valor <= rangos.loc["max", variable]
               for valor in (valores_iniciales[variable], objetivo))
    ]
    if fuera:
        st.warning(f"Valores fuera del rango de entrenamiento en {', '.join(fuera).lower()}. La estimación extrapola.")

    referencia, *individuales, conjunto = comparar_escenarios(modelo, lote, objetivos)
    inicio, combinado = st.columns(2)
    inicio.metric("Viscosidad inicial estimada", f"{decimal(referencia, 4)} cP")
    combinado.metric("Con todos los ajustes", f"{decimal(conjunto, 4)} cP")
    nombres = [AJUSTES[variable][0] for variable in objetivos]
    tabla = pd.DataFrame([
        (nombre, f"{decimal(estimada, 4)} cP", describir_cambio(estimada - referencia),
         estado_viscosidad(estimada, limite))
        for nombre, estimada in zip([*nombres, "Todos los ajustes juntos"], [*individuales, conjunto], strict=True)
    ], columns=["Escenario", "Viscosidad estimada", "Cambio frente al inicio", "Frente a 1,60 cP"])
    st.dataframe(tabla, hide_index=True)
    efectos = sorted(
        ((abs(estimada - referencia), nombre) for nombre, estimada in zip(nombres, individuales, strict=True)),
        reverse=True,
    )
    mayor, nombre = efectos[0]
    if mayor - efectos[1][0] >= 0.000005:
        st.write(f"**{nombre}** produce el mayor cambio estimado con los ajustes ingresados.")
    st.caption("En cada fila individual, las demás entradas se mantienen fijas. Si esperas que cambien juntas, ingresa todos los ajustes.")
