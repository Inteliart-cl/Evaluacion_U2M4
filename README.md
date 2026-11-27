# Evaluación U2M4 · Predicción temprana de viscosidad de la malta

La aplicación estima, al finalizar la germinación, la viscosidad que se
obtendría en el mosto de ensayo de la malta terminada. Hay una fila y una
medición sintética de laboratorio por lote de malta. Los siete datos de
entrada corresponden al remojo y la germinación, antes del secado. El
generador supone condiciones comparables de secado y ensayo.

El oxígeno disuelto se expresa en mg/L de agua de remojo. Para cada lote
se usa el promedio ponderado por tiempo de las fases con grano sumergido.
Los descansos en aire quedan fuera del cálculo. Con registros a intervalos
regulares, el promedio simple de las lecturas válidas de inmersión aproxima
ese indicador. El CSV ya contiene el promedio sintético por lote.
La asociación entre oxígeno y viscosidad, su magnitud y el rango simulado
son supuestos del generador. No son valores operativos ni una relación
causal cuantificada a partir de mediciones de planta.
La investigación sobre aireación en remojo aporta el contexto de la variable
y el generador usa una relación ilustrativa propia.
[Estudio sobre aireación y calidad de la malta](https://doi.org/10.1080/03610470.2025.2518809)

El CO₂ se expresa en porcentaje en volumen (% v/v) del gas en el ducto
de extracción. El valor por lote representa el promedio ponderado por tiempo
de las lecturas válidas durante los descansos en aire con extracción activa.
Se excluyen las inmersiones y los intervalos con la extracción detenida.
Si no hay lecturas válidas, el dato queda faltante. La concentración
depende de la liberación de CO₂ y del caudal de extracción, que afecta la
dilución. El CSV contiene un promedio sintético y la relación con la
viscosidad proviene del generador.
[The Technology of Malting, extracción de CO₂](https://application.wiley-vch.de/books/sample/3527347348_c01.pdf)

## Criterio técnico

Se representa un ensayo de maceración isotérmica de laboratorio a 65 °C
y una viscosidad referida a 8,6 °P. El criterio de revisión de 1,60 cP
(1,60 mPa·s) se toma de la guía para malta clara de cebada de menos de
5 EBC. Los 65 °C corresponden a la maceración del ensayo.
Un resultado estimado igual o superior a 1,60 cP indica que conviene
priorizar el ensayo. El modelo se demuestra con datos sintéticos y requiere
validación con mediciones de planta para uso operativo.

- [MEBAK R-207.00.002 · Maceración isotérmica a 65 °C](https://www.mebak.org/en/methode/r-207-00-002/isothermal-65-c-mash-method/2741)
- [MEBAK R-205.10.000 · Viscosidad y estandarización](https://www.mebak.org/en/methode/r-205-10-000/viscosity-and-standardization-of-viscosity-of-worts/2698)
- [Weihenstephan · Valores orientativos para malta de cebada](https://www.blq-weihenstephan.tum.de/fileadmin/w00bwy/blq/pdf/Sonderdruck_Branchenpapier_engl.pdf)

## Ejecutar en VS Code

Abre la carpeta del proyecto y selecciona .venv\Scripts\python.exe con
Python: Select Interpreter. Para preparar el entorno desde PowerShell:

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

La entrega incluye la base sintética y el modelo entrenado. Para
reproducirlos desde el código:

    .\.venv\Scripts\python.exe generar_calidad_malta.py
    .\.venv\Scripts\python.exe entrenar_calidad_malta.py

Para abrir la aplicación:

    .\.venv\Scripts\python.exe -m streamlit run app.py

## Qué muestra la aplicación

- **Evaluar un lote** muestra la estimación, el ensayo simulado y la distancia frente a 1,60 cP.
- **Simular cambios** compara los siete ajustes uno a uno y en conjunto. Los controles usan puntos porcentuales para humedad y CO₂, minutos para remojo, mg/L para oxígeno disuelto, horas para germinación y °C para temperatura media y dispersión térmica. El ejemplo comienza con 44 % de humedad y 40 h de remojo. Cambiar el tiempo conserva la humedad, el oxígeno y el CO₂ indicados, que pueden ajustarse por separado.
- **Resultados de prueba** muestra el desempeño, los casos altos detectados y omitidos, las falsas alertas y el aporte individual de cada parámetro.
- **Datos y perfiles** muestra calidad de registros, estadística descriptiva y agrupamiento K-means de desarrollo.

## Cómo se evalúa

La semilla 42 genera 240 lotes. El 80 % inicial se destina a desarrollo
y el 20 % más reciente a prueba. La validación de modelos usa cuatro
rondas cronológicas. La imputación y, cuando corresponde, el escalado se
ajustan dentro de cada ronda. Los registros físicamente inválidos se
tratan como faltantes. Los atípicos observados se conservan y se cuantifican.

Se comparan Ridge, árbol de decisión y bosque aleatorio con búsqueda de
hiperparámetros, además de una referencia de mediana. Se selecciona el
regresor de menor error absoluto medio (MAE) de validación y se compara
con la mediana en las dos pruebas. La segunda prueba se genera con otra
semilla y conserva la misma ecuación sintética. El modelo y sus
transformaciones permanecen fijos en ambas pruebas. Un valor positivo
en la tabla de aporte indica que retirar esa entrada y readaptar el
regresor con la configuración ya elegida aumenta el MAE.

Los perfiles K-means se ajustan sobre las entradas de desarrollo. La
viscosidad solo se usa después para describir los grupos. Las tablas y
el modelo de este estudio están en resultados/calidad_malta.

La inspección inicial se registra en inspeccion_dataset.csv. El resumen
exploracion.csv utiliza únicamente desarrollo, antes de imputar, e incluye
media, mediana, desviación estándar, faltantes, inválidos y los límites
de Tukey (Q1 − 1,5 × IQR y Q3 + 1,5 × IQR). Las observaciones válidas fuera
de esos límites se conservan para representar la variabilidad del escenario.
Los valores físicamente inválidos se convierten en faltantes. Los regresores
imputan las entradas con la media del entrenamiento de cada ronda. K-means
utiliza la mediana de desarrollo. Las visualizaciones de distribución y
relaciones entre variables se encuentran en la pestaña Datos y perfiles.
