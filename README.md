# Evaluación U2M4 · Viscosidad del mosto cervecero

Proyecto de Python para estimar la viscosidad del mosto y caracterizar lotes de malta. Se trabajará con datos completamente sintéticos.

## Abrir en VS Code

Abre la carpeta Evaluacion_U2M4 y selecciona el intérprete .venv\Scripts\python.exe mediante Python: Select Interpreter.

## Configurar el entorno

Usa Python 3.12 o posterior. En la terminal PowerShell de VS Code, desde la carpeta del proyecto:

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

## Generar las bases sintéticas

    .\.venv\Scripts\python.exe generar_datos.py

La semilla predeterminada es 42. Se generan `datos/lotes_malta.csv` y
`datos/lotes_mosto.csv`, vinculados por `id_lote_malta`. Cada malta abastece
entre dos y cuatro maceraciones dentro de una ventana cronológica propia.
La viscosidad representa una medición ficticia bajo condiciones comunes.
Los valores y relaciones son supuestos del ejercicio.

Para el análisis exploratorio se simularon ocho humedades faltantes y dos
humedades inválidas en malta, además de dieciséis valores de extracto faltantes,
nueve recetas faltantes y cinco porcentajes de molienda inválidos en mosto.
Los errores se introducen después de simular la viscosidad para representar
problemas de registro. Los lotes de viscosidad alta se conservan.

## Análisis exploratorio

    .\.venv\Scripts\python.exe explorar_datos.py

Los resultados quedan en `resultados/exploracion`. Abre `graficos.html` en
el navegador con conexión a internet para cargar las bibliotecas de visualización.
El análisis usa el 80 % inicial de las maltas y sus maceraciones. Las maltas
restantes se reservan íntegramente para la prueba final. Los porcentajes inválidos
se tratan como faltantes para los resúmenes, conservando los CSV originales.
Los archivos atipicos_malta.csv y atipicos_mosto.csv registran los límites
de Tukey y el número de valores extremos por columna de desarrollo.

## Perfiles de malteado

    .\.venv\Scripts\python.exe agrupar_malta.py

Compara K-means con 2, 3 y 4 grupos mediante Silhouette. La imputación por
mediana y la estandarización usan los lotes de desarrollo. Los grupos se
forman con las cinco variables de remojo y germinación. La friabilidad y los
beta-glucanos se incorporan después para describir los perfiles. El resumen
de cada grupo usa las mediciones disponibles y el gráfico usa dos de las
cinco dimensiones. Los resultados quedan en `resultados/agrupamiento`.
Para evaluar el aporte del perfil en regresión se volverá a elegir k y a
ajustar el agrupamiento dentro de cada partición de entrenamiento.

## Entrenamiento y prueba de viscosidad

    .\.venv\Scripts\python.exe entrenar_viscosidad.py

El bloque de desarrollo se evalúa en cuatro rondas cronológicas con una
ventana de entrenamiento creciente. Cada ronda mantiene juntas las
maceraciones de una misma malta. Imputación, escalado, codificación y K-means
se ajustan con los datos de entrenamiento de la ronda.

Se comparan regresión lineal, árbol de decisión y Random Forest, además de
una referencia de mediana. La selección usa el MAE promedio de las cuatro
rondas. La prueba final mide el mejor candidato de cada variante y la
referencia. El umbral ficticio de revisión corresponde al percentil 90 de
viscosidad del bloque de desarrollo.

La familia lineal compara mínimos cuadrados (α = 0) con Ridge (α = 0,1,
1 y 10). Árbol y bosque combinan tres profundidades y dos tamaños mínimos
de hoja. Tras reentrenar, reinicia la demo para cargar el modelo actualizado.

En `resultados/regresion` quedan los resultados por ronda, el resumen de
validación, las predicciones de prueba, la importancia por permutación y el
archivo Joblib del candidato seleccionado en validación.

## Demostración en Streamlit

    .\.venv\Scripts\python.exe -m streamlit run app.py

Selecciona un lote de la prueba final para ejecutar el modelo guardado y
comparar la estimación con la medición simulada y el umbral ficticio. La
pestaña de resultados incluye los gráficos de observadas frente a estimadas
e importancia por permutación.
