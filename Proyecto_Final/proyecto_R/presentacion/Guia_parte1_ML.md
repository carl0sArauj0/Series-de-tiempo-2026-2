# Guía Parte 1: datos, transformación y aprendizaje automático

**Proyecto:** PM10 mensual de Bogotá (RMCAB). **Autor de esta parte:** Carlos Araújo / Julián Mesa.  
**Duración:** 30 minutos. **Alcance:** datos, partición, por qué log, descriptivo y los tres modelos de aprendizaje automático (árbol, MLP y LSTM). La parte siguiente comienza con SARIMA.

**Idea central:** el PM10 baja en el tiempo y tiene una estacionalidad anual muy marcada. Para que un modelo de aprendizaje automático no tenga que extrapolar la tendencia, se modela la **diferencia estacional de log(PM10)**. Esa decisión conecta el descriptivo con el aprendizaje automático y con el SARIMA.

| Bloque | Tema | Tiempo |
|---|---|---:|
| 1 | Contexto y datos | 2 min |
| 2 | Partición y reglas de evaluación | 4 min |
| 3 | Por qué logaritmo | 3 min |
| 4 | Descriptivo: serie, estacionalidad y ACF | 5 min |
| 5 | Formulación del aprendizaje automático | 4 min |
| 6 | Árbol de regresión | 3 min |
| 7 | MLP | 3 min |
| 8 | LSTM | 3 min |
| 9 | Resultados, sobreajuste y costo | 2 min |
| 10 | Demo de la app y cierre | 1 min |

---

## 1. Contexto y datos — 2 minutos

**Qué decir:** la serie es el promedio mensual de PM10 de Bogotá, estimado con 9 estaciones de la Red de Monitoreo de la Calidad del Aire (RMCAB). Cubre 2007-01 a 2024-12, 216 meses, sin faltantes. Se corta en 2024 porque la red tuvo apagones largos en enero de 2025 y enero de 2026.

**Cómo se construyó:** cada estación se divide por su factor de nivel y se promedian las estaciones disponibles; así, si falta una estación muy contaminada, el promedio no cae artificialmente. Un día es válido con al menos 18 horas; un mes es válido con sus días válidos. No se imputa nada. El único mes incompleto es abril de 2007, con 27 de 30 días.

**Código:**

```r
d <- leer_pm10(raiz)
y <- serie_ts(log(d$pm10))
```

**Salida:**

```text
Rango: 2007-01 a 2024-12 | n = 216 | faltantes: 0
2007-04: 27 días válidos de 30
```

**Figura 1.**

![PM10 mensual de Bogotá, serie original y tendencia STL](01_serie.png)

**Interpretación:** la serie baja de forma sostenida: el promedio anual pasa de 70.2 µg/m³ en 2007 a 35.7 µg/m³ en 2024, una caída cercana al 49 %. La caída no es uniforme: hay un escalón más fuerte en 2019-2020 y desde entonces la serie se aplana. Las líneas verticales separan entrenamiento, validación y prueba. La línea roja es la tendencia STL, que separa la tendencia del resto de componentes.

**Frase de transición:** “Antes de modelar, necesitamos saber qué datos se usan para estimar, cuáles para escoger y cuáles para reportar.”

## 2. Partición y reglas de evaluación — 4 minutos

**Tabla de partición:**

| Conjunto | Periodo | Meses | Orígenes | Uso |
|---|---|---:|---:|---|
| Entrenamiento | 2007-01 a 2018-12 | 144 | — | Estimar todos los modelos |
| Validación | 2019-01 a 2021-12 | 36 | 31 | Escoger hiperparámetros y época |
| Prueba | 2022-01 a 2024-12 | 36 | 31 | Solo reporte final |

**Qué es un origen y por qué 31:** se pronostica a `h = 1, ..., 6` meses con **origen rodante**. Un origen es el último mes observado antes de pronosticar; se pronostican los 6 meses siguientes y luego el origen avanza un mes. Para que los 6 meses caigan completos dentro del conjunto, con 36 meses quedan 31 orígenes: `36 - 6 + 1 = 31`. Cada modelo produce 31 × 6 = 186 pronósticos por conjunto.

**Código:**

```r
origenes("Validación")   # 144:174
origenes("Prueba")       # 180:210
```

**Qué significa “parámetros fijos”:** todos los modelos se estiman una sola vez con 2007-2018. Al mover el origen, los datos nuevos solo entran como rezagos observados; no se reestiman los parámetros. Esto evita fuga de información y reproduce lo que pasaría en producción: el modelo se entrenó con el pasado y luego se aplica.

**Tres estrategias de pronóstico:**

| Modelo | Estrategia | Qué hace |
|---|---|---|
| SARIMA | Recursiva | Un modelo; para h=2 usa el pronóstico de h=1 como dato, y así sucesivamente |
| Árbol | Directa | Un modelo por cada horizonte: 6 árboles |
| MLP y LSTM | MIMO | Un modelo con 6 salidas, una por horizonte |

**Cómo explicar directa vs recursiva vs MIMO:** en la directa no se acumula el error de los pasos anteriores, pero se entrenan 6 modelos. En la recursiva se usa un solo modelo, pero el error de h=1 contamina h=2 y siguientes. En MIMO un solo modelo predice los 6 valores conjuntamente y comparte la representación; es natural para redes neuronales. El SARIMA es recursivo porque su estructura de series temporales lo permite; el árbol es directo porque `rpart` es un modelo de una salida.

**Regla de oro:** la validación escoge hiperparámetros, época de parada y variante del SARIMA. La prueba **nunca** se usa para escoger. El error de validación es optimista porque con él se eligieron los modelos; el de prueba es el que vale para reportar.

**Cómo se mide el error:** en log (`RECM_log`, `MAE_log`) para comparar modelos en la escala modelada; en niveles (`RECM_nivel`, `MAE_nivel`, µg/m³) para interpretar; y `MAPE` en porcentaje. Las métricas en niveles usan la corrección de sesgo `exp(mu + sigma²/2)`, donde `sigma` es la desviación de los errores de entrenamiento a ese horizonte. En los SARIMA, `sigma` sale del modelo; en ML, de los residuales de entrenamiento. Si el modelo sobreajusta, ese `sigma` puede ser optimista.

**Frase de transición:** “La transformación que usamos es el logaritmo; veamos por qué.”

## 3. Por qué logaritmo — 3 minutos

**Código:**

```r
BoxCox.lambda(x_ent, method = "guerrero", lower = -1)
BoxCox.lambda(x_ent, method = "loglik", lower = -1)
```

**Salida:**

```text
guerrero = 0.11
loglik   = -0.25
```

**Figura 2.**

![log(PM10) y tendencia STL](02_log.png)

**Figura 3.**

![Perfil de verosimilitud Box-Cox](03_boxcox.png)

**Interpretación:** los dos métodos no dan exactamente el mismo λ, pero ambos quedan cerca de 0; el intervalo de confianza del perfil Box-Cox incluye 0. Eso justifica usar el logaritmo. Además, la tendencia es multiplicativa: la media anual cae alrededor de 4.2 % por año y un modelo log-lineal ajusta con R² = 0.91. El logaritmo convierte esa caída porcentual en una pendiente aditiva y estabiliza la varianza.

**Por qué no modelar directamente µg/m³:** el PM10 es positivo y con colas a la derecha; en niveles, la varianza crece con el nivel y la estacionalidad es multiplicativa. En log, la varianza es más estable y la estacionalidad se suma. Para el aprendizaje automático, además, se modela la **diferencia estacional de log(PM10)**, no el nivel.

**Frase de transición:** “Con el log definido, veamos la forma de la serie, la estacionalidad y la memoria temporal.”

## 4. Descriptivo: serie, estacionalidad y ACF — 5 minutos

**Figura 4.**

![ACF de log(PM10) y de su diferencia estacional](04_acf.png)

**Qué mostrar:** arriba, la ACF de `log(PM10)` en entrenamiento; abajo, la ACF de la diferencia estacional `diff(log(PM10), 12)`. La primera decae despacio y tiene picos en 12, 24, 36; la segunda ya es más corta, con correlación en los primeros rezagos y un pico negativo en 12.

**Interpretación:** la ACF del log no estacionario confirma tendencia y estacionalidad. La diferencia estacional elimina la parte anual, pero deja dependencia en los primeros rezagos. Esa es la serie `z` que usan el árbol, la MLP y la LSTM. El pico negativo en 12 dice que hay un efecto de corrección estacional.

**Figura 5.**

![Distribución por mes](05_caja.png)

**Figura 6.**

![Evolución de cada mes](06_monthplot.png)

**Interpretación de las dos figuras:** la estacionalidad es bimodal: máximo en febrero y marzo, mínimo en junio y julio, y un segundo máximo hacia noviembre y diciembre. El boxplot muestra la distribución de cada mes; el monthplot muestra cada mes a lo largo de los años. Todos los meses bajan con un perfil parecido: la caída es común, no un cambio de un solo mes. Esa estabilidad es la razón por la que el ingenuo estacional es un rival fuerte.

**Frase de transición:** “Ahora sí, cómo se convierte esto en un problema de aprendizaje automático.”

## 5. Formulación del aprendizaje automático — 4 minutos

**La variable objetivo:** sea `y[t] = PM10[t]`. Se define la diferencia estacional

```text
z[t] = log(y[t]) - log(y[t-12])
```

**La ventana:** para un origen `o` se usan los 12 valores `z[o-11], ..., z[o]` como entrada y se predicen `z[o+1], ..., z[o+6]` como salida. El modelo no predice µg/m³: predice cambios estacionales en log. Luego se reconstruye el nivel:

```text
log(y[o+h]) = log(y[o+h-12]) + z[o+h]
```

Como `h ≤ 6 < 12`, `y[o+h-12]` es un dato observado; no hay que usar un pronóstico como base. Cada ventana resume **24 meses** de `log(PM10)`: los 12 meses que entran en `z` y los 12 del año anterior.

**Por qué `z` y no `y`:** un árbol no puede extrapolar una tendencia; si se le pide predecir niveles, fuera del rango de entrenamiento predice un valor constante. La diferencia estacional elimina la tendencia y el nivel estacional, deja una serie más estacionaria y hace que el modelo se concentre en el cambio. Es la misma `D = 1` que usa el SARIMA; así los modelos son comparables.

**Código:**

```r
w <- ventanas(y, ORI_ENTRENA)
cat("Ventanas de entrenamiento:", nrow(w$X),
    "| entradas:", ncol(w$X), "| salidas:", ncol(w$Y),
    "| último mes usado:", mes_txt(max(ORI_ENTRENA) + H), "\n")
```

**Salida:**

```text
Ventanas de entrenamiento: 115 | entradas: 12 | salidas: 6 | último mes usado: 2018-12
```

**Interpretación:** 115 ventanas de entrenamiento es poco para una red neuronal. Cada ventana tiene 12 entradas y 6 salidas. Por eso se buscan redes pequeñas, con regularización y promediando 5 semillas. El árbol, más simple, puede ser más estable con esta cantidad de datos.

**Qué es MIMO y por qué se usa:** MIMO significa “múltiples entradas, múltiples salidas”. La red recibe 12 valores y devuelve 6 valores. No se entrena una red por horizonte; una sola red aprende los 6 horizontes y comparte la representación. El árbol sí necesita un árbol por horizonte porque `rpart` devuelve una sola salida.

**Frase de transición:** “Con la formulación clara, veamos el árbol, que es el modelo más interpretable.”

## 6. Árbol de regresión — 3 minutos

**Cómo funciona:** un árbol de regresión divide las ventanas con preguntas del tipo “¿z_11 ≥ 0.1126?”. Cada división busca reducir la variabilidad de la salida. Las observaciones caen en una hoja; la predicción de la hoja es el promedio de `z` de las ventanas que llegaron allí. Se entrenan 6 árboles, uno por horizonte, con los mismos hiperparámetros.

**Analogía:** es un diagrama de decisiones. Cada nodo pregunta por un rezago; la hoja es el promedio de los casos que caen allí. No es una fórmula global, sino una regla por grupos.

**Hiperparámetros seleccionados:**

```text
profundidad máxima = 2
mínimo de observaciones por hoja = 5
cp = 0.001
```

**Búsqueda:** 54 combinaciones (profundidad 1-6, mínimo 5/10/15, cp 0.001/0.01/0.03). El árbol elegido tiene 24 hojas en total entre los 6 árboles.

**Código:**

```r
arbol <- buscar_arbol(hasta(y, FIN_VALIDA))
graf_arbol(arbol$modelo[[1]], h = 1)
```

**Salida del modelo elegido:**

```text
Parámetros: 24 hojas en 6 árboles
Combinaciones: 54
Tiempo de búsqueda: 1.36 s
Tiempo de ajuste: 0.01 s
```

**Figura 7.**

![Árbol de regresión para h = 1](07_arbol.png)

**Cómo leer el árbol:** cada nodo tiene una condición; si se cumple, se baja por la izquierda. El nodo raíz del árbol de h=1 divide por `z_11` (el rezago más antiguo de la ventana) en 0.1126; el árbol de h=6 divide por `z_6`. Cada hoja muestra el valor medio de `z` que predice y el número de ventanas (`n`). No hay que memorizar los cortes: lo importante es que el árbol usa pocas variables, pocas ramas y es fácil de explicar.

**Por qué es tan pequeño:** la validación eligió profundidad 2. Con 115 ventanas y un objetivo ruidoso, un árbol más profundo memoriza; la profundidad 2 y `minbucket = 5` lo regularizan. Es un modelo de **alto sesgo** (subajuste) comparado con una red, pero de **baja varianza**; eso explica que en prueba no empeore tanto como las redes.

**Resultados:** RECM en log de validación 0.1946 y de prueba 0.1873. En prueba queda mejor que la MLP y la LSTM, aunque peor que el ingenuo estacional (0.1808) y que el SARIMA. Es el precio de ser tan simple.

**Frase de transición:** “El árbol es interpretable pero rígido; pasemos a la MLP, que es una red feedforward.”

## 7. MLP — 3 minutos

**Qué es:** una red neuronal multicapa hacia adelante. La versión elegida tiene una capa oculta de 32 neuronas con activación ReLU, una capa de salida de 6 neuronas (una por horizonte), dropout de 0.2 y regularización L2 de 0.001. La entrada son los 12 rezagos de `z`, estandarizados con la media y la desviación del entrenamiento. Tiene 614 parámetros por red.

**Analogía:** cada neurona es una pequeña combinación lineal de los 12 rezagos; ReLU deja pasar los valores positivos y corta los negativos. La capa de salida combina esas señales para dar los 6 horizontes. La red ve la ventana como un vector, no como una secuencia en el tiempo.

**Entrenamiento:** optimizador Adam con tasa 0.001, lotes de 16, máximo 400 épocas y parada temprana con paciencia 30. Adam es el algoritmo que actualiza los pesos; la tasa de aprendizaje es el tamaño del paso. La validación decide la época; por eso las 5 semillas usan épocas distintas: 32, 2, 3, 16 y 4. Se entrenan 5 semillas y se **promedian las predicciones**, no los pesos.

**Búsqueda:** 32 combinaciones (neuronas 4/8/16/32, capas 1-2, dropout 0/0.2, tasa 0.001/0.005; L2 fija 0.001), cada una con 5 semillas. Tiempo de búsqueda 341.53 s; tiempo de ajuste final 10.45 s.

**Código (arquitectura):**

```r
crear_red("mlp", hp)   # capas lineales + ReLU + dropout, salida de 6
entrenar_red("mlp", hp, tr, va, esc, semilla)
```

**Resultados:**

```text
Parámetros: 614 por red × 5 semillas
Épocas: 32, 2, 3, 16, 4
RECM en log validación: 0.1839
RECM en log prueba:     0.1880
```

**Figura 8.**

![Pronósticos de ML en validación, h=1 y h=6](08_ml_validacion.png)

**Interpretación:** la MLP aprende una función no lineal de los 12 rezagos; mejora al tree en validación (0.1839 vs 0.1946), pero en prueba queda casi igual (0.1880 vs 0.1873). El dropout y el L2 buscan evitar que memorice; aun así, con 115 ventanas y 614 parámetros por red, la varianza es alta. La red no supera al ingenuo estacional (0.1808). La figura muestra que los pronósticos siguen el nivel general, pero los errores aumentan con el horizonte.

**Frase de transición:** “La MLP no tiene memoria temporal explícita; la LSTM sí.”

## 8. LSTM — 3 minutos

**Qué es:** una red recurrente con memoria. En vez de tratar los 12 rezagos como un vector desordenado, los procesa como una secuencia de 12 pasos. La LSTM tiene compuertas de entrada, olvido y salida que deciden qué información conservar; por eso puede aprender dependencias temporales de más largo plazo. La versión elegida tiene una capa de 16 unidades y una salida de 6; dropout 0; L2 0.001; tasa 0.01. Tiene 1.318 parámetros por red.

**Analogía:** la red lee la ventana mes a mes, como una frase, y mantiene un cuaderno de memoria. La compuerta de olvido decide qué borrar; la de entrada, qué anotar; la de salida, qué mostrar. Es más flexible que la MLP para series de tiempo, pero también más fácil de sobreajustar.

**Entrenamiento:** misma lógica que la MLP: Adam, lotes de 16, máximo 400 épocas, parada temprana con paciencia 30; 5 semillas; promedio de predicciones. Las épocas usadas fueron 36, 58, 36, 36 y 14.

**Búsqueda:** 16 combinaciones (unidades 4/8/16/32, dropout 0/0.2, tasa 0.005/0.01; L2 fija 0.001), cada una con 5 semillas. Tiempo de búsqueda 484.14 s; ajuste final 33.23 s.

**Código (arquitectura):**

```r
crear_red("lstm", hp)   # nn_lstm(1, unidades, batch_first = TRUE) + capa de salida
entrenar_red("lstm", hp, tr, va, esc, semilla)
```

**Resultados:**

```text
Parámetros: 1.318 por red × 5 semillas
Épocas: 36, 58, 36, 36, 14
RECM en log validación: 0.1715   (la mejor de los tres)
RECM en log prueba:     0.1957   (la peor de los tres)
```

**Figura 9.**

![Pronósticos de ML en prueba, h=1 y h=6](09_ml_prueba.png)

**Interpretación y la pregunta clave:** la LSTM es la mejor en validación, pero la peor en prueba. No es una contradicción del código: es el resultado de escoger con validación y evaluar en un periodo distinto. Con 115 ventanas de entrenamiento, 1.318 parámetros por red y 5 semillas, la LSTM tiene mucha capacidad para memorizar. La validación 2019-2021 incluye el escalón de 2019-2020 y la meseta; la prueba 2022-2024 tiene otro nivel. La red aprendió particularidades de validación que no se repiten. Es un caso de **sobreajuste y selección**: el error de validación es optimista porque con él se eligieron hiperparámetros y épocas.

**Frase de transición:** “Veamos todos los modelos juntos y qué nos dice la comparación.”

## 9. Resultados, sobreajuste y costo — 2 minutos

**Tabla de RECM en log, h = 1 a 6:**

| Modelo | Validación | Prueba |
|---|---:|---:|
| Árbol | 0.1946 | 0.1873 |
| MLP | 0.1839 | 0.1880 |
| LSTM | 0.1715 | 0.1957 |
| Ingenuo estacional | 0.2048 | 0.1808 |
| SARIMA elegido (d=1 + outliers) | 0.1650 | 0.1547 |

**Figura 10.**

![Comparación de RECM entre aprendizaje automático y referencias](10_comparacion.png)

**Lectura honesta:** las redes no generalizan mejor. En validación la LSTM parece la mejor; en prueba queda última. El árbol, que es el más simple, es el mejor de los tres en prueba. El ingenuo estacional, que no aprende nada, supera a los tres. El SARIMA elegido supera a todos los modelos de ML. Esto no invalida el ejercicio: muestra que con 115 ventanas, una serie muy estacional y una prueba de 31 orígenes, los modelos flexibles no tienen ventaja. La conclusión del proyecto es que la estacionalidad se captura mejor con un modelo que la represente explícitamente.

**¿Por qué el ingenuo estacional es tan fuerte?** Porque pronostica el mismo mes del año anterior. La estacionalidad del PM10 es muy estable; con un patrón anual tan marcado, es difícil que un modelo con pocos datos aprenda algo mejor. A h=12, el ingenuo estacional y la persistencia coinciden; por eso el horizonte máximo se fijó en 6.

**Costo:**

| Modelo | Parámetros | Búsqueda | Tiempo búsqueda | Tiempo modelo |
|---|---:|---|---:|---:|
| Árbol | 24 hojas | 54 combinaciones | 1.36 s | 0.01 s |
| MLP | 3.070 (614 × 5) | 32 combinaciones × 5 semillas | 341.53 s | 10.45 s |
| LSTM | 6.590 (1.318 × 5) | 16 combinaciones × 5 semillas | 484.14 s | 33.23 s |
| SARIMA elegido | 5 coeficientes | 128 modelos + outliers | 8.92 s | 0.06 s |

**Figura 11.**

![Tiempo de búsqueda y parámetros](11_costo.png)

**Interpretación:** no es solo error: el árbol cuesta 1.36 s; las redes, entre 5.7 y 8.1 minutos; la LSTM tiene 6.590 parámetros efectivos sumando las 5 semillas. El SARIMA elegido es más barato que las redes y tiene menor error. La comparación de costo no es exacta entre entornos, pero el orden de magnitud es claro. Si el objetivo es producción, el modelo más simple y barato es el preferido; las redes se justifican si se necesita capturar no linealidad con más datos.

**Frase de transición:** “En la app pueden ver todo lo que acabo de mostrar; hagamos una demo rápida.”

## 10. Demo de la app y cierre — 1 minuto

**Link:** [https://01a28128-cd16-8226-962e-089a4a6af32f.share.connect.posit.cloud/](https://01a28128-cd16-8226-962e-089a4a6af32f.share.connect.posit.cloud/)

**Qué mostrar:**
- Pestaña **Datos**: escala original/log, tendencia STL, ACF/PACF, Box-Cox y tabla de partición. Es la misma evidencia del bloque 1-4.
- Pestaña **Aprendizaje automático**: escoger modelo (Árbol/MLP/LSTM), conjunto (Validación/Prueba) y horizonte `h`. Abajo aparecen el pronóstico con origen rodante, la tabla de modelos elegidos, el error por horizonte, la búsqueda de hiperparámetros y el árbol de regresión.
- Pestaña **Costo computacional**: parámetros, búsqueda, tiempos y RECM de validación/prueba.

**Qué decir:** la app no entrena nada al abrirse; lee `data/redes.rds` y `data/resultados.rds`, que ya vienen calculados. Los pesos de las redes se guardan como arreglos y se predicen con R base; por eso la app es rápida y no necesita GPU. El entrenamiento se hizo una sola vez con 2007-2018; la validación escogió hiperparámetros; la prueba solo se reporta.

**Figura 12.**

![Pronóstico 2025 según SARIMA y los modelos de ML](12_futuro_ml.png)

**Cierre:** mi parte termina en el aprendizaje automático. La conclusión es que el árbol es el más interpretable y estable, la MLP y la LSTM tienen más capacidad pero no generalizan mejor con 115 ventanas, y el ingenuo estacional es un rival serio. La parte siguiente muestra que el SARIMA, al representar explícitamente la estacionalidad, supera a todos en prueba. Con eso se decide el modelo final.

## Glosario mínimo (material de apoyo, no se lee en la exposición)

- **Parámetro o peso:** número que la red aprende. Más parámetros = más capacidad, pero también más riesgo de sobreajuste.
- **Época:** una pasada completa por los datos de entrenamiento. **Lote:** subconjunto de datos que se usa para actualizar los pesos en cada paso.
- **Tasa de aprendizaje:** tamaño del paso en cada actualización; si es alta, puede oscilar; si es baja, tarda.
- **Adam:** optimizador que adapta el paso por parámetro; es el que usa el script.
- **ReLU:** función de activación; deja pasar positivos y pone ceros en los negativos. Es la no linealidad de la MLP.
- **Dropout:** durante el entrenamiento se apagan neuronas al azar; evita que la red dependa de unas pocas.
- **L2 (weight decay):** penaliza pesos grandes; suaviza la función y reduce varianza.
- **Parada temprana:** se detiene el entrenamiento cuando la validación deja de mejorar; se guarda la mejor época.
- **Semilla:** número que fija la aleatoriedad; se usan 5 para promediar la variabilidad de inicialización.
- **MIMO:** una red con 6 salidas; predice los 6 horizontes conjuntamente.
- **Directo:** un modelo por horizonte; el árbol usa 6 árboles. **Recursivo:** un modelo que se llama varias veces; el SARIMA lo usa.
- **Sobreajuste:** el modelo aprende ruido del entrenamiento y empeora fuera de muestra. **Subajuste:** el modelo es demasiado simple y no captura la señal.
- **Sesgo-varianza:** modelos simples tienen alto sesgo y baja varianza; modelos complejos, lo contrario. Con 115 ventanas, la varianza importa mucho.
- **Fuga de información:** usar validación o prueba para escoger el modelo. En este proyecto se evita: validación escoge, prueba reporta.
- **Corrección de sesgo:** `exp(mu + sigma²/2)` pasa del log a niveles; `exp(mu)` es la mediana y `exp(mu + sigma²/2)` la media.
- **LSTM:** red recurrente con compuertas; procesa la ventana como secuencia y mantiene memoria.

## Preguntas frecuentes de mi parte

- **¿Por qué no modelar directo µg/m³?** Porque el árbol no extrapola tendencia y la red tendría que aprenderla con muy pocos datos; el log y la diferencia estacional eliminan la tendencia y dejan un objetivo más estable.
- **¿Por qué `z` y no `log(PM10)`?** Porque `z` quita el nivel estacional y la tendencia; es la misma diferencia estacional que usa el SARIMA.
- **¿Por qué 12 rezagos?** La diferencia estacional es de periodo 12; la ACF de `z` tiene correlación en los primeros rezagos y en 12; la ventana de 12 captura un año completo de cambios.
- **¿Por qué 24 meses de log en cada ventana?** Porque cada `z` usa el log del mes y el del año anterior; 12 `z` consecutivos cubren 24 meses.
- **¿Por qué 6 salidas?** El horizonte es 6 meses; a 12 el ingenuo estacional y la persistencia coinciden.
- **¿Por qué árbol directo y redes MIMO?** `rpart` es de una salida: un árbol por horizonte. Las redes pueden devolver 6 salidas y comparten la representación. El SARIMA es recursivo.
- **¿Por qué 5 semillas?** Las redes tienen inicialización aleatoria; promediar 5 realizaciones reduce la varianza de la predicción. No es un ensamble de modelos distintos, son 5 semillas del mismo modelo.
- **¿Qué es dropout, L2 y parada temprana?** Dropout apaga neuronas al azar durante el entrenamiento; L2 penaliza pesos grandes; la parada temprana detiene el entrenamiento cuando la validación deja de mejorar. Son las tres herramientas para no sobreajustar.
- **¿Por qué la LSTM gana en validación y pierde en prueba?** Porque la validación se usó para escoger hiperparámetros y época, y la prueba es un periodo distinto; con 1.318 parámetros por red y 115 ventanas, el sobreajuste es esperable.
- **¿Por qué el árbol es mejor que las redes en prueba?** Tiene 24 hojas en total, mucha menos capacidad y más sesgo, pero mucha menos varianza. Con pocos datos, un modelo simple generaliza mejor.
- **¿El ingenuo estacional no es “no aprender”?** Sí, y es un competidor fuerte: la estacionalidad anual es muy estable. Si un modelo complicado no le gana, no se justifica.
- **¿Por qué la validación es optimista?** Porque los hiperparámetros y la época se escogieron mirándola. El error de validación no es una medida independiente; la prueba sí.
- **¿Por qué no se usa la prueba para escoger?** Sería fuga de información: el modelo se adaptaría a los datos que se usan para reportar y el error dejaría de ser honesto.
- **¿Por qué no hay más datos?** El periodo disponible es 2007-2024; 2025-2026 se descartaron por apagones de la red. 115 ventanas de entrenamiento es un límite real.
- **¿Se podrían mejorar las redes?** Con más datos, variables exógenas (meteorología, tráfico, industria), validación más exigente y un ensamble; aquí el objetivo era comparar con el mismo conjunto y mostrar que las redes no eran la solución.
- **¿Por qué la app no entrena?** Porque el entrenamiento tarda minutos y requiere torch; la app lee los resultados guardados. El entrenamiento se reproduce con `Rscript analisis/01_entrenar_redes.R`.
- **¿Qué es la corrección de sesgo `exp(mu + sigma²/2)`?** Si `mu` es el pronóstico en log y los errores son normales, `exp(mu)` es la mediana; `exp(mu + sigma²/2)` es la media en niveles. Así se reportan µg/m³ sin sesgo.
- **¿Qué es la tabla de partición de la app?** Es la misma de 144/36/36 meses; los orígenes de validación y prueba son 31 y los 6 meses de cada origen quedan completos dentro del conjunto.
- **¿Por qué se usan 9 estaciones y no una?** Porque el promedio con factores de nivel es más representativo de Bogotá y evita que falte una estación muy contaminada; el detalle está en el `LEEME.md` de los datos.

## Cómo exportar el PDF

El PDF está en `Guia_parte1_ML.pdf`. Para regenerarlo con las gráficas incrustadas:

```bash
bash convertir_pdf.sh
```
