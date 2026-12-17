# Guía Parte 1: datos, transformación y aprendizaje automático

**Proyecto:** PM10 mensual de Bogotá (RMCAB). **Duración:** 30 minutos.

**App:** [https://01a28128-cd16-8226-962e-089a4a6af32f.share.connect.posit.cloud/](https://01a28128-cd16-8226-962e-089a4a6af32f.share.connect.posit.cloud/)

**Orden:** sigue la app, de la pestaña **Descriptivo** a **Aprendizaje automático**. La pestaña **Resumen** es el cierre del proyecto y corresponde a la parte final; aquí no se cubre.

| # | Pestaña de la app | Tarjeta o gráfica | Tiempo |
|---|---|---|---:|
| 1 | Antes de la app | Datos y unidad de análisis | 2 min |
| 2 | Descriptivo | Serie mensual de PM10 | 2 min |
| 3 | Descriptivo | Box-Cox | 3 min |
| 4 | Descriptivo | Distribución por mes y monthplot | 2 min |
| 5 | Descriptivo | ACF y PACF | 3 min |
| 6 | Descriptivo | Partición de los datos | 3 min |
| 7 | Aprendizaje automático | Pronóstico con origen rodante | 3 min |
| 8 | Aprendizaje automático | Estrategias de pronóstico | 2 min |
| 9 | Aprendizaje automático | Modelos elegidos | 4 min |
| 10 | Aprendizaje automático | Error por horizonte | 2 min |
| 11 | Aprendizaje automático | Búsqueda de hiperparámetros | 2 min |
| 12 | Aprendizaje automático | Árbol de regresión | 1 min |
| 13 | Cierre | Entrega a la parte de SARIMA | 1 min |

---

## 1. Antes de la app: datos y unidad de análisis — 2 minutos

**Código**

```r
d <- leer_pm10(raiz)
y <- serie_ts(log(d$pm10))
```

**Salida**

```text
Rango: 2007-01 a 2024-12 | n = 216 | faltantes: 0
2007-04: 27 días válidos de 30
```

**Interpretación.** La serie tiene 216 meses, de enero de 2007 a diciembre de 2024, y no falta ningún mes. Es el promedio de PM10 de 9 estaciones de la RMCAB. El único mes incompleto es abril de 2007, con 27 de 30 días. Se corta en 2024 porque en 2025 y 2026 hubo apagones largos en la red. Trabajamos con $y = \log(\text{PM10})$.

**Qué decir.** “Primero, qué es el PM10: son partículas de hasta 10 $\mu$m, o sea, polvo muy fino que queda suspendido en el aire. Entran por la nariz y llegan a los pulmones; por eso es un contaminante que se vigila y se regula. Vienen del tráfico, la industria, las obras y el polvo de las calles. La RMCAB es la Red de Monitoreo de la Calidad del Aire de Bogotá: son las estaciones que miden esto en la ciudad. Nuestros datos salen de 9 estaciones. Cada estación se divide por su nivel antes de promediar, para que la falta de una estación muy contaminada no haga caer el promedio. No imputamos nada. ¿Por qué nos interesa esta serie? Porque el PM10 afecta la salud, porque en Bogotá tiene una caída clara y un patrón anual fuerte, y porque saber cómo se mueve sirve para anticipar meses malos, evaluar si las medidas han funcionado y comparar modelos de pronóstico. Además, 18 años de datos con tendencia y estacionalidad son un buen caso para comparar un modelo clásico con modelos de aprendizaje automático. La unidad es microgramos por metro cúbico, $\mu$g/m$^3$.”

## 2. Descriptivo: Serie mensual de PM10 — 2 minutos

**Código**

```r
graf_serie(d, tendencia = TRUE)
graf_serie(d, log = TRUE, tendencia = TRUE)
```

**Figura 1.** Serie original con tendencia STL y cortes de entrenamiento, validación y prueba.

![](01_serie.png)

**Figura 2.** Logaritmo del PM10 con tendencia STL.

![](02_log.png)

**Interpretación.** La serie baja: el promedio anual pasa de 70.2 $\mu$g/m$^3$ en 2007 a 35.7 $\mu$g/m$^3$ en 2024, una caída cercana al 49 %. La caída no es pareja: se acelera hacia 2019-2020 y después la serie se aplana. Las líneas verticales separan entrenamiento (2007-2018), validación (2019-2021) y prueba (2022-2024). La línea roja es la tendencia STL. En logaritmo la caída se ve más lineal y la amplitud estacional más estable.

**Qué decir.** “En la app pueden cambiar entre escala original y logaritmo, y prender o apagar la tendencia STL. Lo importante es que la serie no baja en línea recta: cae más fuerte hacia 2019-2020 y luego se queda casi plana. Esa caída es justamente la razón por la que un árbol no debería trabajar directamente con el nivel: no sabría extrapolarla. Las líneas verticales muestran la partición: el modelo aprende solo con la primera parte.”

## 3. Descriptivo: Box-Cox — 3 minutos

**Código**

```r
BoxCox.lambda(x_ent, method = "guerrero", lower = -1)
BoxCox.lambda(x_ent, method = "loglik", lower = -1)
```

**Salida**

```text
guerrero = 0.11
loglik   = -0.25
```

**Figura 3.** Perfil de verosimilitud Box-Cox sobre el entrenamiento.

![](03_boxcox.png)

**Interpretación.** Los dos métodos dan $\lambda$ cerca de 0: 0.11 con Guerrero y -0.25 con log-verosimilitud. El intervalo de confianza del perfil incluye 0, así que se usa el logaritmo. La caída también es porcentual: la media anual cae cerca de 4.2 % por año y un modelo log-lineal ajusta con $R^2=0.91$. El log convierte esa caída porcentual en una pendiente aditiva y hace que la dispersión no crezca tanto con el nivel. En niveles, la dispersión crece con el nivel y la estacionalidad no es constante: cambia con el nivel.

**Qué decir.** “Box-Cox es una forma de escoger la transformación. Los dos métodos no dan exactamente el mismo número, pero los dos quedan cerca de cero; el intervalo incluye cero. Por eso usamos log. El log tiene dos ventajas: hace que la dispersión sea más pareja y convierte una caída porcentual en una tendencia aditiva. Además, el ajuste log-lineal de la media anual explica el 91 % de la variación. En palabras simples: en vez de modelar el nivel, modelamos su logaritmo. Y de aquí en adelante todo lo miramos en log.”

## 4. Descriptivo: Distribución por mes y monthplot — 2 minutos

**Código**

```r
graf_caja_mes(d, log = TRUE)
graf_monthplot(y)
```

**Figura 4.** Distribución de log(PM10) por mes.

![](05_caja.png)

**Figura 5.** Evolución de cada mes a lo largo de los años (log).

![](06_monthplot.png)

**Interpretación.** Ya decidimos trabajar en log. En la app, pongan la escala en Logaritmo. El patrón anual se mantiene: febrero y marzo son los meses más altos, junio y julio los más bajos, y hay un segundo pico hacia noviembre y diciembre. El boxplot compara los meses; el monthplot muestra cada mes a lo largo de los años, con la línea roja de su media. Todos los meses bajan de forma parecida: la caída es general, no de un mes en particular. Por eso el ingenuo estacional, que repite el mismo mes del año anterior, es un rival difícil de superar.

**Qué decir.** “Ya escogimos log, así que en la app cambien la escala a Logaritmo; de aquí en adelante todo se lee en log. Aquí vemos lo mismo de dos formas. El boxplot dice qué meses son altos y cuáles bajos: febrero-marzo arriba, junio-julio abajo y noviembre-diciembre con un segundo pico. El monthplot dice cómo cambia cada mes año tras año: todos bajan más o menos al mismo ritmo. Eso muestra que la estacionalidad es muy estable. Si uno repite el mismo mes del año anterior, ya tiene un pronóstico razonable; por eso los modelos de aprendizaje automático tienen que esforzarse para superarlo.”

## 5. Descriptivo: ACF y PACF — 3 minutos

**Código**

```r
graf_acf(y_ent, "log(PM10), entrenamiento")
graf_acf(diff(y_ent, 12), "Diferencia estacional, entrenamiento")
```

**Figura 6.** ACF y PACF de log(PM10) y de su diferencia estacional.

![](04_acf.png)

**Interpretación.** La ACF de log(PM10) baja despacio y tiene picos en 12, 24 y 36: hay tendencia y estacionalidad anual. La ACF de la diferencia estacional es más corta: queda correlación en los primeros rezagos y un pico negativo en 12. Por eso usamos $z_t = \log y_t - \log y_{t-12}$ y no el nivel. Esa misma ACF de $z$ sugiere usar 12 rezagos como entrada.

**Qué decir.** “La ACF mide cuánto se parece la serie a ella misma con uno, dos, tres meses de diferencia. Arriba se ve que el log tiene memoria larga y picos cada 12 meses: la estacionalidad. Abajo, al restar el mismo mes del año anterior, la memoria se acorta. Esa diferencia estacional es la que usan los modelos de aprendizaje automático. Si usáramos el nivel, el árbol tendría que adivinar la tendencia y no puede. Con la diferencia, el modelo solo aprende el cambio.”

## 6. Descriptivo: Partición de los datos — 3 minutos

**Código**

```r
tabla_particion()
origenes("Validación")
origenes("Prueba")
```

**Salida**

| Conjunto | Periodo | Meses | Orígenes | Uso |
|---|---|---:|---:|---|
| Entrenamiento | 2007-01 a 2018-12 | 144 | — | Estimar todos los modelos |
| Validación | 2019-01 a 2021-12 | 36 | 31 | Escoger estrategia, hiperparámetros y época |
| Prueba | 2022-01 a 2024-12 | 36 | 31 | Solo reporte final |

```text
origenes("Validación") = 144:174
origenes("Prueba")     = 180:210
```

**Interpretación.** Hay 144 meses de entrenamiento, 36 de validación y 36 de prueba. Un origen es el último mes que conocemos antes de pronosticar; se pronostican 6 meses y luego el origen avanza uno. Con 36 meses quedan $36-6+1=31$ orígenes por conjunto. Cada modelo hace $31 \times 6 = 186$ pronósticos por conjunto. Los parámetros se estiman una sola vez con 2007-2018; al mover el origen solo cambian los rezagos observados, no se reestiman los parámetros.

**Qué decir.** “La partición es 144 / 36 / 36. El entrenamiento se usa para estimar; la validación para escoger estrategia, hiperparámetros, época de parada y variante del SARIMA; la prueba solo se reporta. Un origen es el último mes conocido antes de pronosticar. Como pedimos 6 meses, con 36 meses quedan 31 orígenes. Los parámetros son fijos: no se reestima al mover el origen. El árbol, la MLP y el SARIMA son recursivos: avanzan un mes a la vez con su propio pronóstico; la LSTM es MIMO, un modelo con 6 salidas. Y una regla importante: la validación se mira para escoger; la prueba no se toca hasta el final. Si uno escoge con la prueba, está haciendo trampa.”

## 7. Aprendizaje automático: Pronóstico con origen rodante — 3 minutos

**Código**

```r
w <- ventanas(y, ORI_ENTRENA)
```

**Salida**

```text
Ventanas de entrenamiento: 115 | entradas: 12 | salidas: 6 | último mes usado: 2018-12
```

**Ecuaciones**

$$
z_t = \log y_t - \log y_{t-12}
$$

$$
X_o = (z_{o-11}, \ldots, z_o), \qquad
Y_o = (z_{o+1}, \ldots, z_{o+6})
$$

$$
\log y_{o+h} = \log y_{o+h-12} + z_{o+h}, \qquad h=1,\ldots,6
$$

**Figura 7.** Pronósticos con origen rodante en validación, para $h=1$ y $h=6$.

![](08_ml_validacion.png)

**Figura 8.** Pronósticos con origen rodante en prueba, para $h=1$ y $h=6$.

![](09_ml_prueba.png)

**Interpretación.** El modelo no predice $\mu$g/m$^3$: predice $z$, la diferencia estacional en log. Para un origen $o$ recibe 12 valores pasados de $z$ y pronostica los 6 siguientes. Luego reconstruye el nivel con $\log y_{o+h} = \log y_{o+h-12} + z_{o+h}$. Como $h \le 6 < 12$, $y_{o+h-12}$ es un dato observado. Cada ventana resume 24 meses de log(PM10): 12 para los $z$ de entrada y 12 del año anterior. Hay 115 ventanas de entrenamiento. Las figuras muestran los pronósticos de los tres modelos contra el valor real; en la app se puede cambiar modelo, conjunto y horizonte.

**Qué decir.** “El aprendizaje automático aquí es aprendizaje supervisado: damos una entrada $X$ y queremos una salida $Y$. La entrada son 12 valores de $z$, la diferencia estacional de log(PM10); la salida son los 6 valores siguientes de $z$. El modelo no ve $\mu$g/m$^3$: ve cambios. Después reconstruimos el nivel sumando el log del mismo mes del año anterior, que siempre está observado porque $h \le 6$. Usamos 12 rezagos porque la estacionalidad es de 12 meses. El árbol y la MLP predicen un mes y repiten 6 veces con su propio pronóstico; la LSTM devuelve los 6 meses de una vez. Enseguida vemos por qué. Hay 115 ventanas: es poco para una red, así que usamos redes pequeñas, regularización, 5 semillas y validación.”

## 8. Aprendizaje automático: Estrategias de pronóstico — 2 minutos

**Código**

```r
estrategias <- comparar_estrategias(ml)
graf_estrategias(estrategias)
```

**Salida (RECM en log de validación, $h=1$ a $6$)**

| Modelo | Recursiva | Directa | MIMO | Gana |
|---|---:|---:|---:|---|
| Árbol | 0.1936 | 0.1946 | no aplica | Recursiva |
| MLP | 0.1750 | 0.1789 | 0.1839 | Recursiva |
| LSTM | 0.1735 | 0.1751 | 0.1715 | MIMO |

**Figura 9.** RECM de validación por horizonte y estrategia. En color, la estrategia ganadora de cada modelo.

![](13_estrategias.png)

**Interpretación.** Hay tres formas de pronosticar 6 meses. La recursiva usa un modelo de una salida ($h=1$) 6 veces: cada pronóstico entra como rezago del paso siguiente. La directa entrena 6 modelos, uno por horizonte. La MIMO entrena un solo modelo con 6 salidas. Las tres usan las mismas ventanas, la misma malla y las mismas 5 semillas, y la validación escoge una para cada modelo. El árbol no tiene MIMO porque `rpart` ajusta una sola variable de respuesta. Las diferencias son pequeñas, sobre todo en el árbol (0.1936 frente a 0.1946).

**Qué decir.** “Antes de mirar los modelos hay que decidir cómo se llega a 6 meses. La recursiva avanza paso a paso con su propio pronóstico; su riesgo es que arrastra el error. La directa entrena un modelo por horizonte: no arrastra error, pero hay que entrenar 6 modelos. La MIMO devuelve los 6 meses de una vez. Probamos las tres y la validación escogió: recursiva para el árbol y la MLP, MIMO para la LSTM. El árbol no tiene MIMO porque `rpart` solo maneja una salida. La prueba no participó en esa elección.”

## 9. Aprendizaje automático: Modelos elegidos — 4 minutos

**Código**

```r
redes <- readRDS(file.path(raiz, "data", "redes.rds"))
tabla_ml
```

**Salida**

| Modelo | Estrategia | Hiperparámetros | Parámetros | Épocas | Combinaciones | Tiempo búsqueda | Tiempo modelo |
|---|---|---|---:|---|---:|---:|---:|
| Árbol | recursiva | profundidad 2, mínimo 5 por hoja, cp = 0.001 | 4 hojas en 1 árbol | - | 54 | 0.89 s | menos de 0.01 s |
| MLP | recursiva | 1 capa de 32, dropout 0.2, lr 0.001, L2 0.001 | 449 por red $\times$ 5 semillas | 66, 1, 1, 74, 18 | 32 | 625.33 s | 17.26 s |
| LSTM | MIMO | 16 unidades, dropout 0, lr 0.01, L2 0.001 | 1.318 por red $\times$ 5 semillas | 36, 58, 36, 36, 14 | 16 | 694.74 s | 47.11 s |

**Interpretación.** El árbol es CART con `rpart`: parte las ventanas con preguntas del tipo “¿$z_{11} \ge 0.1126$?” y en cada hoja predice el promedio de $z$. Es un solo árbol que se reutiliza en los 6 pasos. La MLP tiene una capa oculta de 32 neuronas con ReLU, una entrada de 12 rezagos y una salida, también reutilizada 6 veces; usa dropout y L2 para regularizar. La LSTM procesa la ventana como una secuencia de 12 pasos con 16 unidades y memoria, y devuelve 6 salidas; tiene compuertas de entrada, olvido y salida. Las redes usan Adam, lotes de 16, máximo 400 épocas, parada temprana con paciencia 30 y 5 semillas cuyas predicciones se promedian. La validación escoge estrategia, hiperparámetros y época; la prueba no se toca. Las épocas de las redes varían entre semillas porque cada una se detiene cuando su validación deja de mejorar.

**Qué decir.** “El árbol es un diagrama de decisiones: si se cumple una condición, baja por una rama; la hoja es el promedio histórico de ese grupo. Es muy interpretable, pero rígido. La MLP es un conjunto de combinaciones lineales con una no linealidad, ReLU; no tiene memoria temporal, ve la ventana como un vector. La LSTM lee la ventana mes a mes y decide qué recordar y qué olvidar; es más flexible, pero más fácil de sobreajustar. ReLU deja pasar los valores positivos y corta los negativos; dropout apaga neuronas al azar; L2 castiga pesos grandes; la parada temprana corta el entrenamiento cuando la validación deja de mejorar. Las tres usan la misma entrada y la misma partición. El árbol tiene 4 hojas; la MLP, 449 parámetros por red y 5 semillas; la LSTM, 1.318 por red y 5 semillas. Esa diferencia de capacidad es clave para entender los resultados. Y no se confundan: 5 semillas no son 5 modelos distintos; son 5 arranques aleatorios del mismo modelo que se promedian para reducir la variabilidad.”

## 10. Aprendizaje automático: Error por horizonte — 2 minutos

**Código**

```r
tabla_global(pron, "Validación")
tabla_global(pron, "Prueba")
```

**Salida (RECM en log, $h=1$ a $6$)**

| Modelo | Validación | Prueba |
|---|---:|---:|
| Árbol | 0.1936 | 0.1887 |
| MLP | 0.1750 | 0.1926 |
| LSTM | 0.1715 | 0.1957 |
| Ingenuo estacional | 0.2048 | 0.1808 |
| SARIMA elegido | 0.1650 | 0.1547 |

**RECM en log por horizonte, prueba**

| Modelo | $h=1$ | $h=2$ | $h=3$ | $h=4$ | $h=5$ | $h=6$ |
|---|---:|---:|---:|---:|---:|---:|
| Árbol | 0.1940 | 0.1917 | 0.1903 | 0.1903 | 0.1884 | 0.1768 |
| MLP | 0.1924 | 0.1934 | 0.1969 | 0.1978 | 0.1941 | 0.1804 |
| LSTM | 0.2039 | 0.2056 | 0.2019 | 0.1936 | 0.1860 | 0.1820 |

**Interpretación.** La LSTM es la mejor en validación (0.1715) y la peor en prueba (0.1957). El árbol es el mejor de los tres en prueba (0.1887), aunque en validación era el peor. El ingenuo estacional, que no aprende nada, supera a los tres en prueba (0.1808). El SARIMA elegido supera a todos (0.1547). La validación es optimista porque con ella se escogieron estrategia, hiperparámetros y épocas; la prueba es el resultado honesto. Con 115 ventanas, 1.318 parámetros por red y 5 semillas, el sobreajuste de la LSTM es esperable; el árbol, con 4 hojas, tiene más sesgo (se equivoca más en promedio) pero menos varianza (es más estable). En prueba, los tres modelos de ML tienen su menor RECM en $h=6$; en validación, las redes lo tienen en $h=1$ y el árbol es casi plano (0.193 a 0.195). El error no siempre sube con el horizonte. No se cambia el modelo mirando la prueba: sería fuga de información.

**Qué decir.** “Aquí está la lectura honesta. Si miran solo validación, la LSTM parece la ganadora; si miran prueba, la LSTM queda última. El árbol, el más simple, gana entre los tres en prueba. Y el ingenuo estacional, que simplemente repite el mismo mes del año anterior, supera a los tres modelos de ML. Eso no invalida el ejercicio: con 115 ventanas y una estacionalidad tan fuerte, las redes flexibles no tienen ventaja. La lección es que el modelo debe representar la estructura de la serie, no solo ser flexible. La validación sirve para escoger; la prueba solo para reportar. Y el error no siempre sube con el horizonte: depende de dónde el modelo acierta mejor.”

## 11. Aprendizaje automático: Búsqueda de hiperparámetros — 2 minutos

**Código**

```r
# Árbol: expand.grid(maxdepth = 1:6, minbucket = c(5,10,15), cp = c(0.001,0.01,0.03))
# MLP:  unidades 4/8/16/32, capas 1:2, dropout 0/0.2, lr 0.001/0.005
# LSTM: unidades 4/8/16/32, dropout 0/0.2, lr 0.005/0.01
```

**Salida**

```text
Estrategia ganadora de cada modelo:
Árbol: 54 combinaciones, 0.89 s
MLP:   32 combinaciones x 5 semillas, 625.33 s
LSTM:  16 combinaciones x 5 semillas, 694.74 s
```

**Interpretación.** La búsqueda del árbol es la más barata: 54 combinaciones y 0.89 s. La MLP y la LSTM tardan 10.4 y 11.6 minutos, respectivamente, porque cada combinación se entrena con 5 semillas y varias épocas. Esos tiempos son solo de la estrategia ganadora: con todas las estrategias suman cerca de 62 y 104 minutos. Son aproximados, porque las redes se entrenaron en varios procesos a la vez. El tiempo de búsqueda no es lo mismo que el tiempo de ajuste final: la búsqueda prueba muchas configuraciones; el ajuste final entrena una sola. Las redes también tienen muchos más parámetros. Con 115 ventanas, el presupuesto de varianza es limitado: más capacidad no se traduce automáticamente en mejor prueba.

**Qué decir.** “La búsqueda de hiperparámetros es la parte que uno tiende a subestimar. El árbol prueba 54 combinaciones y tarda menos de un segundo. La MLP prueba 32 combinaciones por 5 semillas y tarda unos 10 minutos. La LSTM prueba 16 combinaciones por 5 semillas y tarda casi 12 minutos. Y eso por cada estrategia: la directa cuesta varias veces más, porque entrena 6 redes. No es solo el error: el costo de búsqueda y el número de parámetros importan. Si dos modelos tienen un error parecido, el más simple y barato es preferible. Y probar más combinaciones no garantiza mejor resultado si hay pocos datos: por eso la red no gana solo por ser más grande.”

## 12. Aprendizaje automático: Árbol de regresión — 1 minuto

**Código**

```r
graf_arbol(arbol$modelo[[1]], h = 1)
```

**Figura 10.** Árbol de regresión, el mismo en los 6 pasos.

![](07_arbol.png)

**Interpretación.** Cada nodo tiene una condición; si se cumple, se baja por la izquierda. La raíz divide por $z_{11}$ en 0.1126. Como la estrategia es recursiva, el árbol es el mismo en los 6 pasos; lo que cambia es la ventana de entrada, que incorpora los pronósticos anteriores. Cada hoja muestra el promedio de $z$ que predice y el número de ventanas ($n$). El árbol tiene profundidad 2 y 4 hojas. Es fácil de explicar, pero no extrapola: por eso se modela $z$ y no el nivel.

**Qué decir.** “En la app se ve el árbol, que es el mismo para los 6 horizontes. Cada nodo es una pregunta; la hoja es el promedio de las ventanas que caen allí. Es un modelo muy interpretable: uno puede contar la regla. Pero esa misma simplicidad es su límite: con profundidad 2, el árbol es un modelo de cuatro grupos. Aun así, en prueba fue el mejor de los tres modelos de ML. Eso muestra que, con pocos datos, la regularización importa más que la capacidad.”

## 13. Cierre: entrega a la parte de SARIMA — 1 minuto

**Interpretación.** El recorrido de esta parte fue: datos, serie, estacionalidad, log, partición, formulación de aprendizaje automático, estrategias de pronóstico y los tres modelos (árbol, MLP y LSTM). Los tres modelos de ML no superan al ingenuo estacional en prueba; el árbol es el más estable de los tres, la LSTM la más sobreajustada. La estacionalidad es el factor dominante y se representa mejor con un modelo que la incluya explícitamente. La parte siguiente muestra que el SARIMA elegido, con diferencia estacional y componentes estacionales, supera a todos en prueba.

**Qué decir.** “Con esto termino mi parte. La conclusión es que la estacionalidad manda: el ingenuo estacional es un rival fuerte y los modelos de ML no lo superan con 115 ventanas. El árbol es el más interpretable y estable; la LSTM es la más flexible pero la que más sobreajusta. La siguiente parte muestra que el SARIMA, al representar la estacionalidad de forma explícita, logra el menor error en prueba. Gracias.”
