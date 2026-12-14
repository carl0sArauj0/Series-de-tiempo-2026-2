# Guía de exposición: ISE con ARMA, ARIMA y SARIMA

**Idea central:** el ISE tiene tendencia y estacionalidad anual. Un ARIMA regular deja esa estacionalidad en los residuales; el SARIMA la recoge y logra un error a 6 meses cercano al de las redes neuronales, con muchísimo menor costo computacional.

**Reparto:** Parte 1, 6 minutos; Parte 2, 6 minutos; 2 minutos de cierre y preguntas.

| Parte | Bloques | Tiempo |
|---|---|---|
| 1 | Datos, descriptivo, raíz unitaria, ARMA/ARIMA, elección de órdenes | 6 min |
| 2 | SARIMA, residuales, COVID, validación, comparación con redes, pronóstico | 6 min |

---

# Parte 1. De la serie al modelo

## 1. Datos y problema

**Qué decir:** trabajamos con el ISE mensual del DANE, enero 2005 a junio 2026, 258 observaciones. El objetivo es pronosticar el nivel a 6 meses. La serie se modela en logaritmos y se diferencia una vez; la validación usa la misma partición del cuaderno de redes: entrenamiento hasta febrero de 2022 y prueba desde marzo de 2022.

```text
Observaciones: 258 | 2005-1 a 2026-6
```

![Serie original y logaritmo](presentacion/01_serie.png)

**Interpretación:** la serie tiene tendencia creciente, un patrón anual marcado y una amplitud que aumenta con el nivel. El logaritmo estabiliza la varianza y convierte la estacionalidad multiplicativa en aditiva; la diferencia elimina la tendencia. La serie no se desestacionaliza: la estacionalidad se modela con el componente SARIMA.

## 2. Descriptivo mínimo: ACF y PACF

**Qué decir:** antes de elegir órdenes miramos la dependencia temporal de `diff(log(ISE))`.

![ACF y PACF de la serie diferenciada](presentacion/02_acf_pacf.png)

**Salida e interpretación:**
- La ACF es significativa en 1, 2 y 3, y vuelve a crecer en 12, 24 y 36. En 12 vale aproximadamente 0.86.
- La PACF se corta en 1 y 2, pero tiene un pico en 11-12.
- **Lectura:** hay una parte regular de orden bajo y una parte estacional de periodo 12. No es un AR o MA puro: la ACF y la PACF decaen, lo que sugiere un ARMA con componente estacional.
- **Consecuencia:** se buscan ARMA/ARIMA con `p, q ≤ 3` y luego un SARIMA con `D = 1`. La parte estacional no se puede ignorar.

## 3. Raíz unitaria: d y D

### 3.1 Serie en niveles

**Salida completa de las pruebas:**

| Prueba | `log(ISE)` | `diff(log(ISE))` | Lectura |
|---|---|---|---|
| ADF, 6 rezagos | DF = −4.098, p = 0.010 | DF = −8.895, p = 0.010 | rechaza raíz unitaria |
| ADF, 12 rezagos (BIC) | tau3 = −2.5545, crítico 5 % = −3.42 | — | **no rechaza** raíz unitaria |
| KPSS | 0.5505, p = 0.01 | 0.0436, p = 0.10 | rechaza / no rechaza estacionariedad |
| `ndiffs` | 1 | — | una diferencia regular |

**Interpretación:** la ADF con 6 rezagos rechaza, pero con 12 rezagos (los que elige BIC) no. La diferencia no es un capricho: con datos mensuales, 6 rezagos no alcanzan a limpiar la autocorrelación del rezago 12, y el estadístico se infla. Al incluir 12 rezagos, tau3 = −2.55 queda por encima de −3.42 y no se puede rechazar la raíz unitaria. La KPSS, que tiene la hipótesis nula opuesta, rechaza estacionariedad en tendencia. Las dos pruebas apuntan a `d = 1`, y `ndiffs` lo confirma.

### 3.2 Diferencia estacional

**Salida:**

```text
nsdiffs (seas, OCSB, CH) = 1 0 0
AR(12): ar1 = -0.081 (p = 0.008), ar2 = -0.082 (p = 0.004),
        ar12 = 0.854 (p < 0.001), intercepto = 0.0029 (p = 0.535)
Módulos de las 12 raíces: 1.0060 - 1.0266
```

**Interpretación:** las tres pruebas de diferencia estacional no coinciden. La prueba `seas` dice 1; OCSB y CH dicen 0. Por eso no se decide solo con `nsdiffs`. El AR(12) con los rezagos 1, 2 y 12 libres tiene `phi12 = 0.854` y sus 12 raíces quedan entre 1.006 y 1.027, prácticamente sobre el círculo unitario. Eso es una raíz unitaria estacional: hace falta `(1 − B^12)`, es decir `D = 1`.

### 3.3 ¿Sigue haciendo falta d = 1 después de D = 1?

**Salida:**

| Muestra | ADF sobre `(1 − B^12)log(ISE)` | KPSS | Lectura |
|---|---|---|---|
| Completa | DF = −4.259, p = 0.010 | 0.2885, p = 0.10 | estacionaria |
| Hasta dic-2019 | DF = −2.641, p = 0.309 | 0.8472, p = 0.01 | raíz unitaria |

Y sobre `(1 − B)(1 − B^12)log(ISE)`:

```text
ADF: DF = -6.729, p = 0.010
KPSS: 0.0175, p = 0.10
ndiffs = 0, nsdiffs = 0
```

**Interpretación:** con toda la muestra, la diferencia estacional sola parece suficiente; sin COVID, no. El choque de 2020 infla el rechazo de la raíz unitaria. Se mantiene `d = 1` por coherencia con el ARIMA y con las pruebas, y la variante `d = 0` se compara fuera de muestra en la validación. No se elige `d = 1` por comodidad: es la opción conservadora y luego se verifica que la alternativa no gane de forma significativa.

## 4. ARMA: estimación, elección y residuales

### 4.1 Cómo se eligieron p y q

Se estiman **todos** los ARMA(p,q) con `p, q ≤ 3` sobre `diff(log(ISE))`, con media. Para cada uno se calculan AICc, BIC, el p-valor máximo de los coeficientes, la significancia conjunta, la causalidad, la invertibilidad y Ljung-Box en 24 y 36 rezagos. La regla es: entre los modelos con todos los coeficientes significativos, causales e invertibles, elegir el de menor AICc que pase Ljung-Box; si ninguno pasa, usar el menor AICc.

**Cómo leer la tabla:** `k` es el número de coeficientes ARMA estimados (se usa como `fitdf` en Ljung-Box); AICc y BIC castigan la complejidad, con BIC más severo; `max p` es el mayor p-valor de los coeficientes; `causal`/`invertible` exige raíces fuera del círculo; `LB24` y `LB36` son los p-valores de Ljung-Box con grados de libertad `24 − k` y `36 − k`.

**Tabla de los 10 de menor AICc:**

| Modelo | k | AICc | BIC | max p | ¿Todos significativos? | LB24 | LB36 |
|---|---:|---:|---:|---:|---|---:|---:|
| ARMA(3,2) | 5 | −802.29 | −777.90 | 0.1451 | No | 0 | 0 |
| **ARMA(1,2) ma1=0** | 2 | **−800.49** | **−786.45** | **0.0000** | **Sí** | 0 | 0 |
| ARMA(3,3) | 6 | −800.17 | −772.36 | 0.9154 | No | 0 | 0 |
| ARMA(1,2) | 3 | −800.08 | −782.58 | 0.2065 | No | 0 | 0 |
| ARMA(2,3) ar1=0 | 4 | −799.70 | −778.74 | 0.0038 | Sí | 0 | 0 |
| ARMA(2,2) | 4 | −798.12 | −777.16 | 0.7173 | No | 0 | 0 |
| ARMA(1,3) | 4 | −798.05 | −777.09 | 0.7973 | No | 0 | 0 |
| ARMA(2,3) | 5 | −797.74 | −773.35 | 0.6826 | No | 0 | 0 |
| ARMA(3,1) ar2=0 | 3 | −796.89 | −779.39 | 0.0016 | Sí | 0 | 0 |
| ARMA(3,1) | 4 | −795.86 | −774.90 | 0.3021 | No | 0 | 0 |

**Por qué no se elige ARMA(3,2):** tiene el menor AICc, pero su p-valor máximo es 0.145; al menos un coeficiente no es significativo. Un AICc menor no compensa un parámetro que no se distingue de cero. Lo mismo pasa con ARMA(3,3) y ARMA(1,2) completos.

**Por qué ARMA(1,2) con ma1 = 0:** al estimar el ARMA(1,2) completo, `ma1` no es significativo (p ≈ 0.21). La función `depurar` lo fija en 0 y reestima; el modelo queda con `ar1`, `ma1 = 0`, `ma2` y la media. Es un ARMA(1,2) restringido, más simple y con todos los coeficientes significativos.

**Coeficientes:**

```text
ar1       = -0.542  (ee = 0.062, p < 0.001)
ma2       = -0.654  (ee = 0.049, p < 0.001)
intercept =  0.0028 (ee = 0.0007, p < 0.001)
AICc = -800.49, BIC = -786.45
```

**Interpretación:** la media 0.0028 es el crecimiento mensual medio de `diff(log(ISE))`, aproximadamente 0.28 % mensual. El AR(1) negativo (−0.542) y el MA(2) negativo (−0.654) generan reversión: un choque positivo tiende a corregirse al mes siguiente y, con el MA(2), al segundo mes. El modelo no tiene raíz MA(1) porque `ma1 = 0`.

### 4.2 Raíces y círculo unitario

![Raíces del ARMA y del SARIMA](presentacion/03_raices.png)

**Salida:** la raíz AR vale −1.845; las raíces MA valen ±1.236. Todos los módulos son mayores que 1.

**Interpretación:** el ARMA es causal (raíces de `phi(z)` fuera del círculo) e invertible (raíces de `theta(z)` fuera del círculo). No hay raíces sobre el círculo ni cancelación AR-MA. Esto es requisito para que el modelo tenga representación MA infinita y para que el pronóstico sea estable.

### 4.3 Residuales del ARMA

**Salida:**

| Prueba | Estadístico | p-valor | Lectura |
|---|---:|---:|---|
| Ljung-Box 12 | Q = 182.34 (gl = 10) | < 0.001 | rechaza ruido blanco |
| Ljung-Box 24 | Q = 351.28 (gl = 22) | < 0.001 | rechaza |
| Ljung-Box 36 | Q = 516.59 (gl = 34) | < 0.001 | rechaza |
| Ljung-Box residuales² | Q = 192.32 (gl = 22) | < 0.001 | heteroscedasticidad |
| Jarque-Bera | 100.08 (gl = 2) | < 0.001 | no normalidad |

**Interpretación:** la ACF y la PACF residuales conservan picos en 12 y 24; los residuales no son ruido blanco. El modelo regular no captura la estacionalidad. Jarque-Bera y el QQ muestran colas pesadas, asociadas al choque de 2020. El CUSUM se mantiene dentro de bandas (media estable), pero el CUSUMSQ se sale en 2020 (cambio de varianza). **Conclusión: el ARMA no es adecuado; sirve para motivar el SARIMA.**

## 5. ARIMA: equivalencia y por qué falla

### 5.1 Equivalencia con el ARMA

**Salida:**

```text
ar1   = -0.542  (p < 0.001)
ma2   = -0.654  (p < 0.001)
drift =  0.0028 (p < 0.001)
```

**Interpretación:** al ajustar sobre `log(ISE)` con `d = 1` y deriva, los coeficientes ARMA son idénticos a los del ARMA sobre `diff(log(ISE))`. La media del ARMA se convierte en la deriva del ARIMA. Esto confirma que la diferencia regular está bien aplicada y que el problema no es de estimación, sino de especificación estacional.

### 5.2 Candidatos ARIMA

**Salida (los 8 de menor AICc):**

| Modelo | k | AICc | BIC | max p | LB24 | LB36 |
|---|---:|---:|---:|---:|---:|---:|
| ARIMA(3,1,2) | 5 | −802.29 | −777.90 | 0.1451 | 0 | 0 |
| ARIMA(3,1,3) | 6 | −800.17 | −772.36 | 0.9154 | 0 | 0 |
| ARIMA(1,1,2) | 3 | −800.08 | −782.58 | 0.2065 | 0 | 0 |
| ARIMA(2,1,2) | 4 | −798.12 | −777.16 | 0.7173 | 0 | 0 |
| ARIMA(1,1,3) | 4 | −798.05 | −777.09 | 0.7973 | 0 | 0 |
| ARIMA(2,1,3) | 5 | −797.74 | −773.35 | 0.6826 | 0 | 0 |
| ARIMA(3,1,1) | 4 | −795.86 | −774.90 | 0.3021 | 0 | 0 |
| ARIMA(0,1,3) | 3 | −793.95 | −776.45 | 0.0392 | 0 | 0 |

```text
Pasan Ljung-Box en 24 rezagos: 0
```

**Interpretación:** ningún ARIMA(p,1,q) con `p, q ≤ 3` pasa Ljung-Box. Subir el orden regular no arregla el problema. ARIMA(0,1,3) tiene todos los coeficientes significativos, pero AICc más alto y Ljung-Box p = 0. El problema no es el orden: falta el rezago 12.

### 5.3 Residuales del ARIMA

**Salida:**

```text
ACF residual en 12, 24 y 36: 0.775, 0.703, 0.693
```

**Interpretación:** los picos estacionales son enormes y no decaen. Un ARIMA regular no tiene ningún término que actúe en el rezago 12; sus raíces y coeficientes solo cubren rezagos 1-3. La memoria estacional queda intacta. Por eso el pronóstico del ARIMA es casi una línea con deriva.

**Pronóstico ARIMA vs SARIMA:**

| Mes | ARIMA | SARIMA |
|---|---:|---:|
| jul 2026 | 127.70 | 130.39 |
| oct 2026 | 129.52 | 131.53 |
| dic 2026 | 130.18 | 146.60 |
| ene 2027 | 130.50 | 123.04 |
| jun 2027 | 132.36 | 131.48 |

**Interpretación:** el ARIMA crece casi linealmente (127.7 → 132.4) y no reproduce ni el pico de diciembre ni la caída de enero. El SARIMA sí: 146.6 en diciembre y 123.0 en enero. Esa es la evidencia visual de que la estacionalidad quedó fuera del ARIMA.

**Por qué al ARIMA le va tan mal:** no es un problema de optimización ni de datos. Es un problema de **especificación**: la serie tiene una raíz unitaria estacional y una correlación fuerte en el rezago 12, y el ARIMA no incluye `(1 − B^12)` ni términos SAR/SMA. Con `d = 1` solamente, el modelo confunde la estacionalidad con ruido y deja residuos correlacionados. El AICc del ARIMA no es comparable con el del SARIMA porque las series diferenciadas son distintas; la comparación válida es fuera de muestra y con los residuales.

## 6. Resumen de la elección de órdenes

| Orden | Elección | Razón |
|---|---|---|
| `d` | 1 | ADF con 12 rezagos no rechaza; KPSS rechaza estacionariedad; `ndiffs = 1` |
| `D` | 1 | `nsdiffs` ambiguo; AR(12) con raíces de módulo 1.006–1.027; residuales del ARIMA con picos en 12 |
| `p` | 0 | El AR(1) del SARIMA no es significativo; el ARMA regular ya se agota con MA |
| `q` | 2 | ACF/PACF con cortes en 1-2; MA(1) y MA(2) significativos |
| `P` | 0 | Los modelos con `P = 1` tienen al menos un coeficiente no significativo (max p entre 0.054 y 0.536) |
| `Q` | 1 | ACF estacional se corta en 12 y la PACF decae en 12, 24, 36: MA estacional de orden 1 |

## Preguntas frecuentes de la Parte 1

- **¿Por qué logaritmo?** La varianza crece con el nivel y la estacionalidad es multiplicativa; el análisis descriptivo previo ya había sustentado el log.
- **¿Por qué d = 1 si la ADF rechaza con 6 rezagos?** Con 12 rezagos, que son los que elige BIC, no rechaza; la KPSS rechaza estacionariedad y `ndiffs` da 1.
- **¿Por qué no D = 1 desde el principio?** Porque `nsdiffs` no coincide; la evidencia fuerte es el AR(12) y los residuales del ARIMA.
- **¿Por qué ARMA(1,2) si `ma1 = 0`?** La estimación completa dejaba `ma1` no significativo; al fijarlo en 0 queda un modelo más simple con la misma verosimilitud.
- **¿Por qué no quedarse con el ARIMA?** Porque sus residuales mantienen la estacionalidad, Ljung-Box rechaza y el pronóstico no reproduce el patrón anual.
- **¿No sería mejor subir p y q?** No: ningún ARIMA con `p, q ≤ 3` pasa Ljung-Box; el problema es el rezago 12, no el orden regular.

---

# Parte 2. SARIMA, validación y decisión

## 7. SARIMA: estimación y elección

### 7.1 Cómo se eligieron P y Q

Se estiman 36 SARIMA con `p, q ≤ 2` y `P, Q ≤ 1`, con `d = D = 1` y `lambda = 0`. La regla es la misma del ARMA: coeficientes significativos, causalidad, invertibilidad, Ljung-Box y menor AICc.

**Cómo leer la tabla:** `k` es el número de coeficientes ARMA estimados (se usa como `fitdf` en Ljung-Box); AICc y BIC castigan la complejidad, con BIC más severo; `max p` es el mayor p-valor de los coeficientes; `causal`/`invertible` exige raíces fuera del círculo; `LB24` y `LB36` son los p-valores de Ljung-Box con grados de libertad `24 − k` y `36 − k`.

**Tabla de los 10 de menor AICc:**

| Modelo | k | AICc | BIC | max p | ¿Todos significativos? | LB24 | LB36 |
|---|---:|---:|---:|---:|---|---:|---:|
| SARIMA(0,1,2)(1,1,1) | 4 | −1170.54 | −1153.29 | 0.0665 | No | 0.493 | 0.511 |
| SARIMA(1,1,2)(1,1,1) | 5 | −1169.46 | −1148.80 | 0.5361 | No | 0.611 | 0.639 |
| SARIMA(2,1,0)(1,1,1) | 4 | −1169.30 | −1152.05 | 0.0536 | No | 0.489 | 0.496 |
| SARIMA(1,1,1)(1,1,1) | 4 | −1169.28 | −1152.03 | 0.0583 | No | 0.178 | 0.233 |
| **SARIMA(0,1,2)(0,1,1)** | 3 | **−1169.23** | **−1155.40** | **0.0077** | **Sí** | 0.355 | 0.517 |
| SARIMA(1,1,2)(0,1,1) | 4 | −1167.86 | −1150.61 | 0.6886 | No | 0.391 | 0.589 |
| SARIMA(2,1,2)(1,1,1) | 6 | −1167.71 | −1143.67 | 0.7915 | No | 0.490 | 0.551 |
| SARIMA(1,1,1)(0,1,1) | 3 | −1167.70 | −1153.87 | 0.0009 | Sí | 0.144 | 0.295 |
| SARIMA(2,1,0)(0,1,1) | 3 | −1167.63 | −1153.79 | 0.0051 | Sí | 0.322 | 0.482 |
| SARIMA(2,1,1)(1,1,1) | 5 | −1167.57 | −1146.92 | 0.2921 | No | 0.471 | 0.531 |

**Por qué no se eligen los cuatro primeros:** los cuatro tienen `P = 1` y al menos un coeficiente no significativo (max p entre 0.054 y 0.536; en tres de ellos `Phi1` ronda 0.05–0.07). Aunque su AICc es apenas 0.05–1.31 unidades menor, no se justifica un parámetro estacional que no se distingue de cero. El primero que cumple todas las condiciones es SARIMA(0,1,2)(0,1,1), y además tiene el menor BIC (−1155.40) de la tabla.

**Por qué p = 0, q = 2:** la parte regular no necesita AR; los dos MA capturan la dependencia de corto plazo. **Por qué P = 0, Q = 1:** la ACF estacional se corta después de 12 y la PACF decae en 12, 24 y 36; eso es un MA estacional de orden 1. Un AR estacional (`P = 1`) no aporta.

### 7.2 Coeficientes e interpretación

```text
ma1  = -0.172  (ee = 0.065, p = 0.008)
ma2  = -0.227  (ee = 0.072, p = 0.002)
sma1 = -0.865  (ee = 0.057, p < 0.001)
AICc = -1169.23, BIC = -1155.40
```

Ecuación estimada:

```text
(1 - B)(1 - B^12) log(ISE)_t =
  (1 - 0.172 B - 0.227 B^2)(1 - 0.865 B^12) Z_t
```

**Interpretación:** los dos MA regulares son negativos y significativos: un choque positivo se corrige en los dos meses siguientes. El SMA es −0.865, muy cercano a −1. Eso significa que `1 − 0.865 B^12` está cerca de `1 − B^12`: la parte estacional estimada casi cancela la diferencia estacional. Es una señal de que `D = 1` está en el límite y explica por qué la variante `d = 0` queda parecida en prueba. Aun así, el modelo con `D = 1` es coherente con las pruebas y con el ARIMA, y no pierde de forma significativa.

**Raíces:** MA regulares 1.754 y 2.514; MA estacional 1.156. Todas fuera del círculo: el modelo es invertible y estable.

**Ajuste:** el gráfico de valores reales vs ajustados sigue el nivel y el patrón anual; los mayores errores están en 2020, donde el modelo no tiene una variable de intervención.

### 7.3 `auto.arima` como referencia

```text
Libre:        (3,0,0)(0,1,1)12 con deriva
Con d = D = 1: (0,1,2)(0,1,1)12

Coeficientes del modelo libre:
ar1 = 0.785 (p < 0.001), ar2 = -0.044 (p = 0.581),
ar3 = 0.171 (p = 0.008), sma1 = -0.843 (p < 0.001),
drift = 0.0027 (p < 0.001)
```

**Interpretación:** con `d = D = 1`, `auto.arima` elige exactamente el mismo modelo. Libre elige (3,0,0)(0,1,1) con deriva, pero su `ar2` tiene p = 0.58 y no es significativo. Esto refuerza que el modelo elegido no es un capricho de la búsqueda manual.

## 8. Residuales del SARIMA

![Residuales del SARIMA](presentacion/04_residuales.png)

**Salida:**

| Prueba | Estadístico | p-valor | Lectura |
|---|---:|---:|---|
| Ljung-Box 12 | Q = 12.97 (gl = 9) | 0.164 | no hay autocorrelación |
| Ljung-Box 24 | Q = 22.80 (gl = 21) | 0.355 | no hay autocorrelación |
| Ljung-Box 36 | Q = 31.99 (gl = 33) | 0.517 | no hay autocorrelación |
| Ljung-Box residuales² | Q = 20.24 (gl = 21) | 0.506 | varianza estable |
| Jarque-Bera | 5888.6 (gl = 2) | < 0.001 | no normalidad |

**Interpretación panel por panel:**
- **Serie de residuales:** centrada en cero, sin tendencia; los picos grandes son marzo y abril de 2020.
- **ACF y PACF:** dentro de las bandas en casi todos los rezagos; ya no quedan picos en 12 ni 24. Es la diferencia clave frente al ARMA/ARIMA.
- **QQ normal:** los puntos se separan de la línea en las colas; hay exceso de valores extremos.
- **CUSUM:** dentro de las bandas; la media de los residuales es estable.
- **CUSUMSQ:** se sale de las bandas en 2020; hay un cambio de varianza asociado al COVID.

**Conclusión:** el modelo captura la dependencia regular y estacional. El rechazo de normalidad y la salida de CUSUMSQ no vienen de una mala especificación general, sino del choque de 2020. Es una limitación, no un fallo del SARIMA.

## 9. Efecto del COVID

**Salida:**

| Coeficiente | Sin dummies | Con dummies | p-valor |
|---|---:|---:|---:|
| ma1 | −0.172 | −0.427 | < 0.001 |
| ma2 | −0.227 | 0.110 | 0.236 |
| sma1 | −0.865 | −0.835 | < 0.001 |
| mar20 | — | −0.056 | < 0.001 |
| abr20 | — | −0.187 | < 0.001 |
| may20 | — | −0.112 | < 0.001 |

**Residuales del modelo con dummies:** Ljung-Box 12 p = 0.00075; Ljung-Box 24 p = 0.0015; Jarque-Bera p < 0.001.

**Interpretación:** los tres impulsos son significativos, pero el modelo empeora: `ma2` deja de ser significativo, Ljung-Box vuelve a rechazar y quedan residuales grandes en abril-junio de 2020 y mayo-junio de 2021. Tres dummies no describen el choque ni la recuperación. Un análisis de intervención completo es tema del capítulo 8; aquí se reporta como limitación y no se usa para el pronóstico final.

## 10. Validación a 6 meses

**Diseño:** 206 observaciones de entrenamiento; prueba desde marzo de 2022; 47 orígenes; se pronostica `Y[t+6]` y se compara con el valor real. Los parámetros se estiman una vez con el entrenamiento y se reutilizan en cada origen (no se reestima con cada nuevo dato).

![Prueba a 6 meses](presentacion/05_validacion.png)

**Métricas:** RMSE penaliza más los errores grandes; MAE es el error absoluto promedio; MAPE es el error porcentual. Las tres se calculan sobre los 47 pronósticos a 6 meses, en puntos del ISE.

**Salida:**

| Modelo | RMSE | MAE | MAPE (%) |
|---|---:|---:|---:|
| SARIMA d = 0 (1,0,0)(0,1,1)+deriva | 3.180 | 2.588 | 2.105 |
| **SARIMA** | **3.438** | **2.767** | **2.247** |
| Ingenuo estacional | 3.505 | 2.872 | 2.324 |
| ARIMA | 6.248 | 4.965 | 4.028 |
| Persistencia | 8.652 | 7.274 | 5.844 |

**Interpretación de cada fila:**
- **SARIMA:** 3.44 puntos de error medio; mejora 60.3 % frente a la persistencia. Es la referencia paramétrica.
- **SARIMA d = 0:** 3.18, apenas 0.26 mejor. La diferencia no es significativa (DM p = 0.48) y su AIC no es comparable con el de `d = 1`.
- **Ingenuo estacional:** 3.51; el SARIMA le gana por poco. Es un rival fuerte porque el patrón anual es muy estable.
- **ARIMA:** 6.25; casi el doble de error que el SARIMA. No captura diciembre/enero.
- **Persistencia:** 8.65; línea base del cuaderno de redes.

**Diebold-Mariano:**

```text
SARIMA vs Ingenuo estacional: DM = -0.12, p = 0.9075
SARIMA vs SARIMA d=0:          DM =  0.71, p = 0.4801
SARIMA vs ARIMA:               DM = -3.58, p = 0.0008
```

**Interpretación:** la única diferencia significativa es contra el ARIMA. Contra el ingenuo estacional y contra `d = 0` no hay evidencia de diferencia. Frente a LSTM y MLP la diferencia tampoco es significativa. El SARIMA no es “el mejor en todo”, pero está en el grupo de los que predicen bien.

## 11. Comparación con redes neuronales

![Error y tiempo de búsqueda](presentacion/07_comparacion.png)

| Modelo | RECM | Mejora vs persistencia | Parámetros | Búsqueda | Tiempo búsqueda | Tiempo modelo |
|---|---:|---:|---|---:|---:|---:|
| LSTM | 3.153 | 63.6 % | 1.297 | 24 combos; random + Hyperband | 1.044 s (17.4 min) | 41 s |
| MLP | 3.184 | 63.2 % | 273 | 60 combos; random + Hyperband | 491 s (8.2 min) | 17 s |
| **SARIMA** | **3.438** | **60.3 %** | **3** | 36 modelos | **2.4 s** | **0.04 s** |
| Árbol | 6.501 | 24.9 % | profundidad 9 | 45 combos × 8 experimentos | 2.5 s | 0.4 s |
| Persistencia | 8.652 | 0 % | 0 | — | — | — |

**Nota sobre los datos:** el Rmd lee `resultados_ml_h6.csv` si existe; en este repositorio no está, así que su tabla automática muestra solo SARIMA, ARIMA, ingenuo y persistencia. Los valores de LSTM, MLP y Árbol de esta guía vienen del cuaderno de redes, con la misma partición.

**Interpretación de la tabla:**
- **Error:** LSTM y MLP son las mejores, pero la ventaja sobre el SARIMA es de 0.25–0.29 puntos de RECM (7-8 % relativo). El árbol queda muy atrás: aunque su validación era la mejor (4.52), en prueba sube a 6.50, señal de sobreajuste.
- **Parámetros:** el SARIMA tiene 3 coeficientes; la MLP, 273; la LSTM, 1.297. La diferencia de complejidad es de dos a tres órdenes de magnitud.
- **Búsqueda:** el SARIMA evalúa 36 modelos; las redes evalúan decenas de combinaciones con validación cruzada y varias épocas.
- **Tiempo:** 2.4 s de búsqueda y 0.04 s de ajuste final para el SARIMA, frente a 8.2 min para la MLP y 17.4 min para la LSTM. Los tiempos de las redes son del cuaderno; los del SARIMA se midieron en esta máquina, así que la comparación es de orden de magnitud.
- **Decisión:** para producción, el SARIMA es la opción más costo-efectiva. Las redes solo se justifican si esas décimas de RECM son críticas y se dispone de infraestructura para reentrenar y mantener modelos menos interpretables.

## 12. Pronóstico final

![Pronóstico SARIMA a 12 meses](presentacion/06_pronostico.png)

```text
jul 2026: 130.39     nov 2026: 137.16
ago 2026: 131.32     dic 2026: 146.60  (IC 95 %: 136.16 - 157.84)
sep 2026: 130.47     ene 2027: 123.04  (IC 95 %: 113.80 - 133.02)
oct 2026: 131.53     jun 2027: 131.48
```

**Interpretación:** el pronóstico reproduce el patrón anual: subida hacia diciembre, pico de 146.6, caída en enero a 123.0 y recuperación posterior. Los intervalos se ensanchan con el horizonte porque el error de predicción acumula los pesos psi del modelo integrado. La incertidumbre es mayor en diciembre, justo en el pico estacional.

**Limitaciones:** el modelo no incorpora intervenciones de 2020; los intervalos asumen normalidad, que Jarque-Bera rechaza; y la estacionalidad se supone estable. Para un uso operativo, conviene revisar el modelo cada año y monitorear los residuales.

## 13. Cierre: ¿qué modelo usar?

| Criterio | Ganador | Comentario |
|---|---|---|
| Menor error | LSTM (3.153) | ventaja pequeña y no significativa |
| Costo computacional | SARIMA | 3 parámetros, 2.4 s de búsqueda |
| Interpretabilidad | SARIMA | coeficientes y ecuación explícitos |
| Facilidad de mantenimiento | SARIMA | no requiere GPU ni reentrenamiento profundo |
| Mejor relación error/costo | SARIMA | 60 % de mejora con una fracción del costo |

**Mensaje final:** si el objetivo es pronosticar el ISE con un modelo defendible, reproducible y barato, el SARIMA es la elección. Si se necesita exprimir las últimas décimas de error y se cuenta con recursos, la LSTM es una alternativa, pero la diferencia no es estadísticamente significativa con 47 orígenes.

## Preguntas frecuentes de la Parte 2

- **¿Por qué SARIMA y no ARIMA?** Los residuales del ARIMA conservan picos en 12 y 24; el SARIMA los elimina y mejora el error de 6.25 a 3.44.
- **¿Por qué D = 1 si `nsdiffs` no coincide?** `nsdiffs` da 1, 0 y 0 según la prueba, pero el AR(12) tiene raíces de módulo 1.006–1.027 y los residuales del ARIMA mantienen la estacionalidad.
- **¿Por qué no P = 1?** Porque los modelos con `P = 1` dejan al menos un coeficiente no significativo (en la mayoría, `Phi1` con p ≈ 0.05–0.07); el AICc mejora apenas y se paga con un parámetro innecesario.
- **¿Por qué `sma1` es casi −1?** Porque la parte estacional estimada casi cancela la diferencia estacional; es una señal de que `D = 1` está en el límite, pero no invalida el modelo.
- **¿Por qué Jarque-Bera rechaza?** Por marzo y abril de 2020; son colas pesadas del choque, no un problema del modelo.
- **¿Si el `d = 0` tiene menor RECM, no es mejor?** La diferencia no es significativa y los AIC no son comparables; se prefiere `d = 1` por coherencia con las pruebas y con el ARIMA.
- **¿Si la LSTM tiene menor error, por qué usar SARIMA?** La diferencia (0.25–0.29 puntos) no es significativa, y el SARIMA es 200–400 veces más barato de entrenar y mucho más interpretable.
- **¿Cómo se eligió el corte de prueba?** Es la misma partición del cuaderno de redes: 80 % inicial y prueba desde marzo de 2022, con error a 6 meses en niveles.
- **¿Por qué no se reestima en cada origen de la validación?** Porque se evalúa el modelo entrenado una vez; reestimar en cada origen sería otra estrategia y cambiaría la comparación con el cuaderno de redes.

## Cómo exportar el PDF

El PDF ya está generado en `Guia_presentacion.pdf`. Para regenerarlo con las gráficas incrustadas, ejecutar desde cualquier carpeta:

```bash
bash convertir_pdf.sh
```

El script usa `xelatex` y las fuentes DejaVu, que incluyen los símbolos matemáticos del documento.
