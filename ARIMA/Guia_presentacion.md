# Guía de exposición: ISE con ARMA, ARIMA y SARIMA

**Idea central:** el ISE tiene tendencia y estacionalidad anual. Un ARIMA regular deja estacionalidad en los residuales; el SARIMA la recoge y logra un error a 6 meses cercano al de las redes neuronales, con muchísimo menor costo computacional.

**Reparto sugerido:** Parte 1, 6 minutos; Parte 2, 6 minutos; 2 minutos de cierre y preguntas.

---

# Parte 1. De la serie al modelo

## 1. Datos y problema

- ISE mensual del DANE, enero 2005 a junio 2026: 258 observaciones.
- Se trabaja en logaritmos y se diferencia una vez: `diff(log(ISE))`.
- Validación con la misma partición del cuaderno de redes: entrenamiento hasta febrero de 2022, prueba desde marzo de 2022.
- Error a 6 meses en niveles: `Y[t+6]`.

![Serie original y logaritmo](presentacion/01_serie.png)

**Interpretación:** la serie crece, tiene un patrón anual marcado y la amplitud aumenta con el nivel. El logaritmo estabiliza la varianza; la diferencia elimina la tendencia.

## 2. Descriptivo mínimo

![ACF y PACF de la serie diferenciada](presentacion/02_acf_pacf.png)

- ACF con correlación en 1, 2 y 3, y picos fuertes en 12 y 24.
- PACF con cortes en 1 y 2, y un pico en 11-12.
- **Conclusión:** hay una parte regular de orden bajo y una parte estacional de periodo 12. Esto justifica buscar ARMA/ARIMA con `p, q ≤ 3` y luego un SARIMA con `D = 1`.

## 3. Raíz unitaria y orden de integración

| Prueba | `log(ISE)` | `diff(log(ISE))` |
|---|---|---|
| ADF, 6 rezagos | p = 0.010 | p = 0.010 |
| ADF, 12 rezagos (BIC) | tau = −2.55 > −3.42: no rechaza | — |
| KPSS | 0.550, p = 0.01: rechaza estacionariedad | 0.044, p > 0.10: no rechaza |

- `ndiffs = 1`; las tres pruebas coinciden en la primera diferencia: **d = 1**.
- La ADF con 6 rezagos rechaza, pero con 12 rezagos (los que elige BIC) no. Por eso no basta una sola prueba.
- Un AR(12) con los rezagos 1, 2 y 12 libres da `phi12 = 0.854` y raíces con módulo 1.006–1.027, pegadas al círculo: **raíz unitaria estacional, D = 1**.
- Con toda la muestra, `(1 − B^12)log(ISE)` parece estacionaria; sin COVID, no. Se mantiene `d = 1` y la variante `d = 0` se compara en la validación.

## 4. ARMA y ARIMA

Se estiman todos los ARMA(p,q) con `p, q ≤ 3`. El elegido es **ARMA(1,2) con `ma1 = 0`**:

```text
ar1 = -0.542  (p < 0.001)
ma2 = -0.654  (p < 0.001)
media = 0.0028 (p < 0.001)
AICc = -800.49
```

El ARIMA equivalente sobre `log(ISE)` con `d = 1` y deriva reproduce los mismos coeficientes; la media del ARMA pasa a ser la deriva:

```text
ar1 = -0.542, ma2 = -0.654, drift = 0.0028
```

Ningún ARIMA(p,1,q) con `p, q ≤ 3` pasa Ljung-Box. **El problema no es el orden regular: falta la parte estacional.**

![Raíces del ARMA y del SARIMA](presentacion/03_raices.png)

**Interpretación:** todas las raíces están fuera del círculo unitario. El ARMA es causal e invertible; el SARIMA también. La raíz AR del ARMA vale −1.845 y las MA ±1.236.

**Residuales del ARMA:** Ljung-Box rechaza en 12, 24 y 36 rezagos (Q = 182, 351, 517), la ACF residual conserva picos en 12 y 24 y Jarque-Bera rechaza. El modelo no es adecuado; sirve para mostrar que la estacionalidad debe modelarse.

## Preguntas frecuentes de la Parte 1

- **¿Por qué logaritmo?** La varianza crece con el nivel y la estacionalidad es multiplicativa; el análisis descriptivo previo ya había sustentado el log.
- **¿Por qué d = 1 si la ADF rechaza con 6 rezagos?** Con 12 rezagos, que son los que elige BIC, no rechaza; además la KPSS rechaza estacionariedad y `ndiffs` da 1.
- **¿Por qué ARMA(1,2) si `ma1 = 0`?** La estimación completa dejaba `ma1` no significativo; al fijarlo en 0 queda un modelo más simple con la misma verosimilitud.
- **¿Por qué no quedarse con el ARIMA?** Porque sus residuales mantienen la estacionalidad y fallan Ljung-Box.

---

# Parte 2. SARIMA, validación y decisión

## 5. Modelo SARIMA

Se estiman 36 SARIMA con `p, q ≤ 2` y `P, Q ≤ 1`, con `d = D = 1`. El elegido es **SARIMA(0,1,2)(0,1,1)₁₂**:

```text
ma1  = -0.172  (p = 0.008)
ma2  = -0.227  (p = 0.002)
sma1 = -0.865  (p < 0.001)
AICc = -1169.23, BIC = -1155.40
```

Ecuación estimada:

```text
(1 - B)(1 - B^12) log(ISE)_t =
  (1 - 0.172 B - 0.227 B^2)(1 - 0.865 B^12) Z_t
```

- Raíces MA: 1.754 y 2.514; raíz MA estacional: 1.156. Todas fuera del círculo.
- `auto.arima` con `d = D = 1` elige el mismo modelo; libre elige (3,0,0)(0,1,1) con deriva, pero con un coeficiente no significativo.

## 6. Residuales del SARIMA

![Residuales del SARIMA](presentacion/04_residuales.png)

| Prueba | Resultado | Lectura |
|---|---|---|
| Ljung-Box 12 | p = 0.164 | no hay autocorrelación |
| Ljung-Box 24 | p = 0.355 | no hay autocorrelación |
| Ljung-Box 36 | p = 0.517 | no hay autocorrelación |
| Ljung-Box residuales² | p = 0.506 | varianza estable |
| Jarque-Bera | p < 0.001 | no normalidad |
| CUSUM | dentro de bandas | media estable |
| CUSUMSQ | se sale en 2020 | cambio de varianza por COVID |

**Interpretación:** el modelo captura la dependencia regular y estacional. El rechazo de normalidad y la salida de CUSUMSQ vienen del choque de 2020, no de una mala especificación general. El QQ muestra colas pesadas por ese episodio.

## 7. Validación y comparación con redes

![Prueba a 6 meses](presentacion/05_validacion.png)

| Modelo | RECM | EAM | Mejora vs persistencia |
|---|---:|---:|---:|
| LSTM | 3.153 | — | 63.6 % |
| MLP | 3.184 | — | 63.2 % |
| SARIMA | 3.438 | 2.767 | 60.3 % |
| SARIMA d = 0 | 3.180 | 2.588 | 63.2 % |
| Árbol | 6.501 | — | 24.9 % |
| Persistencia | 8.652 | 7.274 | 0 % |

- Diebold-Mariano: la única diferencia significativa del SARIMA es contra el ARIMA (p = 0.0008). Contra el ingenuo estacional (p = 0.91), la variante `d = 0` (p = 0.48) y las redes, la diferencia no es significativa.
- La variante `d = 0` queda levemente mejor en prueba, pero su AIC no es comparable con la de `d = 1` porque son verosimilitudes de series distintas.

### Costo computacional

| Modelo | RECM | Parámetros | Búsqueda | Tiempo búsqueda | Tiempo modelo |
|---|---:|---|---:|---:|---:|
| LSTM | 3.153 | 1.297 | 24 combos; random + Hyperband | 1.044 s (17.4 min) | 41 s |
| MLP | 3.184 | 273 | 60 combos; random + Hyperband | 491 s (8.2 min) | 17 s |
| SARIMA | 3.438 | 3 | 36 modelos | 2.4 s | 0.04 s |
| Árbol | 6.501 | profundidad 9 | 45 combos × 8 experimentos | 2.5 s | 0.4 s |

![Error y tiempo de búsqueda](presentacion/07_comparacion.png)

**Interpretación y decisión:** las redes mejoran apenas 0.25–0.29 puntos de RECM frente al SARIMA, pero requieren entre 8 y 17 minutos de búsqueda, cientos o miles de parámetros y mucho más código. El SARIMA logra el mismo orden de error con 3 parámetros y 2.4 segundos. Para producción, el SARIMA es la opción más costo-efectiva; las redes solo se justifican si esas décimas son críticas y hay infraestructura para reentrenarlas.

*Los tiempos de las redes son los reportados por el cuaderno; los del SARIMA se midieron en esta máquina. Sirven para comparar el orden de magnitud.*

## 8. Pronóstico

![Pronóstico SARIMA a 12 meses](presentacion/06_pronostico.png)

```text
jul 2026: 130.39    dic 2026: 146.60  (IC 95 %: 136.16 - 157.84)
ene 2027: 123.04    jun 2027: 131.48
```

**Interpretación:** el modelo reproduce el patrón anual: pico en diciembre y caída en enero. Los intervalos se ensanchan con el horizonte porque el ECM acumula los pesos psi del modelo integrado.

## Preguntas frecuentes de la Parte 2

- **¿Por qué SARIMA y no ARIMA?** Los residuales del ARIMA conservan picos en 12 y 24; el SARIMA los elimina.
- **¿Por qué D = 1 si `nsdiffs` no coincide?** `nsdiffs` da 1, 0 y 0 según la prueba, pero el AR(12) tiene raíces de módulo 1.006–1.027 y los residuales del ARIMA mantienen la estacionalidad.
- **¿Por qué Jarque-Bera rechaza?** Por marzo y abril de 2020; son colas pesadas del choque, no un problema del modelo.
- **¿Si el `d = 0` tiene menor RECM, no es mejor?** La diferencia no es significativa y los AIC no son comparables; se prefiere `d = 1` por coherencia con las pruebas y con el ARIMA.
- **¿Si la LSTM tiene menor error, por qué usar SARIMA?** La diferencia (0.25–0.29 puntos) no es significativa, y el SARIMA es 200–400 veces más barato de entrenar y mucho más interpretable.
- **¿Cómo se eligió el corte de prueba?** Es la misma partición del cuaderno de redes: 80 % inicial y prueba desde marzo de 2022, con error a 6 meses en niveles.
