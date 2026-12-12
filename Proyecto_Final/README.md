# Proyecto final: PM10 promedio de Bogotá (RMCAB), 2007-2024

Una serie en tres frecuencias (mensual, diaria y por hora), con la misma metodología de las tres entregas del
curso: análisis descriptivo, ARMA/ARIMA/SARIMA y aprendizaje automático (árbol, MLP y LSTM).

## Contenido

| Archivo | Qué es |
|---|---|
| `01_PM10_mensual.ipynb`, `02_PM10_diaria.ipynb`, `03_PM10_horaria.ipynb` | Análisis completo de cada frecuencia, ya ejecutado |
| `04_comparacion_final.ipynb` | Tabla final con todos los modelos en las tres frecuencias |
| `05_reentrenamiento_validacion_pronostico.ipynb` | Reentrena los modelos elegidos con toda la serie, los valida y pronostica (1 a 2 min; requiere `resultados/`) |
| `app.py`, `assets/` | App en Dash |
| `pm10_arima.py` | Funciones de carga, pruebas, estimación, diagnóstico y Diebold-Mariano |
| `pm10_ml.py` | Estrategias de pronóstico, validación y búsqueda de hiperparámetros |
| `resultados/` | Salidas que guardan los cuadernos y que leen la app y el cuaderno 04 |

Los datos se leen de `../Series_de_tiempo_Proyecto_Final/` y no se modifican.

## Cómo correrlo

Se usó Python 3.12. Desde la raíz del repositorio:

```
python -m venv .venv
.venv\Scripts\activate            # Linux o Mac: source .venv/bin/activate
pip install -r Proyecto_Final/requirements.txt
cd Proyecto_Final
python app.py                     # abrir http://127.0.0.1:8050
```

La app no reentrena nada: usa `resultados/`, que ya está en el repositorio. Para volver a ejecutar los cuadernos,
en este orden:

```
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 01_PM10_mensual.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 02_PM10_diaria.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 03_PM10_horaria.ipynb
jupyter nbconvert --to notebook --execute --inplace 04_comparacion_final.ipynb
```

Tiempos en un portátil con 16 GB de RAM: mensual 11 min, diaria 12 min, horaria 2 h 20 min (la versión guardada reutilizó los entrenamientos ya hechos y por eso imprime tiempos menores). Los errores de las redes
pueden variar en los últimos decimales de un computador a otro.

La corrida horaria usa hasta unos 4 GB de memoria con 2 procesos en paralelo, el valor por defecto. Con más memoria se
puede acelerar definiendo la variable de entorno `N_PROCESOS` (por ejemplo, 8). Si además se define `CACHE_ML` con la ruta
de una carpeta, los entrenamientos terminados se guardan ahí y una corrida interrumpida se reanuda sin repetirlos.

## Datos

Promedio de 9 estaciones de la RMCAB con registro largo, cada una ajustada por su nivel medio para que la falta de una
estación no cambie el promedio. La hora es faltante si reportan menos de 3 estaciones; la serie diaria es la media de los
días con al menos 18 horas y la mensual, la media de los días válidos.

## Decisiones principales

| | Mensual | Diaria | Horaria |
|---|---|---|---|
| Periodo estacional (según la ACF) | 12 | 7 | 24 |
| Horizonte de la prueba (medio ciclo) | 6 meses | 3 días | 12 horas |
| Box-Cox, λ | 0.37 | 0.27 | 0.14 |
| SARIMA elegido (con deriva) | (1,0,1)(0,1,1)₁₂ | (2,0,1)(0,1,1)₇ | (2,0,2)(1,1,1)₂₄ |
| ¿Pasa Ljung-Box? | Sí | No (la variante d = 1 sí) | No |
| Rezagos de los modelos de ML | 4, 7, 11, 12 | 1 a 5 y 7 | 1 a 24 menos 22 |

- **Partición.** Entrenamiento con el primer 80 % y prueba con el 20 % final, la misma para todos los modelos. La
  transformación, las diferencias y los órdenes se deciden solo con el entrenamiento.
- **Horizonte de medio ciclo.** Con un ciclo completo, persistencia e ingenuo estacional serían el mismo pronóstico.
- **Faltantes.** Interpolación lineal en 78 horas y 3 días. No hay otros cambios a los datos.
- **D = 1.** Las pruebas OCSB y Canova-Hansen dan 0; se decide por la ACF, que no decae en los múltiplos del periodo,
  como en la entrega 3.
- **Hiperparámetros.** Árbol con *grid search*; MLP y LSTM con *random search* e Hyperband, como en el cuaderno de redes.
  El modelo de cada familia se elige por la validación secuencial, nunca por la prueba.

## Resultados en la prueba (RMSE / MAE, µg/m³)

| Modelo | Mensual, 6 meses | Diaria, 3 días | Horaria, 12 horas |
|---|---|---|---|
| SARIMA | 6.13 / 4.55 | 10.47 / 8.19 | **12.08 / 9.05** |
| SARIMA variante (d = 1) | 5.83 / 4.36 | **10.39 / 8.18** | 12.59 / 9.49 |
| ARIMA | 8.68 / 6.73 | 11.31 / 8.90 | 13.19 / 9.74 |
| Árbol | 10.23 / 7.63 | 12.23 / 9.55 | 14.49 / 11.18 |
| MLP | **5.63 / 4.32** | 11.12 / 8.81 | 12.93 / 9.89 |
| LSTM | 6.22 / 5.12 | 11.25 / 8.96 | 13.17 / 10.23 |
| Ingenuo estacional | 5.65 / 4.44 | 13.73 / 10.69 | 15.29 / 11.45 |
| Persistencia | 13.41 / 11.61 | 15.14 / 11.98 | 15.90 / 11.90 |

En la diaria y la horaria el SARIMA supera significativamente (Diebold-Mariano) a las redes, al árbol y a las referencias. En
la mensual ningún modelo mejora significativamente al ingenuo estacional.

## Diferencias con las entregas en R

- **Estimación horaria.** Por suma condicional de cuadrados (CSS): la máxima verosimilitud exacta con periodo 24 y
  126 000 datos no es viable. El cuaderno 03 compara las dos en una submuestra. Al reestimar con toda la serie se parte
  también de los coeficientes del entrenamiento, para no quedar en un óptimo local (cuaderno 05, sección 3.5).
- **Raíces.** En la parte regular se exige módulo mayor que 1.001, como en la entrega 3. En la estacional se exige mayor
  que 1, porque la estacionalidad es casi fija y Θ queda cerca de −1; con 1.001 se descartaban los modelos que
  pasan Ljung-Box.
- **`auto_arima`.** Es solo una comparación. En la diaria y la horaria usa los últimos 3 años y 60 días por su costo.
- **Redes.** Lotes más grandes en la diaria y la horaria, por tiempo de cómputo.
- **Intervalos de los modelos de ML.** Son aproximados: pronóstico ± z · RMSE de la prueba en cada horizonte.
