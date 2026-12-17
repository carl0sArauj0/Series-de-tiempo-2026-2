# PM10 mensual de Bogotá en R

Proyecto final de Series de Tiempo (UNAL). Carlos Araújo y Julián Mesa.

| Ruta | Contenido |
|---|---|
| `R/` | Funciones: `datos.R` (lectura y partición), `evaluacion.R` (origen rodante, métricas, ECM y MAE por horizonte), `sarima.R`, `ml.R`, `graficos.R` |
| `analisis/proyecto_pm10.Rmd` | Análisis completo; `proyecto_pm10.html` es la versión compilada |
| `analisis/01_entrenar_redes.R` | Búsqueda y entrenamiento de la MLP y la LSTM con `torch` y las tres estrategias (entre 1 y 2 horas con 2 procesos) |
| `data/` | `redes.rds` (pesos de las redes), `resultados.rds` (salidas que lee la app) y `estrategias.csv` (comparación de estrategias) |
| `app/` | App en Shiny |

Los datos se leen de `../../Series_de_tiempo_Proyecto_Final/bogota_pm10_mensual.csv` y no se copian.

## Cómo correrlo

Desde `Proyecto_Final/proyecto_R`, con R 4.6:

```r
source("paquetes.R")        # instala lo que falte
shiny::runApp("app")        # usa los .rds guardados; no entrena nada
shiny::runApp("app_v2")     # versión nueva de la app, con los mismos resultados
rmarkdown::render("analisis/proyecto_pm10.Rmd")   # reajusta árbol y SARIMA, y rehace resultados.rds
```

Para reentrenar las redes (no hace falta para lo anterior): `install.packages("torch")`, `torch::install_torch()` y
`Rscript analisis/01_entrenar_redes.R`. Después hay que volver a compilar el Rmd.

## Reglas de evaluación

- Entrenamiento 2007-2018 (n = 144), validación 2019-2021 (36) y prueba 2022-2024 (36), igual para todos los modelos.
- Pronósticos a h = 1, ..., 6 meses con origen rodante (31 orígenes por conjunto) y parámetros fijos.
- SARIMA recursivo. En árbol, MLP y LSTM se comparan las estrategias recursiva, directa y MIMO (el árbol no tiene MIMO) y la
  validación escoge: árbol y MLP recursivos (un modelo de 1 salida reutilizado 6 veces); LSTM MIMO (un modelo con 6 salidas).
