# Lectura de la serie y partición. Todo lo demás usa lo que se define aquí.

INICIO        <- c(2007, 1)
FIN_ENTRENA   <- 144L   # 2018-12
FIN_VALIDA    <- 180L   # 2021-12
FIN_PRUEBA    <- 216L   # 2024-12
H             <- 6L     # horizonte máximo, en meses
VENTANA       <- 12L    # rezagos de entrada del árbol, la MLP y la LSTM

# Busca la carpeta proyecto_R desde el directorio actual (Rmd, app o raíz del repositorio)
raiz_proyecto <- function() {
  for (r in c(".", "..", "proyecto_R", "Proyecto_Final/proyecto_R"))
    if (file.exists(file.path(r, "R", "datos.R"))) return(normalizePath(r, "/"))
  stop("No se encuentra la carpeta proyecto_R")
}

leer_pm10 <- function(raiz = raiz_proyecto()) {
  # El CSV original está en la raíz del repositorio y no se copia ni se modifica
  ruta <- file.path(raiz, "../../Series_de_tiempo_Proyecto_Final/bogota_pm10_mensual.csv")
  d <- read.csv(ruta)
  d$fecha <- as.Date(paste0(d$mes, "-01"))
  stopifnot(nrow(d) == FIN_PRUEBA, !anyNA(d$pm10), all(d$pm10 > 0),
            identical(d$fecha, seq(as.Date("2007-01-01"), by = "month", length.out = nrow(d))))
  d
}

serie_ts <- function(x) ts(x, start = INICIO, frequency = 12)
hasta    <- function(y, i) window(y, end = time(y)[i])
fecha_de <- function(i) seq(as.Date("2007-01-01"), by = "month", length.out = max(i))[i]
mes_txt  <- function(i) format(fecha_de(i), "%Y-%m")

tabla_particion <- function() {
  ini <- c(1L, FIN_ENTRENA + 1L, FIN_VALIDA + 1L)
  fin <- c(FIN_ENTRENA, FIN_VALIDA, FIN_PRUEBA)
  data.frame(Conjunto = c("Entrenamiento", "Validación", "Prueba"),
             Desde = mes_txt(ini), Hasta = mes_txt(fin), n = fin - ini + 1L,
             Orígenes = c(NA, length(origenes("Validación")), length(origenes("Prueba"))),
             Uso = c("Estimar todos los modelos", "Escoger hiperparámetros y modelo",
                     "Solo reporte final"))
}

# Origen = último mes observado. Los h meses pronosticados caen completos en el conjunto.
origenes <- function(conjunto) {
  if (conjunto == "Validación") FIN_ENTRENA:(FIN_VALIDA - H) else FIN_VALIDA:(FIN_PRUEBA - H)
}
