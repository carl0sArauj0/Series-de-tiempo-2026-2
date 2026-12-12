###############################################################################
# Modelos ARMA, ARIMA y SARIMA para el Indicador de Seguimiento a la Economía
# (ISE) de Colombia. Capítulos 4 a 7 de las Notas de Clase de Series de Tiempo.
# Autores: Carlos Araújo / Julián Mesa
#
# Parte de las decisiones de la entrega anterior (ISE_analisis_descriptivo_Nuestro.Rmd):
#   - Serie ORIGINAL (no desestacionalizada), enero 2005 a junio 2026, mensual.
#   - Transformación logarítmica; la serie de trabajo es ise_growth = diff(log(ISE)).
#   - No se trató el choque del COVID 2020 (aquí se revisa su efecto en 3.7).
# Y usa EXACTAMENTE la partición del cuaderno de aprendizaje automático:
#   prueba desde FECHAS[int(N*0.80)] = marzo 2022, error a 6 meses en niveles.
#
# Estilo y funciones del script del profesor (ARMAEstimation 2.Rmd):
#   forecast::Arima con fixed = ..., lmtest::coeftest, polyroot/Mod,
#   Box.test(..., fitdf = ...), tseries::jarque.bera.test, CUSUM/CUSUMSQ,
#   auto.arima solo como referencia y pronóstico con origen móvil.
#
# CÓMO LEER EL SCRIPT
#   Cada sección tiene: (1) qué se hace, (2) por qué y con qué resultado del
#   libro se conecta, y (3) un bloque "QUÉ MIRAR" con lo que dio la salida y la
#   decisión que se toma. Los números de los comentarios son los de la corrida
#   con log (versión principal). Ninguna decisión está "quemada": los órdenes,
#   los coeficientes que se fijan en 0 y el modelo elegido salen de funciones
#   que leen las salidas (elegir_modelo, depurar).
#
# MAPA DEL SCRIPT -> NOTAS DE CLASE
#   0.1  Box-Cox / estabilización de varianza ............... (repaso cap. 1-3)
#   1.1  Raíz unitaria: ADF y KPSS .......................... sec. 7.2
#   1.2  Media muestral, ACF y PACF ........................ sec. 5.1, 5.2, 4.8
#   1.3  Estimación por máxima verosimilitud, AIC/AICc/BIC .. sec. 6.1-6.4
#   1.4  Causalidad e invertibilidad, pesos psi, ACF teórica  sec. 4.1-4.5 (Def. 4.25, Teo. 4.26, 4.32)
#   1.5  Diagnóstico de residuales (Ljung-Box, JB, CUSUM) .... sec. 6.4
#   1.6  AR con rezago 12: raíz unitaria estacional ......... Nota 4.30
#   2.x  ARIMA, equivalencia y pronóstico ................... sec. 7.1-7.3 (Def. 7.1)
#   3.x  SARIMA: D, identificación, estimación, pronóstico .. sec. 7.4 (Def. 7.6, Nota 7.7)
###############################################################################

# =============================================================================
# 0. PAQUETES Y DATOS
# =============================================================================
paquetes <- c("readxl", "tidyverse", "lubridate", "forecast", "lmtest",
              "tseries", "urca", "uroot")
# uroot tampoco está en el script del profesor: forecast::nsdiffs lo necesita
# para la prueba CH (Canova-Hansen) de raíz unitaria estacional en la sec. 3.1.
# urca no está en el script del profesor. Se agrega porque ur.df permite
# (1) escoger el número de rezagos de la ADF por BIC y (2) elegir los términos
# determinísticos (deriva o tendencia). Con datos mensuales estacionales la
# ADF de tseries (que usa un número fijo de rezagos) puede rechazar la raíz
# unitaria solo porque no alcanza a limpiar la autocorrelación del rezago 12.
paquetes_nuevos <- paquetes[!(paquetes %in% installed.packages()[, "Package"])]
if (length(paquetes_nuevos) > 0) install.packages(paquetes_nuevos, dependencies = TRUE)
invisible(lapply(paquetes, library, character.only = TRUE))
# TSA y astsa se usan en el script del profesor; se cargan si están instalados.
# OJO: TSA reemplaza acf() por una versión que quita el rezago 0; para que el
# script dé lo mismo con o sin TSA, todas las ACF se llaman como stats::acf.
for (p in c("TSA", "astsa")) suppressWarnings(suppressPackageStartupMessages(
  require(p, character.only = TRUE, quietly = TRUE)))

# Carga idéntica a la entrega anterior (mismos nombres de objetos): se lee el
# Excel, se convierten coma decimal y fechas, se ordena y se crea el objeto ts
# mensual (frequency = 12) que usan todas las funciones de modelación.
ruta_archivo <- "ISE2005_2026.xlsx"
if (!file.exists(ruta_archivo)) {
  ruta_archivo <- "~/Documents/Github/Series-de-tiempo-2026-2/ISE2005_2026.xlsx"
}
if (!file.exists(ruta_archivo)) stop("No se encontró ISE2005_2026.xlsx")

df_raw <- read_excel(ruta_archivo)
df_ise <- df_raw %>%
  rename(Fecha_raw = 1, Iset = 2) %>%
  mutate(
    Iset  = as.numeric(gsub(",", ".", as.character(Iset))),
    Fecha = as.Date(parse_date_time(Fecha_raw, orders = c("dmy", "ymd", "mdy")))
  ) %>%
  filter(!is.na(Fecha), !is.na(Iset)) %>%
  arrange(Fecha)

fecha_inicio <- c(year(min(df_ise$Fecha)), month(min(df_ise$Fecha)))
ise_ts       <- ts(df_ise$Iset, start = fecha_inicio, frequency = 12)
ise_log_ts   <- log(ise_ts)
ise_growth   <- diff(log(ise_ts), differences = 1)   # serie de trabajo (entrega anterior)

# Transformación de trabajo. 0 = logaritmo (decisión de la entrega anterior,
# sustentada con datos en la sección 0.1); NULL = serie sin transformar.
# Para correr todo sin log: usar_log <- FALSE antes de source().
lambda_trabajo <- if (exists("usar_log") && !usar_log) NULL else 0
serie_trab <- if (is.null(lambda_trabajo)) ise_ts else BoxCox(ise_ts, lambda_trabajo)
serie_dif  <- diff(serie_trab)            # = ise_growth cuando se usa log
etq <- if (is.null(lambda_trabajo)) "ISE" else "log(ISE)"
cat("Transformación de trabajo:", etq, "\n")

cat("Observaciones:", length(ise_ts), "| desde", paste(start(ise_ts), collapse = "-"),
    "hasta", paste(end(ise_ts), collapse = "-"), "\n")

# ---- Funciones auxiliares (se usan en los tres bloques) ---------------------

# Lista los rezagos cuya ACF o PACF muestral sale de la banda ±1.96/sqrt(n).
# Esa banda es la de ruido blanco: si X_t es RB, rho_hat(h) ~ N(0, 1/n) (cap. 5.2).
rezagos_significativos <- function(x, lag.max = 48, tipo = c("acf", "pacf")) {
  tipo <- match.arg(tipo)
  v <- if (tipo == "acf") stats::acf(x, lag.max = lag.max, plot = FALSE)$acf[-1]
       else as.numeric(stats::pacf(x, lag.max = lag.max, plot = FALSE)$acf)
  banda <- 1.96 / sqrt(length(x))
  data.frame(rezago = which(abs(v) > banda), valor = round(v[abs(v) > banda], 3))
}

# Número de coeficientes ARMA estimados (sin media/deriva ni xreg), para fitdf
n_coef_arma <- function(modelo) {
  # var.coef solo contiene los parámetros libres (los fijados con fixed no cuentan)
  sum(grepl("^(ar|ma|sar|sma)", colnames(modelo$var.coef)))
}

# Resume un modelo ya estimado por máxima verosimilitud en una fila (cap. 6):
#   k            = número de coeficientes ARMA estimados (para los gl de Ljung-Box)
#   AIC/AICc/BIC = criterios de información (sec. 6.4.1); menor es mejor
#   max_p_coef   = mayor p-valor de los coeficientes ARMA (prueba z de coeftest,
#                  válida por la normalidad asintótica del EMV, sec. 6.3)
#   causal / invertible = todas las raíces de phi(z) / theta(z) con |z| > 1
#   LB12_p ...   = p-valor de Ljung-Box de los residuales con gl = h - k
resumen_modelo <- function(modelo, nombre, lags_lb = c(12, 24, 36)) {
  ct <- coeftest(modelo)
  k  <- n_coef_arma(modelo)
  lb <- sapply(lags_lb, function(L)
    Box.test(residuals(modelo), lag = L, type = "Ljung-Box", fitdf = k)$p.value)
  coefs_arma <- ct[grepl("^(ar|ma|sar|sma)", rownames(ct)), , drop = FALSE]
  max_p <- if (nrow(coefs_arma) > 0) max(coefs_arma[, 4]) else NA
  cf <- coef(modelo)
  mod_min <- function(pol) if (length(pol) > 1 && any(pol[-1] != 0)) min(Mod(polyroot(pol))) else Inf
  min_ar <- min(mod_min(c(1, -cf[grepl("^ar", names(cf))])), mod_min(c(1, -cf[grepl("^sar", names(cf))])))
  min_ma <- min(mod_min(c(1,  cf[grepl("^ma", names(cf))])), mod_min(c(1,  cf[grepl("^sma", names(cf))])))
  data.frame(Modelo = nombre, k = k,
             AIC = round(modelo$aic, 2), AICc = round(modelo$aicc, 2),
             BIC = round(modelo$bic, 2),
             max_p_coef = round(max_p, 4),
             todos_signif = all(coefs_arma[, 4] < 0.05),
             causal = min_ar > 1.001, invertible = min_ma > 1.001,
             setNames(as.list(round(lb, 4)), paste0("LB", lags_lb, "_p")),
             check.names = FALSE)
}

# Regla de decisión usada en todo el script:
# entre los candidatos causales e invertibles (raíces con módulo > 1; una raíz
# con módulo 1.000 no cuenta) y con TODOS los coeficientes significativos (5 %),
# se prefieren los que pasan Ljung-Box (p > 0.05 en 24 y 36 rezagos) y,
# dentro de ese grupo, el de menor AICc. Si ninguno pasa Ljung-Box se avisa.
elegir_modelo <- function(tabla) {
  ok  <- subset(tabla, todos_signif & causal & invertible)
  pasa <- subset(ok, LB24_p > 0.05 & LB36_p > 0.05)
  if (nrow(pasa) == 0) {
    cat(">>> NINGÚN candidato con coeficientes significativos pasa Ljung-Box.",
        "Se elige el menor AICc pero el modelo NO es adecuado.\n")
    pasa <- ok
  }
  pasa$Modelo[which.min(pasa$AICc)]
}

# Dibuja las raíces de los polinomios sobre el plano complejo con el círculo
# unitario. Causal (Teo. 4.26): raíces de phi(z) FUERA del círculo.
# Invertible (Teo. 4.32): raíces de theta(z) FUERA del círculo.
# Para phi(z) = 1 - phi1 z - ... se pasa c(1, -phi); para theta(z) = 1 + theta1 z + ... c(1, theta)
graficar_raices <- function(lista_raices, titulo) {
  todas <- unlist(lista_raices)
  lim <- max(1.3, max(Mod(todas)) * 1.1)
  plot(NA, xlim = c(-lim, lim), ylim = c(-lim, lim), asp = 1,
       xlab = "Parte real", ylab = "Parte imaginaria", main = titulo)
  symbols(0, 0, circles = 1, inches = FALSE, add = TRUE, fg = "gray40", lwd = 2)
  abline(h = 0, v = 0, lty = 3, col = "gray70")
  cols <- c("red", "blue", "darkgreen", "purple")
  for (i in seq_along(lista_raices)) {
    points(Re(lista_raices[[i]]), Im(lista_raices[[i]]), pch = 19 + i - 1, col = cols[i], cex = 1.3)
  }
  legend("topright", legend = names(lista_raices), col = cols[seq_along(lista_raices)],
         pch = 19 + seq_along(lista_raices) - 1, bty = "n")
}

# Análisis de residuales al estilo del profesor (cap. 6.4). Si el modelo es
# adecuado, los residuales deben parecer ruido blanco:
#   - gráfica en el tiempo, ACF y PACF dentro de las bandas
#   - Ljung-Box: Q = n(n+2) sum rho_hat^2(j)/(n-j) ~ chi^2 con h - (p+q) gl
#     (H0: no autocorrelación). Se usa fitdf = k para corregir los gl.
#   - Ljung-Box sobre residuales^2: detecta varianza no constante
#   - Jarque-Bera (H0: normalidad) y QQ-plot
#   - residuales a más de 3 desviaciones estándar (posibles atípicos)
diagnostico_residuales <- function(modelo, titulo, lags_lb = c(12, 24, 36)) {
  res <- residuals(modelo)
  k   <- n_coef_arma(modelo)
  par(mfrow = c(2, 2), mar = c(3, 4, 3, 2))
  plot(res, main = paste("Residuales -", titulo), ylab = ""); abline(h = 0, lty = 2)
  abline(h = c(-3, 3) * sd(res), lty = 3, col = "red")
  stats::acf(as.numeric(res), lag.max = 48, main = "ACF residuales")
  stats::pacf(as.numeric(res), lag.max = 48, main = "PACF residuales")
  qqnorm(res, main = "QQ normal"); qqline(res, col = "red")
  par(mfrow = c(1, 1))
  cat("\n--- Diagnóstico de residuales:", titulo, "---\n")
  for (L in lags_lb) {
    bt <- Box.test(res, lag = L, type = "Ljung-Box", fitdf = k)
    cat(sprintf("Ljung-Box  lag=%2d  gl=%2d  Q=%7.2f  p=%.4f\n", L, L - k, bt$statistic, bt$p.value))
  }
  bt2 <- Box.test(res^2, lag = 24, type = "Ljung-Box", fitdf = k)
  cat(sprintf("Ljung-Box residuales^2 (lag 24): p=%.4f\n", bt2$p.value))
  print(jarque.bera.test(res))
  atip <- which(abs(res) > 3 * sd(res))
  if (length(atip) > 0) {
    cat("Residuales a más de 3 desviaciones estándar:\n")
    print(data.frame(fecha = format(as.Date(zoo::as.yearmon(time(res)[atip]))),
                     residual = round(as.numeric(res[atip]), 4)))
  }
  invisible(res)
}

# Reestimación quitando coeficientes no significativos, como el profesor con
# fixed = c(NA, 0, ...), pero automática: se fija en 0 el coeficiente ARMA con
# mayor p-valor y se vuelve a estimar, hasta que todos tengan p < alfa.
depurar <- function(y, order, seasonal = c(0, 0, 0), include.mean = FALSE,
                    include.drift = FALSE, lambda = NULL, xreg = NULL, alfa = 0.05) {
  fijos <- NULL
  repeat {
    m <- forecast::Arima(y, order = order, seasonal = seasonal, include.mean = include.mean,
                         include.drift = include.drift, lambda = lambda, xreg = xreg,
                         fixed = fijos, method = "CSS-ML")
    ct <- coeftest(m)
    arma <- ct[grepl("^(ar|ma|sar|sma)", rownames(ct)), , drop = FALSE]
    if (nrow(arma) == 0 || all(arma[, 4] < alfa)) { m$fijos <- fijos; return(m) }
    if (is.null(fijos)) fijos <- setNames(rep(NA_real_, length(coef(m))), names(coef(m)))
    fijos[rownames(arma)[which.max(arma[, 4])]] <- 0
  }
}
nombre_fijos <- function(m) {
  if (is.null(m$fijos)) return("")
  paste0(" ", paste(names(m$fijos)[which(m$fijos == 0)], collapse = ","), "=0")
}

# CUSUM (estabilidad de la media) y CUSUMSQ (estabilidad de la varianza) como
# en el script del profesor. Si la curva sale de las bandas rojas, hay cambio
# estructural. El cuantil de CUSUMSQ se
# obtiene por simulación (5000 réplicas de ruido normal del mismo tamaño) en
# lugar de leerlo de tablas.
cusum_cusumsq <- function(res, titulo) {
  res  <- as.numeric(res); N <- length(res)
  cum  <- cumsum(res) / sd(res)
  cumq <- cumsum(res^2) / sum(res^2)
  Af   <- 0.948                                     # cuantil 95 % para CUSUM
  set.seed(123)
  co <- quantile(replicate(5000, { e <- rnorm(N); max(abs(cumsum(e^2) / sum(e^2) - (1:N) / N)) }), 0.95)
  LS <- Af * sqrt(N) + 2 * Af * (1:N) / sqrt(N); LI <- -LS
  LQS <- co + (1:N) / N; LQI <- -co + (1:N) / N
  par(mfrow = c(1, 2))
  plot(cum, type = "l", ylim = c(min(LI), max(LS)), xlab = "t", ylab = "", main = paste("CUSUM -", titulo))
  lines(LS, type = "S", col = "red"); lines(LI, type = "S", col = "red")
  plot(cumq, type = "l", xlab = "t", ylab = "", main = paste("CUSUMSQ -", titulo))
  lines(LQS, type = "S", col = "red"); lines(LQI, type = "S", col = "red")
  par(mfrow = c(1, 1))
  cat(sprintf("CUSUM fuera de bandas: %s | CUSUMSQ fuera de bandas: %s (c0 simulado = %.4f)\n",
              any(cum > LS | cum < LI), any(cumq > LQS | cumq < LQI), co))
}

# =============================================================================
# 0.1 ¿Está sustentado el logaritmo? (estabilización de la varianza)
# =============================================================================
# La entrega anterior estimó lambda con BoxCox.lambda(method = "loglik"), que
# da 1. Pero esa función ajusta por dentro una regresión con tendencia LINEAL
# y estacionalidad; el ISE tiene tendencia curva (y el choque de 2020), así que
# el lambda "absorbe" la curvatura. Revisamos con tres evidencias directas.
anio  <- floor(time(ise_ts))
compl <- tapply(ise_ts, anio, length) == 12
media_anual <- tapply(ise_ts, anio, mean)[compl]
de_anual    <- tapply(ise_ts, anio, sd)[compl]
rango_anual <- tapply(ise_ts, anio, function(x) diff(range(x)))[compl]
sin_covid   <- !(names(media_anual) %in% c("2020", "2021"))
print(round(cbind(media = media_anual, de = de_anual, rango = rango_anual,
                  cv = de_anual / media_anual), 3))
# (a) Gráfico rango-media: si el rango crece con el nivel, conviene transformar
plot(media_anual, rango_anual, pch = 19, xlab = "Media anual", ylab = "Rango anual",
     main = "Rango-media por año (rojo: 2020-2021)", col = ifelse(sin_covid, "black", "red"))
abline(lm(rango_anual[sin_covid] ~ media_anual[sin_covid]), lty = 2)
cat("cor(media, desv. est.) =", round(cor(media_anual, de_anual), 3),
    "| sin 2020-2021 =", round(cor(media_anual[sin_covid], de_anual[sin_covid]), 3), "\n")
# (b) log(DE) = a + b log(media): lambda sugerido = 1 - b (b = 1 -> log, b = 0 -> nada)
b_todo <- coef(lm(log(de_anual) ~ log(media_anual)))[2]
b_sin  <- coef(lm(log(de_anual[sin_covid]) ~ log(media_anual[sin_covid])))[2]
cat("Pendiente b:", round(b_todo, 3), "-> lambda ~", round(1 - b_todo, 2),
    "| sin 2020-2021: b =", round(b_sin, 3), "-> lambda ~", round(1 - b_sin, 2), "\n")
# (c) Verosimilitud perfil de Box-Cox con tendencia polinómica + mes (MASS::boxcox,
# viene con R). Se reporta lambda y su IC 95 % según el grado de la tendencia.
t_num <- as.numeric(time(ise_ts)); mes_f <- factor(cycle(ise_ts)); y_num <- as.numeric(ise_ts)
pre20 <- t_num < 2020
tabla_bc <- NULL
for (g in 1:3) for (muestra in c("completa", "hasta 2019")) {
  idx <- if (muestra == "completa") rep(TRUE, length(y_num)) else pre20
  bc <- MASS::boxcox(y_num[idx] ~ poly(t_num[idx], g) + mes_f[idx], lambda = seq(-2, 3, 0.01), plotit = FALSE)
  ic <- range(bc$x[bc$y > max(bc$y) - qchisq(0.95, 1) / 2])
  tabla_bc <- rbind(tabla_bc, data.frame(tendencia = paste("grado", g), muestra,
                    lambda = bc$x[which.max(bc$y)], IC95_inf = ic[1], IC95_sup = ic[2]))
}
print(tabla_bc, row.names = FALSE)
cat("BoxCox.lambda(loglik) =", BoxCox.lambda(ise_ts, method = "loglik", lower = -1, upper = 3),
    "| Guerrero =", round(BoxCox.lambda(ise_ts, method = "guerrero", lower = -1, upper = 3), 3), "\n")
# QUÉ MIRAR: con tendencia lineal sale lambda ~ 1 (lo mismo que loglik), pero
# la tendencia lineal está mal especificada. Con tendencia curva (grado 2 o 3,
# como la cúbica significativa de la entrega anterior) el IC 95 % EXCLUYE 1 y
# en la muestra sin COVID INCLUYE 0. La DE y el rango crecen con el nivel
# (b ~ 0.8-0.9). Conclusión: el log sí está sustentado; lambda = 1 no.

###############################################################################
# BLOQUE 1. PROCESOS ARMA (capítulos 4, 5 y 6)
###############################################################################

# =============================================================================
# 1.1 ¿Cuántas diferencias? Pruebas de raíz unitaria (sec. 7.2) y ACF
# =============================================================================
# Qué se hace: probar si log(ISE) tiene raíz unitaria (tendencia estocástica).
#   ADF (Dickey-Fuller aumentada, sec. 7.2): H0 = hay raíz unitaria (phi(1) = 0).
#       Se rechaza si el estadístico tau es MENOR que el valor crítico (una cola).
#   KPSS (Nota 7.4): H0 = la serie es estacionaria (alrededor de una tendencia).
#   Se usan las dos porque tienen hipótesis nulas opuestas: si ADF no rechaza
#   y KPSS rechaza, la evidencia de raíz unitaria es clara.
#   ndiffs() repite la decisión con ADF, KPSS y Phillips-Perron.
#   Aviso normal de R: "p-value smaller/greater than printed p-value" significa
#   que el p-valor está fuera de la tabla de la prueba (< 0.01 o > 0.10).
cat(paste0("\n========== 1.1 Pruebas sobre ", etq, " ==========\n"))
print(adf.test(serie_trab))                       # tseries: rezagos fijos = 6
adf_trab <- ur.df(serie_trab, type = "trend", lags = 24, selectlags = "BIC")
print(summary(adf_trab)@teststat); print(adf_trab@cval)
cat("Rezagos elegidos por BIC en ur.df:", sum(grepl("z.diff.lag", rownames(adf_trab@testreg$coefficients))),
    "(máximo permitido:", adf_trab@lags, ")\n")
print(kpss.test(serie_trab, null = "Trend"))
cat("ndiffs (ADF, KPSS, PP):", ndiffs(serie_trab, test = "adf"),
    ndiffs(serie_trab, test = "kpss"), ndiffs(serie_trab, test = "pp"), "\n")
# QUÉ MIRAR: la ADF de tseries (6 rezagos) rechaza, pero con los 12 rezagos
# que escoge el BIC (ur.df) tau3 = -2.55 no es menor que el valor crítico
# -3.42 => NO se rechaza la raíz unitaria. La KPSS rechaza estacionariedad en tendencia
# (0.55, p < 0.01) y ndiffs da 1 con las tres pruebas. Conclusión: d = 1.

cat(paste0("\n========== 1.1 Pruebas sobre diff ", etq, " ==========\n"))
print(adf.test(serie_dif))
adf_dif <- ur.df(serie_dif, type = "drift", lags = 24, selectlags = "BIC")
print(summary(adf_dif)@teststat); print(adf_dif@cval)
print(kpss.test(serie_dif, null = "Level"))
# QUÉ MIRAR: ADF rechaza (tau2 = -4.89 < -2.87) y KPSS no rechaza (0.044) =>
# después de una diferencia ya no queda raíz unitaria REGULAR.

par(mfrow = c(2, 1), mar = c(3, 4, 2, 2))
plot(serie_dif, main = paste0("diff ", etq, ": serie de trabajo del bloque 1"), ylab = ""); abline(h = 0, lty = 2)
stats::acf(as.numeric(serie_dif), lag.max = 48, main = paste0("ACF muestral - diff ", etq, ""))
par(mfrow = c(1, 1))
# Ojo con los índices: el vector $acf empieza en el rezago 0 (posición 1), así
# que la posición 13 es el rezago 12, la 25 el 24, la 37 el 36 y la 49 el 48.
acf_estacional <- stats::acf(serie_dif, lag.max = 48, plot = FALSE)$acf[c(13, 25, 37, 49)]
cat(paste0("ACF de diff ", etq, " en rezagos 12, 24, 36, 48:"), round(acf_estacional, 3), "\n")
# QUÉ MIRAR: la ACF en 12, 24, 36, 48 es enorme y decae MUY lento. Eso indica
# una raíz unitaria ESTACIONAL que una diferencia regular no elimina. En el
# bloque 1 seguimos con diff.log (como pide el plan) para mostrar qué pasa
# cuando se ignora; el bloque 3 la corrige con D = 1.

# =============================================================================
# 1.2 Media muestral, ACF y PACF muestrales (cap. 5.1 y 5.2): IDENTIFICACIÓN de p y q
# =============================================================================
# Qué se hace: (a) estimar la media de la serie diferenciada con su IC (sec.
# 5.1) y (b) leer la ACF y la PACF muestrales para proponer p y q (sec. 5.2 y
# 4.8). Regla del libro: un MA(q) tiene ACF que se corta después de q y PACF
# que decae; un AR(p) tiene PACF que se corta después de p y ACF que decae; en
# un ARMA ambas decaen.
n_g <- length(serie_dif)
media_g <- mean(serie_dif)
# Varianza de la media con la ACF (Teorema 5.1): Var(xbar) ~ (1/n) sum_{|h|<n} (1-|h|/n) gamma(h)
gam <- stats::acf(serie_dif, lag.max = 24, type = "covariance", plot = FALSE)$acf
var_media <- (gam[1] + 2 * sum((1 - (1:24) / n_g) * gam[-1])) / n_g
unidad <- if (is.null(lambda_trabajo)) sprintf("%.3f puntos por mes", media_g) else sprintf("%.2f %% mensual", 100 * media_g)
cat(sprintf(paste0("\nMedia de diff ", etq, " = %.5f (%s) | IC95%%: [%.5f, %.5f]\n"),
            media_g, unidad, media_g - 1.96 * sqrt(var_media), media_g + 1.96 * sqrt(var_media)))
# QUÉ MIRAR: la media es 0.0029 (0.29 % mensual) pero su IC incluye el 0
# porque la suma de autocovarianzas incluye las enormes ACF estacionales (0.86
# en 12, 0.80 en 24): otra señal de que diff.log no es del todo estacionaria.
# En el ARMA (1.3) la media sí resulta significativa porque ahí la varianza se
# calcula con el modelo, no con la suma truncada.

par(mfrow = c(2, 1), mar = c(3, 4, 2, 2))
stats::acf(as.numeric(serie_dif), lag.max = 36, main = paste0("ACF muestral - diff ", etq, ""))
stats::pacf(as.numeric(serie_dif), lag.max = 36, main = paste0("PACF muestral - diff ", etq, ""))
par(mfrow = c(1, 1))
cat("Banda ±1.96/sqrt(n) =", round(1.96 / sqrt(n_g), 3), "\n")
cat("Rezagos significativos ACF:\n");  print(rezagos_significativos(serie_dif, 24, "acf"))
cat("Rezagos significativos PACF:\n"); print(rezagos_significativos(serie_dif, 24, "pacf"))
# QUÉ MIRAR (solo primeros rezagos, 1 a 11):
#   ACF significativa en 1, 2, 3  -> q candidato hasta 3
#   PACF significativa en 1, 2    -> p candidato hasta 2 (los picos en 4, 6, 8,
#   10, 11 son el "eco" de la estacionalidad)

# =============================================================================
# 1.3 Estimación por máxima verosimilitud de los candidatos (cap. 6.1-6.4)
# =============================================================================
# Qué se hace: estimar por máxima verosimilitud (method = "CSS-ML": arranca
# con mínimos cuadrados condicionales y termina en máxima verosimilitud exacta,
# sec. 6.1-6.2) todos los ARMA(p,q) con p, q <= 3, que cubren lo que sugieren
# la ACF (q <= 3) y la PACF (p <= 2). Para cada uno se imprime coeftest
# (coeficiente, error estándar, z, p-valor) y, si algún coeficiente no es
# significativo, se reestima la versión depurada con fixed (función depurar).
# Luego elegir_modelo aplica la regla: causal, invertible, todo significativo,
# Ljung-Box y menor AICc (el AICc corrige el AIC en muestras finitas, sec. 6.4.1).
modelos_arma <- list(); tabla_arma <- NULL
for (p in 0:3) for (q in 0:3) {
  if (p + q == 0) next
  nombre <- sprintf("ARMA(%d,%d)", p, q)
  m <- tryCatch(forecast::Arima(serie_dif, order = c(p, 0, q), include.mean = TRUE, method = "CSS-ML"),
                error = function(e) NULL)
  if (is.null(m) || any(is.na(diag(m$var.coef))) || any(diag(m$var.coef) <= 0)) next
  modelos_arma[[nombre]] <- m
  tabla_arma <- rbind(tabla_arma, resumen_modelo(m, nombre))
  cat("\n=====", nombre, "=====\n"); print(coeftest(m))
  md <- tryCatch(depurar(serie_dif, c(p, 0, q), include.mean = TRUE), error = function(e) NULL)
  if (!is.null(md) && !is.null(md$fijos) && any(is.na(md$fijos[grepl("^(ar|ma)", names(md$fijos))]))) {
    nd <- paste0(nombre, nombre_fijos(md))
    repetido <- any(abs(tabla_arma$AICc - round(md$aicc, 2)) < 0.005 & tabla_arma$k == n_coef_arma(md))
    if (!nd %in% names(modelos_arma) && !repetido) {   # se omiten restricciones que dan el mismo modelo
      modelos_arma[[nd]] <- md
      tabla_arma <- rbind(tabla_arma, resumen_modelo(md, nd))
      cat("\n=====", nd, "(depurado) =====\n"); print(coeftest(md))
    }
  }
}

cat("\n========== Tabla comparativa ARMA sobre la serie diferenciada (12 de menor AICc) ==========\n")
print(head(tabla_arma[order(tabla_arma$AICc), ], 12), row.names = FALSE)
nombre_arma <- elegir_modelo(tabla_arma)
modelo_arma <- modelos_arma[[nombre_arma]]
cat("\nARMA elegido (menor AICc con coeficientes significativos):", nombre_arma, "\n")
print(modelo_arma)
print(coeftest(modelo_arma))
# QUÉ MIRAR: ARMA(1,2) con ma1 = 0: phi1 = -0.542, theta2 = -0.654 y la media
# 0.0028, todos con p < 0.001; AICc = -800.49. Varios modelos más grandes tienen
# menor AICc pero con coeficientes no significativos. Ninguno pasa Ljung-Box.

# =============================================================================
# 1.4 Conexión con la teoría para el ARMA elegido (cap. 4)
# =============================================================================
phi_arma   <- coef(modelo_arma)[grepl("^ar", names(coef(modelo_arma)))]
theta_arma <- coef(modelo_arma)[grepl("^ma", names(coef(modelo_arma)))]
raices_ar <- polyroot(c(1, -phi_arma))      # phi(z) = 1 - phi1 z - ...
raices_ma <- polyroot(c(1, theta_arma))     # theta(z) = 1 + theta1 z + ...
cat("\nRaíces de phi(z):", format(raices_ar, digits = 4), "| Módulos:", round(Mod(raices_ar), 4), "\n")
cat("Raíces de theta(z):", format(raices_ma, digits = 4), "| Módulos:", round(Mod(raices_ma), 4), "\n")
cat("¿Causal (todas |z|>1 en phi)?", all(Mod(raices_ar) > 1),
    "| ¿Invertible (todas |z|>1 en theta)?", all(Mod(raices_ma) > 1), "\n")
graficar_raices(list("phi(z) AR" = raices_ar, "theta(z) MA" = raices_ma),
                paste("Raíces -", nombre_arma, "(fuera del círculo = causal/invertible)"))

# QUÉ MIRAR: raíz de phi(z) = -1.845 (|z| > 1 => causal); raíces de theta(z)
# = ±1.236 (|z| > 1 => invertible). El modelo es un ARMA "bien definido".

# Pesos psi de la representación lineal X_t = sum psi_j Z_{t-j} (Teorema 4.26):
# salen de psi(z) = theta(z)/phi(z); ARMAtoMA los calcula.
psi <- ARMAtoMA(ar = phi_arma, ma = theta_arma, lag.max = 24)
cat("Pesos psi_1..psi_12:", round(psi[1:12], 4), "\n")
plot(0:24, c(1, psi), type = "h", lwd = 2, xlab = "j", ylab = expression(psi[j]),
     main = paste("Pesos psi de", nombre_arma)); abline(h = 0)

# ACF y PACF teóricas (ARMAacf, sec. 4.5 y 4.8) vs muestrales
acf_teo  <- ARMAacf(ar = phi_arma, ma = theta_arma, lag.max = 36)[-1]
pacf_teo <- ARMAacf(ar = phi_arma, ma = theta_arma, lag.max = 36, pacf = TRUE)
acf_mue  <- stats::acf(serie_dif, lag.max = 36, plot = FALSE)$acf[-1]
pacf_mue <- as.numeric(stats::pacf(serie_dif, lag.max = 36, plot = FALSE)$acf)
par(mfrow = c(1, 2))
plot(1:36, acf_mue, type = "h", lwd = 2, ylim = c(-1, 1), xlab = "Rezago", ylab = "ACF",
     main = "ACF muestral (negro) vs teórica (rojo)")
points(1:36, acf_teo, col = "red", pch = 19); abline(h = c(-1, 1) * 1.96 / sqrt(n_g), lty = 2, col = "blue")
plot(1:36, pacf_mue, type = "h", lwd = 2, ylim = c(-1, 1), xlab = "Rezago", ylab = "PACF",
     main = "PACF muestral (negro) vs teórica (rojo)")
points(1:36, pacf_teo, col = "red", pch = 19); abline(h = c(-1, 1) * 1.96 / sqrt(n_g), lty = 2, col = "blue")
par(mfrow = c(1, 1))
cat("ACF rezago 12: muestral =", round(acf_mue[12], 3), "| teórica =", round(acf_teo[12], 4), "\n")
# QUÉ MIRAR: en los rezagos 1-3 la teórica sigue a la muestral, pero en 12, 24,
# 36 la muestral es ~0.8 y la teórica es ~0. Ningún ARMA de orden bajo puede
# producir esa memoria estacional.

# =============================================================================
# 1.5 Diagnóstico de residuales del ARMA elegido (cap. 6.4)
# =============================================================================
res_arma <- diagnostico_residuales(modelo_arma, nombre_arma)
# Posiciones 13, 25, 37 = rezagos 12, 24, 36 (la posición 1 es el rezago 0).
cat("ACF de residuales en 12, 24, 36:",
    round(stats::acf(res_arma, 36, plot = FALSE)$acf[c(13, 25, 37)], 3), "\n")
cusum_cusumsq(res_arma, nombre_arma)
# QUÉ MIRAR: Ljung-Box rechaza ruido blanco con p ~ 0 en 12, 24 y 36 rezagos
# (Q = 182, 351, 517); la ACF residual vale 0.78, 0.70, 0.69 en 12, 24, 36;
# Jarque-Bera rechaza (abril 2020); CUSUMSQ sale de las bandas en 2020.
# El modelo NO es adecuado. No se puede corregir subiendo p o q en los primeros
# rezagos (todos los candidatos de la tabla fallan Ljung-Box).

# =============================================================================
# 1.6 ¿Y si el ARMA incluye el rezago 12? Evidencia de raíz unitaria estacional
# =============================================================================
# AR "subconjunto" con rezagos 1, 2 y 12 (fixed, como el AR(9) de manchas solares)
fijos_ar12 <- rep(0, 12); fijos_ar12[c(1, 2, 12)] <- NA
# Qué se hace: un AR(12) con solo los rezagos 1, 2 y 12 libres (los demás
# fijados en 0) y revisar dónde quedan sus 12 raíces.
modelo_ar12 <- forecast::Arima(serie_dif, order = c(12, 0, 0), include.mean = TRUE,
                               fixed = c(fijos_ar12, NA), method = "CSS-ML")
print(coeftest(modelo_ar12))
raices_ar12 <- polyroot(c(1, -coef(modelo_ar12)[1:12]))
cat("Módulos de las raíces del AR con rezago 12:", round(sort(Mod(raices_ar12)), 4), "\n")
graficar_raices(list("phi(z) AR(1,2,12)" = raices_ar12),
                "Raíces del AR con rezago 12: pegadas al círculo unitario")
# QUÉ MIRAR: phi12 ~ 0.85 y las 12 raíces tienen módulo ~1.01: están sobre el
# círculo unitario (Nota 4.30) -> el proceso está en el límite de no ser
# causal. Esa es la raíz unitaria estacional: se resuelve con (1 - B^12).

###############################################################################
# BLOQUE 2. ARIMA (secciones 7.1 a 7.3)
###############################################################################

# =============================================================================
# 2.1 ARMA(p,q) sobre diff.log(ISE)  <=>  ARIMA(p,1,q) sobre log(ISE)
# =============================================================================
# Definición 7.1: X_t es ARIMA(p,d,q) si (1-B)^d X_t es ARMA causal.
# Ajustamos sobre la serie ORIGINAL con lambda = lambda_trabajo (log) y d = 1; la media del
# ARMA se convierte en la deriva (drift) del ARIMA.
orden_arma <- modelo_arma$arma[c(1, 6, 2)]               # (p, d, q)
fijos_arima <- modelo_arma$fijos                           # mismo patrón de fixed (la media pasa a deriva)
modelo_arima <- forecast::Arima(ise_ts, order = c(orden_arma[1], 1, orden_arma[3]),
                                include.drift = TRUE, lambda = lambda_trabajo,
                                fixed = unname(fijos_arima), method = "CSS-ML")
cat("\n========== ARIMA equivalente ==========\n")
print(modelo_arima); print(coeftest(modelo_arima))
cat(paste0("Coeficientes ARMA sobre diff ", etq, ":"), round(coef(modelo_arma), 4), "\n")
cat(paste0("Coeficientes ARIMA sobre ", etq, ":"), round(coef(modelo_arima), 4), "\n")
# QUÉ MIRAR: los coeficientes coinciden (salvo diferencias mínimas de la
# optimización) y la media del ARMA es la deriva del ARIMA.

# =============================================================================
# 2.2 Comparación de candidatos ARIMA(p,1,q)
# =============================================================================
# Qué se hace: ajustar todos los ARIMA(p,1,q) con p, q <= 3 y deriva, para
# mostrar que el problema no es el orden elegido: NINGUNO pasa Ljung-Box.
tabla_arima <- NULL; modelos_arima <- list()
for (p in 0:3) for (q in 0:3) {
  m <- tryCatch(forecast::Arima(ise_ts, order = c(p, 1, q), include.drift = TRUE,
                                lambda = lambda_trabajo, method = "CSS-ML"), error = function(e) NULL)
  if (is.null(m) || length(coef(m)) == 0 || any(is.na(diag(m$var.coef))) ||
      any(diag(m$var.coef) <= 0)) next   # se descartan ajustes con errores estándar no válidos
  nombre <- sprintf("ARIMA(%d,1,%d)", p, q)
  modelos_arima[[nombre]] <- m
  tabla_arima <- rbind(tabla_arima, resumen_modelo(m, nombre))
}
tabla_arima <- rbind(tabla_arima, resumen_modelo(modelo_arima, paste(nombre_arma, "-> ARIMA d=1")))
cat(paste0("\n========== Candidatos ARIMA(p,1,q) sobre ", etq, " ==========\n"))
print(head(tabla_arima[order(tabla_arima$AICc), ], 10), row.names = FALSE)
cat("Candidatos ARIMA que pasan Ljung-Box en 24 rezagos:", sum(tabla_arima$LB24_p > 0.05), "\n")

# =============================================================================
# 2.3 Residuales del ARIMA: ¿queda estacionalidad sin capturar?
# =============================================================================
# Qué se hace: el mismo diagnóstico del bloque 1, mirando en especial la ACF
# residual en los múltiplos de 12.
res_arima <- diagnostico_residuales(modelo_arima, "ARIMA")
# [-1] quita el rezago 0, así que aquí la posición 12 sí es el rezago 12.
acf_res_arima <- stats::acf(res_arima, lag.max = 48, plot = FALSE)$acf[-1]
cat("ACF residual ARIMA en 12, 24, 36:", round(acf_res_arima[c(12, 24, 36)], 3),
    "| banda:", round(1.96 / sqrt(length(res_arima)), 3), "\n")
plot(1:48, acf_res_arima, type = "h", lwd = 2, xlab = "Rezago", ylab = "ACF",
     main = "ACF de residuales ARIMA: picos en 12, 24, 36, 48")
abline(h = c(-1, 1) * 1.96 / sqrt(length(res_arima)), lty = 2, col = "blue")
points(c(12, 24, 36, 48), acf_res_arima[c(12, 24, 36, 48)], col = "red", pch = 19, cex = 1.4)
# QUÉ MIRAR: picos enormes y persistentes en los múltiplos de 12 -> estructura
# estacional sin capturar. Esto justifica el SARIMA.

# =============================================================================
# 2.4 Pronóstico del ARIMA con intervalos (sec. 7.3)
# =============================================================================
# Qué se hace: pronóstico a 12 meses en la escala original (sec. 7.3: se
# pronostica el ARMA de la serie diferenciada y se "integra" de vuelta). Con
# lambda = 0, forecast deshace el log automáticamente.
pron_arima <- forecast::forecast(modelo_arima, h = 12, level = c(80, 95))
print(pron_arima)
plot(pron_arima, include = 60, main = "Pronóstico ARIMA a 12 meses (escala original)",
     ylab = "ISE")
# QUÉ MIRAR: el pronóstico es casi una línea con deriva: no reproduce el patrón
# mensual (enero bajo, diciembre alto) porque el modelo no tiene estacionalidad.

###############################################################################
# BLOQUE 3. SARIMA (sección 7.4)
###############################################################################

# =============================================================================
# 3.1 Elección de D (y revisión de d)
# =============================================================================
# Qué se hace: decidir el orden de integración estacional D (Def. 7.6). Se
# usan nsdiffs (tres pruebas) y la ACF en los rezagos 12, 24, 36, 48: si decae
# muy lento, hay raíz unitaria estacional y se aplica (1 - B^12).
cat("\n========== 3.1 Diferencia estacional ==========\n")
cat(paste0("nsdiffs sobre ", etq, "  (seas, ocsb, ch):"), nsdiffs(serie_trab, test = "seas"),
    nsdiffs(serie_trab, test = "ocsb"), nsdiffs(serie_trab, test = "ch"), "\n")
cat(paste0("ACF diff ", etq, " en 12, 24, 36, 48:"), round(acf_estacional, 3), "\n")
# Las pruebas no coinciden (seas = 1; OCSB y CH = 0). La ACF en los rezagos
# estacionales (0.86, 0.80, 0.78, 0.73, decaimiento lentísimo) y las raíces de
# módulo ~1.01 de la sección 1.6 indican raíz unitaria estacional -> D = 1.

ise_d12   <- diff(serie_trab, lag = 12)              # (1 - B^12) X_t: diferencia estacional
ise_dd12  <- diff(diff(serie_trab, lag = 12))        # (1 - B)(1 - B^12) X_t: las dos diferencias

# ¿Sigue haciendo falta d = 1 después de D = 1?
cat(paste0("\n--- Pruebas sobre (1-B^12) ", etq, " ---\n"))
print(adf.test(ise_d12)); print(kpss.test(ise_d12))
adf_d12 <- ur.df(ise_d12, type = "drift", lags = 24, selectlags = "BIC")
print(summary(adf_d12)@teststat); print(adf_d12@cval)
cat("Mismas pruebas SOLO hasta dic-2019 (sin COVID):\n")
print(adf.test(window(ise_d12, end = c(2019, 12))))
adf_d12_pre <- ur.df(window(ise_d12, end = c(2019, 12)), type = "drift", lags = 24, selectlags = "BIC")
print(summary(adf_d12_pre)@teststat); print(adf_d12_pre@cval)
print(kpss.test(window(ise_d12, end = c(2019, 12))))
# QUÉ MIRAR: con toda la muestra las pruebas dicen que (1-B^12) log ISE ya es
# estacionaria (ur.df tau2 = -4.60, KPSS = 0.29); sin el COVID dicen lo
# contrario (adf.test p = 0.31, ur.df tau2 = -2.72 > -2.88, KPSS = 0.85).
# El choque de 2020 "infla" el rechazo de la raíz unitaria. Por eso se mantiene
# d = 1 (coherente con el bloque 2) y la variante d = 0 con deriva se compara
# fuera de muestra en 3.8.

cat(paste0("\n--- Pruebas sobre (1-B)(1-B^12) ", etq, " ---\n"))
print(adf.test(ise_dd12)); print(kpss.test(ise_dd12))
cat("ndiffs:", ndiffs(ise_dd12), "| nsdiffs:", nsdiffs(ise_dd12), "\n")
# QUÉ MIRAR: ADF rechaza, KPSS = 0.018 no rechaza, ndiffs = nsdiffs = 0:
# (1 - B)(1 - B^12) log ISE es estacionaria. No hace falta diferenciar más.
plot(ise_dd12, main = paste0("(1-B)(1-B^12) ", etq, ""), ylab = ""); abline(h = 0, lty = 2)

# =============================================================================
# 3.2 Identificación de p, q, P, Q con la FAC y la FACP (Nota 7.7)
# =============================================================================
par(mfrow = c(2, 1), mar = c(3, 4, 2, 2))
stats::acf(as.numeric(ise_dd12), lag.max = 48, main = paste0("ACF - (1-B)(1-B^12) ", etq, ""))
stats::pacf(as.numeric(ise_dd12), lag.max = 48, main = paste0("PACF - (1-B)(1-B^12) ", etq, ""))
par(mfrow = c(1, 1))
acf_w  <- stats::acf(ise_dd12, 48, plot = FALSE)$acf[-1]
pacf_w <- as.numeric(stats::pacf(ise_dd12, 48, plot = FALSE)$acf)
cat("Banda:", round(1.96 / sqrt(length(ise_dd12)), 3), "\n")
cat("Rezagos estacionales 12, 24, 36, 48 -> ACF:", round(acf_w[c(12, 24, 36, 48)], 3),
    "| PACF:", round(pacf_w[c(12, 24, 36, 48)], 3), "\n")
cat("Primeros rezagos 1-3 -> ACF:", round(acf_w[1:3], 3), "| PACF:", round(pacf_w[1:3], 3), "\n")
# QUÉ MIRAR (Nota 7.7: P y Q con los rezagos 12, 24, 36...; p y q con 1..11):
#   Estacional: ACF solo significativa en 12 (se corta) y PACF decae en 12, 24,
#   36, 48 -> MA estacional: Q = 1, P = 0.
#   Regular: ACF y PACF significativas en 1 y 2 -> q = 2 ó p = 2 (o ARMA(1,1)).

# =============================================================================
# 3.3 Estimación y comparación de candidatos SARIMA (d = 1, D = 1)
# =============================================================================
# Qué se hace: estimar por máxima verosimilitud los 36 SARIMA con p, q <= 2 y
# P, Q <= 1 (alrededor de lo identificado en 3.2) y aplicar la misma regla de
# elección que en el bloque 1.
tabla_sarima <- NULL; modelos_sarima <- list()
for (p in 0:2) for (q in 0:2) for (P in 0:1) for (Q in 0:1) {
  m <- tryCatch(forecast::Arima(ise_ts, order = c(p, 1, q), seasonal = c(P, 1, Q),
                                lambda = lambda_trabajo, method = "CSS-ML"), error = function(e) NULL)
  if (is.null(m) || length(coef(m)) == 0 || any(is.na(diag(m$var.coef))) ||
      any(diag(m$var.coef) <= 0)) next   # se descartan ajustes con errores estándar no válidos
  nombre <- sprintf("SARIMA(%d,1,%d)(%d,1,%d)12", p, q, P, Q)
  modelos_sarima[[nombre]] <- m
  tabla_sarima <- rbind(tabla_sarima, resumen_modelo(m, nombre))
}
cat("\n========== Candidatos SARIMA (los 12 de menor AICc) ==========\n")
print(head(tabla_sarima[order(tabla_sarima$AICc), ], 12), row.names = FALSE)
nombre_sarima <- elegir_modelo(tabla_sarima)
modelo_sarima <- modelos_sarima[[nombre_sarima]]
cat("\nSARIMA elegido:", nombre_sarima, "\n")
print(modelo_sarima); print(coeftest(modelo_sarima))
# QUÉ MIRAR: los 4 de menor AICc tienen P = 1 con Phi1 no significativo
# (p ~ 0.05-0.07). El primero que cumple todo es SARIMA(0,1,2)(0,1,1)12:
# ma1 = -0.172 (p = 0.008), ma2 = -0.227 (p = 0.002), sma1 = -0.865 (p < 0.001),
# AICc = -1169.2 y el menor BIC (-1155.4). Coincide con lo identificado en 3.2.

# Variante con d = 0 y deriva (por la ambigüedad de 3.1)
modelo_sarima_d0 <- forecast::Arima(ise_ts, order = c(1, 0, 0), seasonal = c(0, 1, 1),
                                    include.drift = TRUE, lambda = lambda_trabajo, method = "CSS-ML")
cat("\nVariante SARIMA(1,0,0)(0,1,1)12 con deriva:\n"); print(coeftest(modelo_sarima_d0))
print(resumen_modelo(modelo_sarima_d0, "SARIMA(1,0,0)(0,1,1)12+deriva"), row.names = FALSE)
# OJO: el AIC del modelo con d = 0 NO es comparable con los de d = 1 (son
# verosimilitudes de series distintas). Se comparan fuera de muestra en 3.8.

# =============================================================================
# 3.4 Raíces y residuales del SARIMA elegido
# =============================================================================
# Qué se hace: verificar invertibilidad (no hay parte AR, así que es causal
# trivialmente) y repetir todo el diagnóstico de residuales.
cf <- coef(modelo_sarima)
pol_ar  <- c(1, -cf[grepl("^ar", names(cf))]);  pol_ma  <- c(1, cf[grepl("^ma", names(cf))])
pol_sar <- c(1, -cf[grepl("^sar", names(cf))]); pol_sma <- c(1, cf[grepl("^sma", names(cf))])
raices_s <- list()
if (length(pol_ar)  > 1) raices_s[["phi(z)"]]          <- polyroot(pol_ar)
if (length(pol_ma)  > 1) raices_s[["theta(z)"]]        <- polyroot(pol_ma)
if (length(pol_sar) > 1) raices_s[["Phi(z^12), en z^12"]] <- polyroot(pol_sar)
if (length(pol_sma) > 1) raices_s[["Theta(z^12), en z^12"]] <- polyroot(pol_sma)
for (n in names(raices_s)) cat(n, "-> módulos:", round(Mod(raices_s[[n]]), 4), "\n")
cat("Todas las raíces fuera del círculo unitario:", all(sapply(raices_s, function(r) all(Mod(r) > 1))), "\n")
graficar_raices(raices_s, paste("Raíces -", nombre_sarima))

res_sarima <- diagnostico_residuales(modelo_sarima, nombre_sarima)
cusum_cusumsq(res_sarima, "SARIMA")
plot(ise_ts, col = "red", main = "Valores reales vs ajustados (SARIMA)", ylab = "ISE")
lines(fitted(modelo_sarima), col = "blue", lwd = 2)
legend("topleft", legend = c("Valores reales", "Valores ajustados"), col = c("red", "blue"), lty = 1, cex = 0.8)
# QUÉ MIRAR: raíces de theta(z) con módulos 1.75 y 2.51 y de Theta(z^12) con
# 1.16: invertible. Ljung-Box ya no rechaza (p = 0.16, 0.35, 0.52) ni sobre
# residuales^2 (p = 0.51). Jarque-Bera sí rechaza por marzo y abril de 2020
# (residuales de -0.096 y -0.180). CUSUM dentro de bandas (media estable);
# CUSUMSQ se sale en 2020 (cambio de varianza por el COVID): ver 3.7.

# =============================================================================
# 3.5 auto.arima SOLO como referencia
# =============================================================================
# auto.arima busca el menor AICc sin revisar significancia ni residuales; por
# eso es solo un punto de comparación, no el criterio de elección.
modelo_auto <- auto.arima(ise_ts, lambda = lambda_trabajo, stepwise = FALSE, approximation = FALSE)
modelo_auto_d1 <- auto.arima(ise_ts, d = 1, D = 1, lambda = lambda_trabajo, stepwise = FALSE, approximation = FALSE)
cat("\nauto.arima libre:", capture.output(print(modelo_auto))[2], "\n")
cat("auto.arima con d = 1, D = 1:", capture.output(print(modelo_auto_d1))[2], "\n")
print(coeftest(modelo_auto))
# QUÉ MIRAR: con d = D = 1 coincide con nuestro modelo. Libre elige
# (3,0,0)(0,1,1) con deriva, pero su ar2 no es significativo.

# =============================================================================
# 3.6 Ecuación del modelo final con el operador B (Definición 7.6)
# =============================================================================
# phi(B) Phi(B^12) (1-B)^d (1-B^12)^D X_t = theta(B) Theta(B^12) Z_t, con la
# convención del libro: phi(z) = 1 - phi1 z - ..., theta(z) = 1 + theta1 z + ...
fmt  <- function(x) sprintf("%+.4f", x)
bpow <- function(k) ifelse(k == 1, "B", paste0("B^", k))
partes <- c()
if (length(pol_ar) > 1)  partes <- c(partes, paste0("(1 ", paste0(fmt(-cf[grepl("^ar", names(cf))]), bpow(seq_along(pol_ar[-1])), collapse = " "), ")"))
if (length(pol_sar) > 1) partes <- c(partes, paste0("(1 ", paste0(fmt(-cf[grepl("^sar", names(cf))]), bpow(12 * seq_along(pol_sar[-1])), collapse = " "), ")"))
partes <- c(partes, paste0("(1 - B)(1 - B^12) ", etq, "_t ="))
if (length(pol_ma) > 1)  partes <- c(partes, paste0("(1 ", paste0(fmt(cf[grepl("^ma", names(cf))]), bpow(seq_along(pol_ma[-1])), collapse = " "), ")"))
if (length(pol_sma) > 1) partes <- c(partes, paste0("(1 ", paste0(fmt(cf[grepl("^sma", names(cf))]), bpow(12 * seq_along(pol_sma[-1])), collapse = " "), ")"))
cat("\nModelo final:\n  ", paste(partes, collapse = " "), "Z_t,  Z_t ~ RB(0,",
    signif(modelo_sarima$sigma2, 4), ")\n")

# =============================================================================
# 3.7 Sensibilidad al COVID (intervención; adelanto del cap. 8.1)
# =============================================================================
# No es parte de los cap. 4-7, pero responde la pregunta obvia: ¿el modelo
# cambia si se aíslan los meses del choque? Variables impulso en mar-abr-may 2020.
# impulso(a, m) vale 1 en el mes m del año a y 0 en el resto; entra como xreg.
impulso <- function(anio, mes) as.numeric(abs(time(ise_ts) - (anio + (mes - 1) / 12)) < 1e-6)
xreg_covid <- cbind(mar20 = impulso(2020, 3), abr20 = impulso(2020, 4), may20 = impulso(2020, 5))
modelo_sarima_covid <- forecast::Arima(ise_ts, order = modelo_sarima$arma[c(1, 6, 2)],
                                       seasonal = modelo_sarima$arma[c(3, 7, 4)],
                                       lambda = lambda_trabajo, xreg = xreg_covid, method = "CSS-ML")
print(coeftest(modelo_sarima_covid))
cat("Coeficientes SIN dummies:", round(coef(modelo_sarima), 4), "\n")
cat("Coeficientes CON dummies:", round(coef(modelo_sarima_covid)[names(coef(modelo_sarima))], 4), "\n")
diagnostico_residuales(modelo_sarima_covid, "SARIMA + impulsos COVID")
# QUÉ MIRAR: los tres impulsos son significativos y la parte estacional casi no
# cambia (sma1 = -0.83 vs -0.87), pero la parte regular sí (ma1 pasa a -0.43 y
# ma2 deja de ser significativo), Ljung-Box empeora y quedan residuales grandes
# en abr-jun 2020 y may-jun 2021: tres impulsos no bastan para describir el
# choque y la recuperación. Un análisis de intervención completo es tema
# del cap. 8; aquí queda como limitación del modelo.

# =============================================================================
# 3.8 Validación predictiva en el conjunto de prueba (misma partición del ML)
# =============================================================================
# Según el profesor: si la identificación con la FAC y la FACP es buena (como
# en 1.2 y 3.2), NO hace falta validación cruzada; lo que sí se debe hacer es
# la validación predictiva con el conjunto de prueba. Por eso aquí no hay
# pliegues ni búsqueda de órdenes: los órdenes salen de la FAC/FACP (y se
# confirman con AICc/BIC y residuales), los parámetros se estiman una sola vez
# con el entrenamiento y se mide el error en la prueba.
# Cuaderno: CORTE_TEST = FECHAS[int(N*0.80)] (Python cuenta desde 0) -> en R es
# la posición floor(N*0.8) + 1. Entrenamiento = meses anteriores a ese corte.
# Prueba: orígenes t = feb-2022 ... dic-2025 (47 orígenes) y error en el nivel
# Y_{t+6} (h = 6), igual que RECM test (h=6) del cuaderno.
N <- length(ise_ts); H <- 6
pos_corte  <- floor(N * 0.80) + 1
fecha_corte <- time(ise_ts)[pos_corte]
cat("\nCorte de prueba:", format(as.Date(zoo::as.yearmon(fecha_corte))), "| obs. entrenamiento:", pos_corte - 1, "\n")
ise_train <- window(ise_ts, end = time(ise_ts)[pos_corte - 1])
origenes  <- (pos_corte - 1):(N - H)             # posiciones del último dato conocido
cat("Orígenes de prueba:", length(origenes), "\n")

# Los parámetros se estiman UNA vez con el entrenamiento (como el ML) y luego
# se pronostica desde cada origen con los datos disponibles hasta ese momento.
# Revisión: ¿los coeficientes siguen siendo significativos con solo el
# entrenamiento? Si no, se agrega la versión depurada (fixed) en entrenamiento.
ajustes_train <- list(
  "ARIMA (bloque 2)" = forecast::Arima(ise_train, order = modelo_arima$arma[c(1, 6, 2)],
                                       include.drift = TRUE, lambda = lambda_trabajo,
                                       fixed = unname(fijos_arima), method = "CSS-ML"),
  "SARIMA final"     = forecast::Arima(ise_train, order = modelo_sarima$arma[c(1, 6, 2)],
                                       seasonal = modelo_sarima$arma[c(3, 7, 4)],
                                       lambda = lambda_trabajo, method = "CSS-ML"),
  "SARIMA d=0 + deriva" = forecast::Arima(ise_train, order = c(1, 0, 0), seasonal = c(0, 1, 1),
                                          include.drift = TRUE, lambda = lambda_trabajo, method = "CSS-ML"))
sarima_dep_train <- depurar(ise_train, modelo_sarima$arma[c(1, 6, 2)], modelo_sarima$arma[c(3, 7, 4)],
                            lambda = lambda_trabajo)
if (!is.null(sarima_dep_train$fijos))
  ajustes_train[[paste0("SARIMA final,", nombre_fijos(sarima_dep_train))]] <- sarima_dep_train
for (n in names(ajustes_train)) { cat("\n", n, "(solo entrenamiento)\n"); print(coeftest(ajustes_train[[n]])) }

reales_h6 <- sapply(origenes, function(o) ise_ts[o + H])
pred_h6 <- sapply(ajustes_train, function(aj) sapply(origenes, function(o) {
  x <- window(ise_ts, end = time(ise_ts)[o])
  forecast::forecast(forecast::Arima(x, model = aj), h = H)$mean[H]
}))
# Referencias ingenuas: ingenuo estacional (Y_{t+6} = Y_{t+6-12}) y persistencia
# (Y_{t+6} = Y_t, la misma línea base del cuaderno de ML).
pred_h6 <- cbind(pred_h6,
                 "Ingenuo estacional" = sapply(origenes, function(o) ise_ts[o + H - 12]),
                 "Persistencia"       = sapply(origenes, function(o) ise_ts[o]))

# Modelos de aprendizaje automático: predicciones a h = 6 exportadas del cuaderno
# (resultados_ml_h6.csv, ganadores con validación secuencial).
if (file.exists("resultados_ml_h6.csv")) {
  ml <- read.csv("resultados_ml_h6.csv", check.names = FALSE, fileEncoding = "UTF-8")
  stopifnot(nrow(ml) == length(origenes), max(abs(ml$real_h6 - reales_h6)) < 1e-6)
  pred_h6 <- cbind(pred_h6, as.matrix(ml[, grepl("^(Árbol|MLP|LSTM)", names(ml))]))
} else cat(">>> No se encontró resultados_ml_h6.csv: la tabla no incluye los modelos de ML.\n")

metricas <- function(real, pred) c(RMSE = sqrt(mean((real - pred)^2)),
                                   MAE  = mean(abs(real - pred)),
                                   MAPE = 100 * mean(abs((real - pred) / real)))
tabla_prueba <- t(apply(pred_h6, 2, function(p) metricas(reales_h6, p)))
tabla_prueba <- tabla_prueba[order(tabla_prueba[, "RMSE"]), ]
cat("\n========== Error en prueba a 6 meses (puntos del ISE) ==========\n")
print(round(tabla_prueba, 3))
# RMSE = raíz del error cuadrático medio, MAE = error absoluto medio (ambos en
# puntos del ISE), MAPE = error porcentual absoluto medio.
# QUÉ MIRAR: persistencia = 8.652, igual al cuaderno de ML (misma partición).
# LSTM 3.15 y MLP 3.18 (directa a h = 6); SARIMA final 3.44; ingenuo estacional
# 3.51; ARIMA 6.25; árbol 6.50.

# ¿Las diferencias son estadísticamente significativas? Prueba de Diebold-Mariano
# (forecast::dm.test) con h = 6, que corrige la autocorrelación de errores de
# pronósticos traslapados. H0: igual precisión (pérdida cuadrática).
# varestimator = "bartlett" pondera las autocovarianzas de la diferencia de
# pérdidas y garantiza una varianza positiva (con la opción por defecto, R
# avisa "Variance is negative" y cambia en silencio a h = 1).
errores <- reales_h6 - pred_h6
for (rival in intersect(c("Ingenuo estacional", "SARIMA d=0 + deriva",
                          grep("^(LSTM|MLP)", colnames(errores), value = TRUE),
                          "ARIMA (bloque 2)"), colnames(errores))) {
  dm <- dm.test(errores[, "SARIMA final"], errores[, rival], h = H, power = 2, varestimator = "bartlett")
  cat(sprintf("Diebold-Mariano SARIMA final vs %-20s DM = %6.2f  p = %.4f\n", rival, dm$statistic, dm$p.value))
}

meses_obj <- as.Date(zoo::as.yearmon(time(ise_ts)[origenes + H]))
matplot(meses_obj, cbind(reales_h6, pred_h6[, c("SARIMA final", "ARIMA (bloque 2)", "Ingenuo estacional")]),
        type = "l", lty = c(1, 1, 2, 3), lwd = c(2, 2, 1.5, 1.5), col = c("black", "blue", "orange", "gray40"),
        xaxt = "n", xlab = "Mes pronosticado (h = 6)", ylab = "ISE", main = "Prueba: real vs pronóstico a 6 meses")
axis.Date(1, meses_obj, format = "%Y-%m")
# QUÉ MIRAR (Diebold-Mariano): solo es significativa la diferencia SARIMA vs
# ARIMA (p < 0.001). Contra LSTM, MLP, ingenuo estacional y la variante d = 0
# los p-valores son > 0.4: con 47 orígenes no se pueden separar.
legend("topleft", c("Real", "SARIMA final", "ARIMA", "Ingenuo estacional"),
       col = c("black", "blue", "orange", "gray40"), lty = c(1, 1, 2, 3), bty = "n", cex = 0.8)

# =============================================================================
# 3.9 Pronóstico final a 12 meses en la escala original
# =============================================================================
pron_sarima <- forecast::forecast(modelo_sarima, h = 12, level = c(80, 95))
print(round(as.data.frame(pron_sarima), 2))
plot(pron_sarima, include = 60, main = paste("Pronóstico", nombre_sarima, "- jul 2026 a jun 2027"),
     ylab = "ISE (Base 2015 = 100)")
# Nota: con lambda = 0, forecast devuelve exp(pronóstico del log), que es la
# MEDIANA del ISE futuro (no la media); los intervalos son exactos porque se
# transforman sus extremos. Los intervalos se ensanchan con h porque el ECM de
# predicción acumula los pesos psi del modelo integrado (sec. 7.3).
# QUÉ MIRAR: pico en diciembre 2026 (146.6, IC 95 % 136.2-157.8) y caída en
# enero 2027 (123.0): el modelo reproduce el patrón estacional.
