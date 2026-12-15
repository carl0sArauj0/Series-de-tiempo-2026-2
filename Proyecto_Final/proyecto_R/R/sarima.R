# ARMA, ARIMA y SARIMA sobre log(PM10), intervenciones y pronóstico.
# Se trabaja con y = log(PM10): la corrección de sesgo se hace al volver a niveles.

# Arima(model = ) busca xreg en la llamada original; por eso hay dos llamadas separadas.
# Con d = D = 0 o d + D = 1 se incluye la tendencia determinística (drift).
ajustar <- function(y, orden, est = c(0, 0, 0), xreg = NULL) {
  deriva <- orden[2] + est[2] < 2
  if (is.null(xreg))
    forecast::Arima(y, order = orden, seasonal = est, include.drift = deriva, method = "CSS-ML")
  else
    forecast::Arima(y, order = orden, seasonal = est, include.drift = deriva, xreg = xreg,
                    method = "CSS-ML")
}

es_arma <- function(nombres) grepl("^(ar|ma|sar|sma)[0-9]", nombres)
n_coef  <- function(m) sum(es_arma(names(coef(m))))
mod_min <- function(p) if (length(p) > 1) min(Mod(polyroot(p))) else Inf

raices <- function(m) {
  cf <- coef(m)
  f <- function(pat, signo) c(1, signo * cf[grepl(pat, names(cf))])
  list(AR = f("^ar[0-9]", -1), MA = f("^ma[0-9]", 1), SAR = f("^sar", -1), SMA = f("^sma", 1))
}

resumen <- function(m, nombre) {
  k <- n_coef(m)
  ct <- lmtest::coeftest(m)
  arma <- ct[es_arma(rownames(ct)), , drop = FALSE]
  r <- sapply(raices(m), mod_min)
  data.frame(Modelo = nombre, k = k, AICc = m$aicc, BIC = m$bic, max_p = max(arma[, 4]),
             todos_signif = all(arma[, 4] < 0.05),
             regular_ok = r[["AR"]] > 1.001 && r[["MA"]] > 1.001 && r[["SAR"]] > 1.001,
             raiz_SMA = r[["SMA"]],
             LB24 = Box.test(residuals(m), 24, "Ljung-Box", fitdf = k)$p.value,
             LB36 = Box.test(residuals(m), 36, "Ljung-Box", fitdf = k)$p.value)
}

buscar <- function(y, d, D, pmax, qmax, Pmax = 0, Qmax = 0) {
  modelos <- list(); tabla <- NULL
  for (p in 0:pmax) for (q in 0:qmax) for (P in 0:Pmax) for (Q in 0:Qmax) {
    if (p + q + P + Q == 0) next
    m <- tryCatch(ajustar(y, c(p, d, q), c(P, D, Q)), error = function(e) NULL)
    if (is.null(m) || any(!is.finite(m$var.coef)) || any(diag(m$var.coef) <= 0)) next
    nombre <- sprintf("(%d,%d,%d)", p, d, q)
    if (Pmax + Qmax + D > 0) nombre <- sprintf("%s(%d,%d,%d)12", nombre, P, D, Q)
    modelos[[nombre]] <- m
    tabla <- rbind(tabla, resumen(m, nombre))
  }
  list(modelos = modelos, tabla = tabla[order(tabla$AICc), ])
}

# Menor AICc entre los que tienen coeficientes significativos, parte regular causal e
# invertible y residuales sin autocorrelación. Si ninguno pasa Ljung-Box, se omite esa condición.
elegir <- function(b) {
  t <- b$tabla[b$tabla$todos_signif & b$tabla$regular_ok, ]
  ok <- t[t$LB24 > 0.05 & t$LB36 > 0.05, ]
  pasa <- nrow(ok) > 0
  if (!pasa) ok <- t
  list(nombre = ok$Modelo[1], modelo = b$modelos[[ok$Modelo[1]]], pasa_LB = pasa)
}

ordenes <- function(m) list(orden = m$arma[c(1, 6, 2)], est = m$arma[c(3, 7, 4)])

tabla_coef <- function(m) {
  ct <- lmtest::coeftest(m)
  data.frame(Coeficiente = rownames(ct), Estimación = ct[, 1], Error_est = ct[, 2],
             z = ct[, 3], p_valor = ct[, 4], row.names = NULL)
}

# Diagnóstico de residuales
tabla_diagnostico <- function(m) {
  e <- residuals(m); k <- n_coef(m)
  lb <- function(x, L, g) Box.test(x, L, "Ljung-Box", fitdf = g)
  p <- list(lb(e, 12, k), lb(e, 24, k), lb(e, 36, k), lb(e^2, 24, 0),
            tseries::jarque.bera.test(e))
  cs <- calcular_cusum(e)
  data.frame(
    Prueba = c("Ljung-Box (12)", "Ljung-Box (24)", "Ljung-Box (36)",
               "Ljung-Box residuales² (24)", "Jarque-Bera", "CUSUM", "CUSUMSQ"),
    Estadístico = c(sapply(p, function(x) unname(x$statistic)), NA, NA),
    p_valor = c(sapply(p, function(x) unname(x$p.value)), NA, NA),
    Resultado = c(ifelse(sapply(p, function(x) x$p.value) > 0.05, "No rechaza H0", "Rechaza H0"),
                  ifelse(all(abs(cs$cusum) <= cs$lim), "Dentro de los límites", "Sale de los límites"),
                  ifelse(all(cs$cusumsq >= cs$lqi & cs$cusumsq <= cs$lqs),
                         "Dentro de los límites", "Sale de los límites")))
}

calcular_cusum <- function(e) {
  e <- as.numeric(e); n <- length(e); t <- seq_len(n)
  data.frame(t = t, fecha = fecha_de(t), cusum = cumsum(e) / sd(e), cusumsq = cumsum(e^2) / sum(e^2),
             lim = 0.948 * sqrt(n) + 2 * 0.948 * t / sqrt(n),
             lqs = 0.14422 + t / n, lqi = -0.14422 + t / n)
}

# ---- Outliers -----------------------------------------------------------------

# Efecto de cada intervención en n meses. Después del último mes de entrenamiento resulta
# LS = 1, TC = delta^(meses desde el outlier) y AO = 0: son las regresoras futuras.
regresoras <- function(mo, n, delta = 0.7) {
  x <- sapply(seq_len(nrow(mo)), function(j) {
    t <- seq_len(n) - mo$ind[j]
    switch(mo$type[j], AO = as.numeric(t == 0), LS = as.numeric(t >= 0),
           TC = ifelse(t >= 0, delta^t, 0))
  })
  matrix(x, nrow = n, dimnames = list(NULL, paste0(mo$type, mo$ind)))
}

# Detectar -> reajustar con xreg -> quitar no significativas (una a una) -> repetir
outliers_iterativos <- function(y, m, cval = 3.5, delta = 0.7, max_iter = 20) {
  o <- ordenes(m); n <- length(y)
  mo <- data.frame(type = character(), ind = integer())
  descartados <- character(); historia <- NULL
  id <- function(d) paste0(d$type, d$ind)
  for (it in seq_len(max_iter)) {
    nuevos <- tsoutliers::locate.outliers(residuals(m), tsoutliers::coefs2poly(m),
                                          cval = cval, delta = delta)
    nuevos <- data.frame(type = as.character(nuevos$type), ind = as.integer(nuevos$ind))
    nuevos <- nuevos[!id(nuevos) %in% c(id(mo), descartados), ]
    if (nrow(nuevos) == 0) {
      historia <- rbind(historia, data.frame(Iteración = it, Detectados = "ninguno nuevo",
                                             Retirados = "-", Intervenciones = nrow(mo),
                                             AICc = m$aicc, BIC = m$bic))
      return(list(modelo = m, mo = mo, historia = historia, cval = cval, delta = delta, converge = TRUE))
    }
    mo <- rbind(mo, nuevos); fuera <- character()
    repeat {
      m <- if (nrow(mo)) ajustar(y, o$orden, o$est, regresoras(mo, n, delta)) else
        ajustar(y, o$orden, o$est)
      if (!nrow(mo)) break
      p <- lmtest::coeftest(m)[id(mo), 4]
      if (all(p <= 0.05)) break
      peor <- which.max(p)
      fuera <- c(fuera, id(mo)[peor]); mo <- mo[-peor, ]
    }
    descartados <- c(descartados, fuera)
    historia <- rbind(historia, data.frame(
      Iteración = it, Detectados = paste(id(nuevos), collapse = ", "),
      Retirados = if (length(fuera)) paste(fuera, collapse = ", ") else "-",
      Intervenciones = nrow(mo), AICc = m$aicc, BIC = m$bic))
  }
  list(modelo = m, mo = mo, historia = historia, cval = cval, delta = delta, converge = FALSE)
}

tabla_outliers <- function(out) {
  if (!nrow(out$mo)) return(data.frame(Mensaje = "Sin intervenciones"))
  ct <- lmtest::coeftest(out$modelo)[paste0(out$mo$type, out$mo$ind), , drop = FALSE]
  r <- data.frame(Tipo = out$mo$type, Fecha = mes_txt(out$mo$ind), Observación = out$mo$ind,
                  Coeficiente = ct[, 1], Efecto_pct = 100 * (exp(ct[, 1]) - 1), p_valor = ct[, 4])
  r <- r[order(out$mo$ind), ]
  rownames(r) <- NULL
  r
}

# ---- Pronóstico ---------------------------------------------------------------

# Parámetros fijos (los del entrenamiento). Los datos hasta el origen solo actualizan el
# estado del filtro; no se reestima nada. Multipaso recursivo.
pronosticar <- function(m, y, origen, h, out = NULL, nivel = c(80, 95)) {
  x <- hasta(y, origen)
  if (is.null(out) || !nrow(out$mo)) {
    f <- forecast::forecast(forecast::Arima(x, model = m), h = h, level = nivel)
  } else {
    R <- regresoras(out$mo, origen + h, out$delta)
    f <- forecast::forecast(
      forecast::Arima(x, model = m, xreg = R[1:origen, , drop = FALSE]),
      xreg = R[origen + 1:h, , drop = FALSE], level = nivel)
  }
  se <- as.numeric(f$upper[, 2] - f$mean) / qnorm(0.975)
  mu <- as.numeric(f$mean)
  data.frame(fecha = fecha_de(origen + 1:h), h = 1:h, mu = mu, se = se,
             mediana = exp(mu), media = exp(mu + se^2 / 2),
             li80 = exp(f$lower[, 1]), ls80 = exp(f$upper[, 1]),
             li95 = exp(f$lower[, 2]), ls95 = exp(f$upper[, 2]))
}

rodar_sarima <- function(nombre, m, y, conjunto, out = NULL) {
  o <- origenes(conjunto)
  f <- lapply(o, function(i) pronosticar(m, y, i, H, out))
  armar_pronosticos(nombre, conjunto, o, t(sapply(f, `[[`, "mu")), t(sapply(f, `[[`, "se")), y)
}
