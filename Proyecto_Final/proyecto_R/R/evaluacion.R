# Evaluación con origen rodante: la misma para todos los modelos.
# Cada modelo entrega, por origen y horizonte, la media (mu) y la desviación (se) en log.

armar_pronosticos <- function(modelo, conjunto, oris, mu, se, y) {
  g <- expand.grid(i = seq_along(oris), h = seq_len(ncol(mu)))
  if (!is.matrix(se)) se <- matrix(se, nrow(mu), ncol(mu), byrow = TRUE)
  ij <- cbind(g$i, g$h)
  t <- oris[g$i] + g$h
  data.frame(modelo = modelo, conjunto = conjunto, origen = oris[g$i], h = g$h,
             fecha = fecha_de(t), real_log = as.numeric(y)[t], mu = mu[ij], se = se[ij],
             real = exp(as.numeric(y)[t]), pred = exp(mu[ij] + se[ij]^2 / 2))
}

# Referencias ingenuas. La varianza del sesgo sale de sus errores en el entrenamiento.
ingenuos <- function(y, conjunto) {
  v <- as.numeric(y); o <- origenes(conjunto); tr <- v[1:FIN_ENTRENA]
  f <- function(mu, se, nombre) armar_pronosticos(nombre, conjunto, o, mu, se, y)
  rbind(
    f(sapply(1:H, function(h) v[o + h - 12]), rep(sd(diff(tr, 12)), H), "Ingenuo estacional"),
    f(sapply(1:H, function(h) v[o]), sapply(1:H, function(h) sd(diff(tr, h))), "Persistencia"))
}

metricas <- function(p, por = "modelo") {
  partes <- split(p, p[por], drop = TRUE)
  r <- do.call(rbind, lapply(partes, function(d) data.frame(
    d[1, por, drop = FALSE],
    RECM_log   = sqrt(mean((d$real_log - d$mu)^2)),
    MAE_log    = mean(abs(d$real_log - d$mu)),
    RECM_nivel = sqrt(mean((d$real - d$pred)^2)),
    MAE_nivel  = mean(abs(d$real - d$pred)),
    MAPE       = 100 * mean(abs(d$real - d$pred) / d$real))))
  rownames(r) <- NULL
  r
}

tabla_global <- function(p, conj) {
  r <- metricas(p[p$conjunto == conj, ])
  r[order(r$RECM_log), ]
}

# Una medida por horizonte, con los modelos en filas
tabla_horizonte <- function(p, conj, medida = "RECM_log") {
  r <- metricas(p[p$conjunto == conj, ], c("modelo", "h"))
  ancho <- tapply(r[[medida]], list(r$modelo, r$h), mean)
  colnames(ancho) <- paste0("h=", colnames(ancho))
  ancho <- ancho[order(rowMeans(ancho)), , drop = FALSE]
  data.frame(Modelo = rownames(ancho), ancho, check.names = FALSE, row.names = NULL)
}

# Comparación por horizonte, en log. Con e(t,h) = log y(t+h) - pronóstico desde el origen t:
#   ECM(h) = promedio de e(t,h)^2     MAE(h) = promedio de |e(t,h)|
# sobre los orígenes del rolling. Filas ordenadas por el promedio de los H horizontes.
tabla_ecm_mae <- function(p, conj, medida = c("ECM", "MAE")) {
  medida <- match.arg(medida)
  p <- p[p$conjunto == conj, ]
  e <- p$real_log - p$mu
  t <- tapply(if (medida == "ECM") e^2 else abs(e), list(p$modelo, p$h), mean)
  colnames(t) <- paste0("h=", colnames(t))
  t <- cbind(t, Promedio = rowMeans(t))
  t <- t[order(t[, "Promedio"]), ]
  data.frame(Modelo = rownames(t), t, check.names = FALSE, row.names = NULL)
}
