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

# Diebold-Mariano con varianza de Bartlett (h-1 rezagos) y corrección de Harvey,
# igual a forecast::dm.test. `dif` es la diferencia de pérdidas ordenada por origen.
dm <- function(dif, h) {
  n <- length(dif); d <- dif - mean(dif)
  g <- sapply(0:(h - 1), function(k) sum(d[(1 + k):n] * d[1:(n - k)]) / n)
  v <- (g[1] + 2 * sum((1 - seq_len(h - 1) / h) * g[-1])) / n
  est <- mean(dif) / sqrt(v) * sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
  c(DM = est, p = 2 * pt(-abs(est), n - 1))
}

# Error cuadrático en log. h = 0: promedio de los H horizontes de cada origen.
tabla_dm <- function(p, conj, rival, horizontes = 0:H) {
  p <- p[p$conjunto == conj, ]
  p$e2 <- (p$real_log - p$mu)^2
  perdida <- function(m, h) {
    d <- p[p$modelo == m & (h == 0 | p$h == h), ]
    as.numeric(tapply(d$e2, d$origen, mean))
  }
  r <- do.call(rbind, lapply(setdiff(unique(p$modelo), rival), function(m)
    do.call(rbind, lapply(horizontes, function(h) {
      x <- dm(perdida(m, h) - perdida(rival, h), if (h == 0) H else h)
      data.frame(Modelo = m, Rival = rival, h = if (h == 0) "1 a 6" else as.character(h),
                 DM = x[["DM"]], p_valor = x[["p"]],
                 Mejor = if (x[["p"]] >= 0.05) "sin diferencia" else if (x[["DM"]] < 0) m else rival)
    }))))
  rownames(r) <- NULL
  r
}
