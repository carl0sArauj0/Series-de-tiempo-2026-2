# Gráficos compartidos por el Rmd y la app
library(ggplot2)

COL <- c(Real = "#191919", SARIMA = "#257de0", `Árbol` = "#f47230", MLP = "#00b894", LSTM = "#f2a600",
         `Ingenuo estacional` = "#666666", Persistencia = "#9c9c9c")
LIN <- c(Real = "solid", SARIMA = "solid", `Árbol` = "solid", MLP = "solid", LSTM = "solid",
         `Ingenuo estacional` = "dashed", Persistencia = "dotted")
AZUL <- COL[["SARIMA"]]
ROJO <- "#dc3c3d"
MESES <- c("ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic")

tema <- function() theme_minimal(base_size = 12) +
  theme(panel.grid.minor = element_blank(), panel.grid.major.x = element_blank(),
        legend.position = "top", legend.title = element_blank(),
        plot.title = element_text(face = "bold", size = 13))

graf_serie <- function(d, log = FALSE, tendencia = FALSE) {
  d$v <- if (log) log(d$pm10) else d$pm10
  g <- ggplot(d, aes(fecha, v)) +
    geom_vline(xintercept = as.numeric(fecha_de(c(FIN_ENTRENA, FIN_VALIDA) + 1)),
               linetype = "dashed", color = "gray60") +
    geom_line(color = AZUL, linewidth = 0.7) +
    labs(x = NULL, y = if (log) "log(PM10)" else "PM10 (µg/m³)",
         title = if (log) "log(PM10) mensual de Bogotá" else "PM10 mensual de Bogotá") + tema()
  if (tendencia) {
    d$tend <- as.numeric(stl(serie_ts(d$v), s.window = "periodic")$time.series[, "trend"])
    g <- g + geom_line(data = d, aes(y = tend), color = ROJO, linewidth = 0.9) +
      labs(subtitle = "Rojo: tendencia STL")
  }
  g
}

graf_caja_mes <- function(d, log = FALSE) {
  d$mes_f <- factor(MESES[as.integer(format(d$fecha, "%m"))], MESES)
  d$v <- if (log) log(d$pm10) else d$pm10
  ggplot(d, aes(mes_f, v)) + geom_boxplot(fill = "#b6d5f8", color = "#0e3d7e", width = 0.6) +
    labs(x = NULL, y = if (log) "log(PM10)" else "PM10 (µg/m³)", title = "Distribución por mes") + tema()
}

graf_monthplot <- function(y)
  monthplot(y, labels = MESES, ylab = "log(PM10)", xlab = "", main = "Monthplot de log(PM10)",
            col = AZUL, col.base = ROJO, lwd.base = 2, las = 1)

graf_acf <- function(x, titulo, rezagos = 48) {
  x <- as.numeric(x)
  lim <- 1.96 / sqrt(length(x))
  d <- rbind(data.frame(k = 1:rezagos, v = acf(x, rezagos, plot = FALSE)$acf[-1], f = "ACF"),
             data.frame(k = 1:rezagos, v = as.numeric(pacf(x, rezagos, plot = FALSE)$acf), f = "PACF"))
  ggplot(d, aes(k, v)) + geom_hline(yintercept = 0, color = "gray50") +
    geom_hline(yintercept = c(-lim, lim), linetype = "dashed", color = ROJO) +
    geom_segment(aes(xend = k, yend = 0), color = AZUL, linewidth = 0.8) + facet_wrap(~f) +
    scale_x_continuous(breaks = seq(0, rezagos, 12)) +
    labs(x = "Rezago (meses)", y = NULL, title = titulo) + tema()
}

# Perfil de verosimilitud de lambda en una regresión con tendencia y meses
graf_boxcox <- function(x) {
  l <- seq(-1.5, 1.5, 0.05)
  v <- as.numeric(x)
  t <- seq_along(v)
  mes <- factor(cycle(x))
  ll <- sapply(l, function(a) {
    w <- if (abs(a) < 1e-8) log(v) else (v^a - 1) / a
    -length(v) / 2 * log(mean(residuals(lm(w ~ t + mes))^2)) + (a - 1) * sum(log(v))
  })
  corte <- max(ll) - qchisq(0.95, 1) / 2
  s <- range(l[ll >= corte])
  ggplot(data.frame(l, ll), aes(l, ll)) + geom_line(color = AZUL, linewidth = 0.8) +
    geom_hline(yintercept = corte, linetype = "dashed", color = ROJO) +
    geom_vline(xintercept = 0, color = "gray50") +
    labs(x = "λ", y = "Log-verosimilitud", title = "Box-Cox: perfil de verosimilitud",
         subtitle = sprintf("λ óptimo = %.2f; intervalo del 95 %%: [%.2f, %.2f]",
                            l[which.max(ll)], s[1], s[2])) + tema()
}

graf_residuales <- function(m, titulo = "Residuales") {
  e <- as.numeric(residuals(m))
  ggplot(data.frame(fecha = fecha_de(seq_along(e)), e), aes(fecha, e)) +
    geom_hline(yintercept = c(-3, 0, 3) * sd(e), color = "gray60", linetype = c(2, 1, 2)) +
    geom_line(color = AZUL) + labs(x = NULL, y = "Residual (log)", title = titulo) + tema()
}

graf_qq <- function(m)
  ggplot(data.frame(e = as.numeric(residuals(m))), aes(sample = e)) + stat_qq(color = AZUL) +
    stat_qq_line(color = ROJO) + labs(x = "Cuantil normal", y = "Residual", title = "Gráfico Q-Q") + tema()

graf_cusum <- function(m) {
  d <- calcular_cusum(residuals(m))
  a <- rbind(data.frame(fecha = d$fecha, v = d$cusum, li = -d$lim, ls = d$lim, f = "CUSUM"),
             data.frame(fecha = d$fecha, v = d$cusumsq, li = d$lqi, ls = d$lqs, f = "CUSUMSQ"))
  ggplot(a, aes(fecha, v)) + geom_line(color = AZUL, linewidth = 0.8) +
    geom_line(aes(y = li), color = ROJO, linetype = "dashed") +
    geom_line(aes(y = ls), color = ROJO, linetype = "dashed") +
    facet_wrap(~f, scales = "free_y") + labs(x = NULL, y = NULL, title = "CUSUM y CUSUMSQ") + tema()
}

graf_raices <- function(m, titulo = "Raíces inversas") {
  r <- raices(m)
  z <- do.call(rbind, lapply(names(r), function(k) if (length(r[[k]]) > 1) {
    x <- 1 / polyroot(r[[k]])
    data.frame(tipo = k, re = Re(x), im = Im(x))
  }))
  a <- seq(0, 2 * pi, length.out = 200)
  ggplot(z, aes(re, im)) + geom_path(data = data.frame(re = cos(a), im = sin(a)), color = "gray50") +
    geom_point(aes(shape = tipo), color = AZUL, size = 3) + coord_equal() +
    labs(x = "Parte real", y = "Parte imaginaria", title = titulo,
         subtitle = "SMA: raíz en B^12") + tema()
}

graf_intervenciones <- function(y, out) {
  n <- length(y)
  d <- data.frame(fecha = fecha_de(1:n), v = as.numeric(y))
  d$aj <- d$v
  if (nrow(out$mo)) {
    R <- regresoras(out$mo, n, out$delta)
    d$aj <- d$v - as.numeric(R %*% coef(out$modelo)[colnames(R)])
  }
  p <- d[out$mo$ind, ]
  p$et <- paste(out$mo$type, mes_txt(out$mo$ind))
  ggplot(d, aes(fecha)) + geom_line(aes(y = aj), color = "gray55", linetype = "dashed") +
    geom_line(aes(y = v), color = AZUL) + geom_point(data = p, aes(y = v), color = ROJO, size = 2.5) +
    geom_text(data = p, aes(y = v, label = et), size = 3.4,
              vjust = ifelse(seq_len(nrow(p)) %% 2 == 0, -1.2, 2)) +
    labs(x = NULL, y = "log(PM10)", title = "Intervenciones en el entrenamiento",
         subtitle = "Azul: serie observada. Gris: serie sin el efecto de los outliers") + tema()
}

# Deja un solo SARIMA y lo rotula así, para que cada familia conserve su color
para_graficar <- function(p, sarima, modelos = setdiff(names(COL), "Real")) {
  p$modelo[p$modelo == sarima] <- "SARIMA"
  p <- p[p$modelo %in% modelos, ]
  p$modelo <- factor(p$modelo, names(COL))
  p
}

graf_prediccion <- function(p, conj, h, sarima, modelos = c("SARIMA", "Árbol", "MLP", "LSTM")) {
  p <- p[p$conjunto == conj & p$h == h, ]
  r <- unique(p[c("fecha", "real")])
  r$modelo <- factor("Real", names(COL))
  ggplot(para_graficar(p, sarima, modelos), aes(fecha, pred, color = modelo, linetype = modelo)) +
    geom_line(linewidth = 0.7) + geom_line(data = r, aes(y = real), linewidth = 1) +
    scale_color_manual(values = COL) + scale_linetype_manual(values = LIN) +
    labs(x = "Mes pronosticado", y = "PM10 (µg/m³)",
         title = sprintf("%s: pronósticos a h = %d (origen rodante)", conj, h)) + tema()
}

graf_horizonte <- function(p, conj, sarima, medida = "RECM_log") {
  r <- metricas(para_graficar(p[p$conjunto == conj, ], sarima), c("modelo", "h"))
  r$v <- r[[medida]]
  ggplot(r, aes(h, v, color = modelo, linetype = modelo)) + geom_line(linewidth = 0.8) +
    geom_point(size = 2) + scale_color_manual(values = COL) + scale_linetype_manual(values = LIN) +
    scale_x_continuous(breaks = 1:H) + expand_limits(y = 0) +
    labs(x = "Horizonte h (meses)", y = medida, title = paste0(conj, ": error por horizonte")) + tema()
}

# ECM y MAE contra h, una línea por modelo. Las variantes del SARIMA comparten color y
# cambian de trazo y de símbolo.
MODELOS <- c("SARIMA d=1 + outliers", "SARIMA d=1", "SARIMA d=0 + outliers", "SARIMA d=0", "ARMA", "ARIMA",
             "Árbol", "MLP", "LSTM", "Ingenuo estacional", "Persistencia")
LIN_MODELOS <- setNames(c("solid", "dashed", "dotdash", "dotted", "solid", "dashed",
                          "solid", "solid", "solid", "dashed", "dotted"), MODELOS)
SIM_MODELOS <- setNames(c(16, 17, 15, 18, 1, 2, 16, 16, 16, 16, 16), MODELOS)
col_modelos <- function() setNames(c(rep(COL[["SARIMA"]], 4), "#84b9f3", "#84b9f3", COL[MODELOS[7:11]]), MODELOS)

graf_ecm_mae <- function(p, conj, colores = col_modelos()) {
  d <- do.call(rbind, lapply(c("ECM", "MAE"), function(med) {
    t <- tabla_ecm_mae(p, conj, med)
    data.frame(modelo = factor(rep(t$Modelo, H), MODELOS), h = rep(1:H, each = nrow(t)),
               v = unlist(t[paste0("h=", 1:H)], use.names = FALSE), medida = med)
  }))
  ggplot(d, aes(h, v, color = modelo, linetype = modelo, shape = modelo)) + geom_line(linewidth = 0.7) +
    geom_point(size = 2) + facet_wrap(~medida, scales = "free_y") + scale_color_manual(values = colores) +
    scale_linetype_manual(values = LIN_MODELOS) + scale_shape_manual(values = SIM_MODELOS) +
    scale_x_continuous(breaks = 1:H) + expand_limits(y = 0) +
    labs(x = "Horizonte h (meses)", y = "Error en log", title = paste0(conj, ": ECM y MAE por horizonte")) + tema()
}

# RECM de validación contra h por estrategia, un panel por modelo. Color del modelo: la ganadora.
graf_estrategias <- function(comp) {
  comp <- comp[!is.na(comp$h), ]
  comp$modelo <- factor(comp$modelo, unique(comp$modelo))
  comp$estrategia <- factor(comp$estrategia, c("recursiva", "directa", "MIMO"))
  comp$color <- ifelse(comp$ganadora, COL[as.character(comp$modelo)], COL[["Persistencia"]])
  ggplot(comp, aes(h, RECM_log, color = color, linetype = estrategia, shape = estrategia)) +
    geom_line(linewidth = 0.8) + geom_point(size = 2.2) + facet_wrap(~modelo) + scale_color_identity() +
    scale_linetype_manual(values = c(recursiva = "solid", directa = "dashed", MIMO = "dotted")) +
    scale_shape_manual(values = c(recursiva = 16, directa = 17, MIMO = 15)) + scale_x_continuous(breaks = 1:H) +
    labs(x = "Horizonte h (meses)", y = "RECM en log", title = "Validación: RECM por estrategia",
         subtitle = "En color, la estrategia ganadora de cada modelo") + tema()
}

graf_barras <- function(p, conj, medida = "RECM_log") {
  r <- metricas(p[p$conjunto == conj, ])
  r$v <- r[[medida]]
  r$et <- sprintf(if (grepl("log", medida)) "%.3f" else "%.2f", r$v)
  ggplot(r, aes(v, reorder(modelo, -v))) + geom_col(fill = AZUL, width = 0.6) +
    geom_text(aes(label = et), hjust = -0.15, size = 3.6) +
    scale_x_continuous(expand = expansion(c(0, 0.18))) +
    labs(x = medida, y = NULL, title = paste0(conj, ": h = 1 a ", H)) + tema() +
    theme(panel.grid.major.y = element_blank())
}

graf_futuro <- function(d, f, desde = as.Date("2020-01-01")) {
  ggplot(f, aes(fecha)) + geom_ribbon(aes(ymin = li95, ymax = ls95), fill = "#cce3fd") +
    geom_ribbon(aes(ymin = li80, ymax = ls80), fill = "#9dc8f7") +
    geom_line(data = d[d$fecha >= desde, ], aes(y = pm10), color = COL[["Real"]]) +
    geom_line(aes(y = media), color = AZUL, linewidth = 1) +
    labs(x = NULL, y = "PM10 (µg/m³)", title = "Pronóstico SARIMA a 12 meses con corrección de sesgo",
         subtitle = "Negro: observado. Azul: pronóstico con bandas del 80 % y 95 %") + tema()
}

graf_arbol <- function(a, h = 1) {
  op <- par(mar = c(1, 1, 2, 1), xpd = NA)
  on.exit(par(op))
  if (nrow(a$frame) == 1) {
    plot.new()
    text(0.5, 0.5, "El árbol no hace divisiones")
    return(invisible())
  }
  plot(a, uniform = TRUE, margin = 0.08, main = sprintf("Árbol para h = %d (salida: diferencia estacional)", h))
  text(a, use.n = TRUE, cex = 0.8, digits = 2)
}
