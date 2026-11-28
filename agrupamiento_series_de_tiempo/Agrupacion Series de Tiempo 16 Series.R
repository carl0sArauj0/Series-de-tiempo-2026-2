# ============================================================================
# AGRUPAMIENTO DE SERIES DE TIEMPO FINANCIERAS
# 16 acciones · 4 sectores · 2022-2024
# ----------------------------------------------------------------------------
# Idea central: agrupar series exige cuatro decisiones explícitas:
#   1) representación   -> retornos logarítmicos z-normalizados
#   2) disimilitud      -> Mantegna (COR), DTW y SBD
#   3) algoritmo        -> jerárquico Ward, PAM y k-Shape
#   4) validación       -> ARI/NMI/pureza, Silhouette, Pseudo-CH y estabilidad
#
# Cada decisión se justifica con un diagnóstico:
#   - ADF: precios I(1) vs. retornos I(0)
#   - ACF/PACF + BIC: el orden AR óptimo es p = 0 (no se usa AR-GMM)
#   - Silhouette/estabilidad: elección de k y del enlace
#
# Salidas en resultados_finanzas/: 10 figuras PNG y 5 tablas CSV.
# ============================================================================

# ----------------------------------------------------------------------------
# 0. Paquetes, semilla y configuración
# ----------------------------------------------------------------------------
paquetes <- c("quantmod", "proxy", "dtwclust", "cluster", "tseries",
              "ggplot2", "patchwork", "scales")
faltan <- paquetes[!vapply(paquetes, requireNamespace, logical(1), quietly = TRUE)]
if (length(faltan) > 0) {
  stop("Instala los paquetes que faltan: ", paste(faltan, collapse = ", "))
}
suppressPackageStartupMessages(
  invisible(lapply(paquetes, library, character.only = TRUE))
)

SEMILLA <- 2026
K       <- 4L      # 4 sectores reales: solo para validar, no para entrenar
W       <- 10L     # banda Sakoe-Chiba (~2 semanas bursátiles)
B       <- 50L     # submuestras para estabilidad
DIR     <- "resultados_finanzas"
dir.create(DIR, showWarnings = FALSE)
set.seed(SEMILLA)

tema <- theme_minimal(base_size = 12) +
  theme(
    plot.background  = element_rect(fill = "#F8FAFC", colour = NA),
    panel.background = element_rect(fill = "#F8FAFC", colour = NA),
    panel.grid.minor = element_blank(),
    panel.grid.major = element_line(colour = "#E2E8F0", linewidth = 0.35),
    plot.title       = element_text(colour = "#0F2942", face = "bold"),
    plot.subtitle    = element_text(colour = "#64748B", size = 9.5),
    axis.text        = element_text(colour = "#64748B"),
    legend.position  = "bottom",
    legend.title     = element_blank(),
    plot.caption     = element_text(colour = "#64748B", size = 8)
  )

guardar <- function(p, nombre, ancho = 9, alto = 5) {
  ggsave(file.path(DIR, nombre), p, width = ancho, height = alto,
         dpi = 150, bg = "#F8FAFC")
}

# ----------------------------------------------------------------------------
# 1. Datos: precios ajustados y retornos logarítmicos
# ----------------------------------------------------------------------------
tickers <- c("AAPL", "MSFT", "NVDA", "GOOGL",   # Tecnología
             "JPM",  "BAC",  "GS",   "WFC",     # Banca
             "XOM",  "CVX",  "COP",  "SLB",     # Energía
             "JNJ",  "PG",   "KO",   "WMT")     # Consumo / salud
sectores <- factor(rep(c("Tecnología", "Banca", "Energía", "Consumo"),
                       each = 4))

leer_precios <- function(tickers, desde = "2022-01-01", hasta = "2024-12-31") {
  cache <- file.path(DIR, "acciones_precios_descargadas.csv")
  if (file.exists(cache)) {
    df <- read.csv(cache, check.names = FALSE)
    return(list(P = as.matrix(df[, tickers]), fechas = as.Date(df[[1]]),
                origen = "caché local"))
  }
  lista <- lapply(tickers, function(tk) {
    xt <- quantmod::getSymbols(tk, src = "yahoo", from = desde, to = hasta,
                               auto.assign = FALSE, warnings = FALSE)
    quantmod::Ad(xt)
  })
  m <- na.omit(do.call(merge, lista))
  colnames(m) <- tickers
  df <- data.frame(Fecha = as.Date(zoo::index(m)), as.matrix(m))
  write.csv(df, cache, row.names = FALSE)
  list(P = as.matrix(m), fechas = as.Date(zoo::index(m)),
       origen = "Yahoo Finance")
}

datos <- leer_precios(tickers)
P <- datos$P
R <- diff(log(P))          # 751 retornos diarios
Z <- scale(R)              # media 0, desviación 1
series <- lapply(seq_len(ncol(Z)), function(j) Z[, j])
names(series) <- tickers

cat(sprintf("Datos: %d activos, %d precios, %d retornos (%s)\n",
            ncol(P), nrow(P), nrow(R), datos$origen))

# ----------------------------------------------------------------------------
# 2. Diagnóstico de estacionariedad: ADF
# ----------------------------------------------------------------------------
p_adf <- function(x) suppressWarnings(tseries::adf.test(x)$p.value)

adf <- data.frame(
  Activo    = tickers,
  p_precio  = vapply(seq_len(ncol(P)), function(j) p_adf(P[, j]), numeric(1)),
  p_retorno = vapply(seq_len(ncol(R)), function(j) p_adf(R[, j]), numeric(1))
)
adf$precio_I1  <- adf$p_precio  > 0.05
adf$retorno_I0 <- adf$p_retorno < 0.05
write.csv(adf, file.path(DIR, "01_adf.csv"), row.names = FALSE)

adf_largo <- rbind(
  data.frame(Activo = adf$Activo, p = adf$p_precio,  Tipo = "Precio (nivel)"),
  data.frame(Activo = adf$Activo, p = adf$p_retorno, Tipo = "Retorno (z)")
)
adf_largo$Activo <- factor(adf_largo$Activo,
                           levels = adf$Activo[order(adf$p_precio)])
adf_largo$Tipo <- factor(adf_largo$Tipo,
                         levels = c("Precio (nivel)", "Retorno (z)"))

p_adf <- ggplot(adf_largo, aes(p, Activo, colour = Tipo)) +
  geom_vline(xintercept = 0.05, linetype = "dashed", colour = "#64748B") +
  geom_point(size = 2.6, alpha = 0.95) +
  scale_colour_manual(values = c("Precio (nivel)" = "#DC2626",
                                 "Retorno (z)" = "#0D9488")) +
  scale_x_continuous(limits = c(0, 1),
                     breaks = c(0, 0.05, 0.25, 0.50, 0.75, 1)) +
  labs(title = "ADF: la mayoría de los precios no es estacionaria; los retornos sí",
       subtitle = sprintf("p-valor de Dickey–Fuller: %d/16 precios y %d/16 retornos; línea = 0,05", sum(adf$precio_I1), sum(adf$retorno_I0)),
       x = "p-valor", y = NULL) +
  tema
guardar(p_adf, "01_adf.png", 8.6, 5.6)

cat(sprintf("ADF: %d/%d precios no estacionarios; %d/%d retornos estacionarios\n",
            sum(adf$precio_I1), nrow(adf), sum(adf$retorno_I0), nrow(adf)))

# ----------------------------------------------------------------------------
# 3. Representación: correlación y distancia de Mantegna
# ----------------------------------------------------------------------------
C <- cor(Z)
D_cor <- as.dist(sqrt(2 * (1 - C)))
attr(D_cor, "Labels") <- tickers

ut <- upper.tri(C)
misma <- outer(sectores, sectores, "==")
write.csv(
  data.frame(metrica = c("cor_intra", "cor_inter"),
             valor = c(mean(C[ut & misma]), mean(C[ut & !misma]))),
  file.path(DIR, "02_correlacion.csv"), row.names = FALSE
)

df_cor <- as.data.frame(as.table(C))
names(df_cor) <- c("A", "B", "r")
df_cor$A <- factor(df_cor$A, levels = tickers)
df_cor$B <- factor(df_cor$B, levels = rev(tickers))

p_cor <- ggplot(df_cor, aes(A, B, fill = r)) +
  geom_tile(colour = "white", linewidth = 0.35) +
  scale_fill_gradient2(low = "#DC2626", mid = "#FFFFFF", high = "#2563EB",
                       midpoint = 0, limits = c(-0.2, 1), name = "ρ") +
  labs(title = "Correlación de retornos z: estructura por bloques",
       x = NULL, y = NULL) +
  tema +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))
guardar(p_cor, "02_matriz_correlacion.png", 8.4, 7)

# ----------------------------------------------------------------------------
# 4. Distancias: Mantegna (COR), DTW y SBD
# ----------------------------------------------------------------------------
dist_cor <- function(M) as.dist(sqrt(2 * (1 - cor(M))))
dist_dtw <- function(M, w = W) {
  as.dist(as.matrix(proxy::dist(t(M), method = "DTW_BASIC",
                                window.size = w, normalize = TRUE)))
}
dist_sbd <- function(M) {
  as.dist(as.matrix(proxy::dist(t(M), method = "SBD")))
}

D <- list(COR = dist_cor(Z), DTW = dist_dtw(Z), SBD = dist_sbd(Z))
for (nm in names(D)) attr(D[[nm]], "Labels") <- tickers

# ----------------------------------------------------------------------------
# 5. Métricas de evaluación
# ----------------------------------------------------------------------------
ari <- function(a, b) {
  tab <- table(a, b); n <- sum(tab)
  c2 <- function(x) x * (x - 1) / 2
  idx <- sum(c2(tab))
  sa <- sum(c2(rowSums(tab))); sb <- sum(c2(colSums(tab)))
  exp_idx <- sa * sb / c2(n)
  max_idx <- 0.5 * (sa + sb)
  (idx - exp_idx) / (max_idx - exp_idx)
}

nmi <- function(a, b) {
  tab <- table(a, b); n <- sum(tab); pij <- tab / n
  pi_ <- rowSums(pij); pj_ <- colSums(pij); nz <- pij > 0
  mi <- sum(pij[nz] * log(pij[nz] / outer(pi_, pj_)[nz]))
  hi <- -sum(pi_[pi_ > 0] * log(pi_[pi_ > 0]))
  hj <- -sum(pj_[pj_ > 0] * log(pj_[pj_ > 0]))
  if (hi + hj == 0) 1 else 2 * mi / (hi + hj)
}

pureza <- function(cl, y) sum(apply(table(cl, y), 1, max)) / length(y)

sil_media <- function(cl, d) {
  if (length(unique(cl)) < 2L) return(NA_real_)
  mean(silhouette(cl, d)[, "sil_width"])
}

evaluar <- function(cl, d, y) {
  c(ARI = ari(cl, y),
    NMI = nmi(cl, y),
    Pureza = pureza(cl, y),
    Silhouette = sil_media(cl, d))
}

ch_gower <- function(cl, d) {
  k <- length(unique(cl)); n <- length(cl)
  if (k < 2L || k >= n) return(NA_real_)
  D2 <- as.matrix(d)^2
  T_ss <- sum(D2) / (2 * n)
  W_ss <- sum(vapply(split(seq_len(n), cl), function(idx) {
    if (length(idx) <= 1L) 0 else sum(D2[idx, idx]) / (2 * length(idx))
  }, numeric(1)))
  B_ss <- max(0, T_ss - W_ss)
  if (W_ss <= 1e-12) return(NA_real_)
  (B_ss / (k - 1)) / (W_ss / (n - k))
}

estabilidad <- function(d, k, fun, B = 50L, prop = 0.8) {
  Dmat <- as.matrix(d); n <- nrow(Dmat)
  ref <- fun(d)
  mean(replicate(B, {
    idx <- sort(sample.int(n, floor(prop * n)))
    cl <- fun(as.dist(Dmat[idx, idx]))
    ari(cl, ref[idx])
  }))
}

# ----------------------------------------------------------------------------
# 6. Jerárquico: enlace × distancia
# ----------------------------------------------------------------------------
enlaces <- c("average", "complete", "ward.D2")
res_hc <- do.call(rbind, lapply(names(D), function(dn) {
  do.call(rbind, lapply(enlaces, function(en) {
    cl <- cutree(hclust(D[[dn]], method = en), K)
    data.frame(Metodo = sprintf("Jerárquico %s (%s)", dn, en),
               Familia = "Jerárquico",
               Distancia = dn, Enlace = en,
               t(evaluar(cl, D[[dn]], sectores)),
               check.names = FALSE)
  }))
}))

hc_cor <- hclust(D_cor, method = "ward.D2")
png(file.path(DIR, "03_dendrograma.png"), width = 1200, height = 700,
    res = 150, bg = "#F8FAFC")
par(bg = "#F8FAFC", mar = c(5, 4, 3, 1))
plot(hc_cor, labels = tickers, hang = -1, cex = 0.9,
     main = "Dendrograma: Mantegna + Ward.D2",
     xlab = "", ylab = "Distancia", sub = "")
rect.hclust(hc_cor, k = K, border = c("#2563EB", "#0D9488", "#DC2626", "#D97706"))
invisible(dev.off())

res_hc$Enlace <- factor(res_hc$Enlace, levels = enlaces)
res_hc$Distancia <- factor(res_hc$Distancia, levels = c("COR", "DTW", "SBD"))

p_enl <- ggplot(res_hc, aes(Enlace, Distancia, fill = ARI)) +
  geom_tile(colour = "white", linewidth = 0.6) +
  geom_text(aes(label = sprintf("%.2f", ARI)), size = 3.6, colour = "#0F2942") +
  scale_fill_gradient(low = "#FEE2E2", high = "#0D9488", limits = c(0, 1)) +
  labs(title = "ARI según distancia y enlace", x = NULL, y = NULL) +
  tema
guardar(p_enl, "04_enlaces.png", 7.6, 4.4)

# ----------------------------------------------------------------------------
# 7. Particionales: PAM (medoides) y k-Shape (SBD)
# ----------------------------------------------------------------------------
nbest <- function(m) {
  if (methods::is(m, "TSClusters")) return(m)
  m[[which.min(vapply(m, function(x) sum(x@cldist), numeric(1)))]]
}

cl_pam_cor <- pam(D$COR, K, diss = TRUE)$clustering
cl_pam_dtw <- pam(D$DTW, K, diss = TRUE)$clustering
ks_fit <- nbest(tsclust(series, type = "partitional", k = K, distance = "sbd",
                        centroid = "shape",
                        control = partitional_control(nrep = 5L),
                        seed = SEMILLA, trace = FALSE))
cl_ks <- ks_fit@cluster

res_part <- rbind(
  data.frame(Metodo = "PAM + Mantegna", Familia = "Particional",
             Distancia = "COR", Enlace = NA_character_,
             t(evaluar(cl_pam_cor, D$COR, sectores)), check.names = FALSE),
  data.frame(Metodo = "PAM + DTW", Familia = "Particional",
             Distancia = "DTW", Enlace = NA_character_,
             t(evaluar(cl_pam_dtw, D$DTW, sectores)), check.names = FALSE),
  data.frame(Metodo = "k-Shape (SBD)", Familia = "Particional",
             Distancia = "SBD", Enlace = NA_character_,
             t(evaluar(cl_ks, D$SBD, sectores)), check.names = FALSE)
)

res_hc_chr <- res_hc
res_hc_chr[] <- lapply(res_hc_chr, function(x) if (is.factor(x)) as.character(x) else x)
res <- rbind(res_hc_chr[, c("Metodo", "Familia", "Distancia", "Enlace",
                            "ARI", "NMI", "Pureza", "Silhouette")],
             res_part)
res <- res[order(-res$ARI, -res$Silhouette), ]
write.csv(res, file.path(DIR, "03_resultados.csv"), row.names = FALSE)

mejor <- res[1, ]
mejor_dist <- as.character(mejor$Distancia)
mejor_enl  <- as.character(mejor$Enlace)
cl_mejor <- if (grepl("k-Shape", mejor$Metodo)) {
  cl_ks
} else if (grepl("PAM", mejor$Metodo)) {
  pam(D[[mejor_dist]], K, diss = TRUE)$clustering
} else {
  cutree(hclust(D[[mejor_dist]], method = mejor_enl), K)
}
d_mejor <- D[[mejor_dist]]

cat("\nMejores resultados (ARI / Silhouette):\n")
print(res[1:7, c("Metodo", "ARI", "NMI", "Pureza", "Silhouette")],
      row.names = FALSE, digits = 3)

# ----------------------------------------------------------------------------
# 8. Comparación global y tiempos
# ----------------------------------------------------------------------------
p_rank <- ggplot(res, aes(reorder(Metodo, ARI), ARI, fill = Familia)) +
  geom_col(width = 0.72) +
  coord_flip() +
  scale_fill_manual(values = c("Jerárquico" = "#2563EB",
                               "Particional" = "#0D9488")) +
  scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25)) +
  labs(title = "Comparación global: ARI frente a los 4 sectores",
       x = NULL, y = "ARI") +
  tema
guardar(p_rank, "06_comparacion.png", 10, 6.4)

tiempo <- function(expr) unname(system.time(expr)["elapsed"])
tiempos <- data.frame(
  Distancia = c("Mantegna (COR)", "DTW (w = 10)", "SBD"),
  Segundos  = c(tiempo(dist_cor(Z)), tiempo(dist_dtw(Z)), tiempo(dist_sbd(Z)))
)
write.csv(tiempos, file.path(DIR, "05_tiempos.csv"), row.names = FALSE)
cat("\nTiempos de matriz de distancias (segundos):\n")
print(tiempos, row.names = FALSE, digits = 3)

# ----------------------------------------------------------------------------
# 9. Validación sin etiquetas: k = 2..6
# ----------------------------------------------------------------------------
set.seed(SEMILLA)
res_k <- do.call(rbind, lapply(2:6, function(k) {
  cl_hc  <- cutree(hclust(D$COR, "ward.D2"), k)
  cl_pam <- pam(D$COR, k, diss = TRUE)$clustering
  ks_k   <- nbest(tsclust(series, type = "partitional", k = k,
                          distance = "sbd", centroid = "shape",
                          control = partitional_control(nrep = 3L),
                          seed = SEMILLA, trace = FALSE))
  rbind(
    data.frame(k = k, metodo = "HC Mantegna (Ward)", indicador = "Silhouette",
               valor = sil_media(cl_hc, D$COR)),
    data.frame(k = k, metodo = "HC Mantegna (Ward)", indicador = "Pseudo-CH",
               valor = ch_gower(cl_hc, D$COR)),
    data.frame(k = k, metodo = "HC Mantegna (Ward)", indicador = "Estabilidad (ARI)",
               valor = estabilidad(D$COR, k, function(d) cutree(hclust(d, "ward.D2"), k))),
    data.frame(k = k, metodo = "PAM Mantegna", indicador = "Silhouette",
               valor = sil_media(cl_pam, D$COR)),
    data.frame(k = k, metodo = "PAM Mantegna", indicador = "Pseudo-CH",
               valor = ch_gower(cl_pam, D$COR)),
    data.frame(k = k, metodo = "PAM Mantegna", indicador = "Estabilidad (ARI)",
               valor = estabilidad(D$COR, k, function(d) pam(d, k, diss = TRUE)$clustering)),
    data.frame(k = k, metodo = "k-Shape (SBD)", indicador = "Silhouette",
               valor = sil_media(ks_k@cluster, D$SBD)),
    data.frame(k = k, metodo = "k-Shape (SBD)", indicador = "Pseudo-CH",
               valor = ch_gower(ks_k@cluster, D$SBD))
  )
}))
write.csv(res_k, file.path(DIR, "04_seleccion_k.csv"), row.names = FALSE)

kopt <- do.call(rbind, lapply(
  split(res_k, list(res_k$metodo, res_k$indicador), drop = TRUE),
  function(d) data.frame(metodo = d$metodo[1], indicador = d$indicador[1],
                         k = d$k[which.max(d$valor)])
))
write.csv(kopt, file.path(DIR, "04_kopt.csv"), row.names = FALSE)

p_k <- ggplot(res_k, aes(k, valor, colour = metodo)) +
  geom_line(linewidth = 0.8) +
  geom_point(size = 2.2) +
  facet_wrap(~indicador, scales = "free_y") +
  geom_vline(xintercept = K, linetype = "dashed", colour = "#64748B") +
  scale_colour_manual(values = c("HC Mantegna (Ward)" = "#2563EB",
                                 "PAM Mantegna" = "#0D9488",
                                 "k-Shape (SBD)" = "#DC2626")) +
  scale_x_continuous(breaks = 2:6) +
  labs(title = "Selección de k sin etiquetas (línea: K = 4)",
       x = "Número de clústeres", y = NULL) +
  tema
guardar(p_k, "07_seleccion_k.png", 10.5, 4.6)

# ----------------------------------------------------------------------------
# 10. ¿Qué orden AR? ACF/PACF y BIC -> p = 0
# ----------------------------------------------------------------------------
bic_ar <- function(x, p) {
  if (p == 0L) return(length(x) * log(mean(x^2)))
  fit <- ar.yw(x, order.max = p, aic = FALSE)
  length(x) * log(fit$var.pred) + p * log(length(x))
}

bic <- data.frame(
  p = 0:6,
  BIC = vapply(0:6, function(p) sum(vapply(series, bic_ar, numeric(1), p = p)),
               numeric(1))
)
p_opt <- bic$p[which.min(bic$BIC)]
write.csv(bic, file.path(DIR, "02_bic.csv"), row.names = FALSE)

sig_mat <- vapply(series, function(x) {
  ac <- acf(x, lag.max = 10, plot = FALSE)
  abs(ac$acf[-1]) > qnorm(0.975) / sqrt(length(x))
}, logical(10))

lb_mean <- vapply(series, function(x) Box.test(x, lag = 10, type = "Ljung-Box")$p.value,
                  numeric(1))
lb_sq <- vapply(series, function(x) Box.test(x^2, lag = 10, type = "Ljung-Box")$p.value,
                numeric(1))

diagnostico <- data.frame(
  metrica = c("p_opt", "series_con_PACF_significativa", "lags_PACF_significativos",
              "series_ruido_blanco_rechazado", "series_con_ARCH"),
  valor = c(p_opt, sum(colSums(sig_mat) > 0), sum(sig_mat),
            sum(lb_mean < 0.05), sum(lb_sq < 0.05))
)
write.csv(diagnostico, file.path(DIR, "02_diagnostico.csv"), row.names = FALSE)

acf_aapl <- data.frame(lag = 0:10,
                       valor = as.numeric(acf(series$AAPL, lag.max = 10,
                                              plot = FALSE)$acf))
pacf_aapl <- data.frame(lag = 1:10,
                        valor = as.numeric(pacf(series$AAPL, lag.max = 10,
                                                plot = FALSE)$acf))
ci <- qnorm(0.975) / sqrt(nrow(R))

p_acf <- ggplot(acf_aapl, aes(lag, valor)) +
  geom_hline(yintercept = 0, colour = "#64748B", linewidth = 0.3) +
  geom_hline(yintercept = c(-ci, ci), linetype = "dashed", colour = "#DC2626") +
  geom_col(fill = "#2563EB", width = 0.6) +
  labs(title = "ACF (AAPL)", x = "lag", y = NULL) +
  tema
p_pacf <- ggplot(pacf_aapl, aes(lag, valor)) +
  geom_hline(yintercept = 0, colour = "#64748B", linewidth = 0.3) +
  geom_hline(yintercept = c(-ci, ci), linetype = "dashed", colour = "#DC2626") +
  geom_col(fill = "#0D9488", width = 0.6) +
  labs(title = "PACF (AAPL)", x = "lag", y = NULL) +
  tema
p_bic <- ggplot(bic, aes(p, BIC)) +
  geom_line(colour = "#64748B", linewidth = 0.7) +
  geom_point(colour = "#2563EB", size = 2.2) +
  geom_point(data = bic[bic$p == p_opt, ], colour = "#DC2626", size = 3.4) +
  scale_x_continuous(breaks = 0:6) +
  labs(title = sprintf("BIC agregado: p* = %d", p_opt), x = "orden p", y = "BIC") +
  tema

p_diag <- (p_acf | p_pacf | p_bic) +
  plot_annotation(
    title = "¿Qué orden AR? La evidencia no justifica p = 4",
    subtitle = "ACF/PACF de un activo representativo; BIC agregado sobre las 16 series",
    theme = theme(plot.title = element_text(colour = "#0F2942", face = "bold"),
                  plot.subtitle = element_text(colour = "#64748B", size = 9))
  )
guardar(p_diag, "05_acf_pacf_bic.png", 12, 4.3)

cat(sprintf("\nAR(p): BIC elige p = %d; %d/16 series con PACF significativa.\n",
            p_opt, sum(colSums(sig_mat) > 0)))

# ----------------------------------------------------------------------------
# 11. MDS, confusión y Silhouette del mejor modelo
# ----------------------------------------------------------------------------
mds <- do.call(rbind, lapply(c("COR", "DTW"), function(dn) {
  xy <- cmdscale(D[[dn]], k = 2)
  data.frame(Dim1 = xy[, 1], Dim2 = xy[, 2],
             Activo = tickers, Sector = sectores, Espacio = dn)
}))
p_mds <- ggplot(mds, aes(Dim1, Dim2, colour = Sector)) +
  geom_point(size = 2.8) +
  geom_text(aes(label = Activo), vjust = -0.7, size = 3, show.legend = FALSE) +
  facet_wrap(~Espacio, scales = "free") +
  labs(title = "MDS del mercado: Mantegna (COR) vs. DTW",
       x = NULL, y = NULL) +
  tema
guardar(p_mds, "08_mds.png", 10.5, 5)

cl_precios <- cutree(hclust(dist_cor(scale(P)), "ward.D2"), K)
etq_mejor <- if (grepl("SBD", mejor$Metodo)) {
  "SBD + Ward (retornos z)"
} else {
  sprintf("%s (retornos z)", mejor$Metodo)
}
cm <- rbind(
  transform(as.data.frame(table(Sector = sectores, Cluster = cl_mejor)),
            Modelo = etq_mejor),
  transform(as.data.frame(table(Sector = sectores, Cluster = cl_precios)),
            Modelo = "Ward COR (precios)")
)
write.csv(
  data.frame(
    metrica = c("ARI_retornos", "ARI_precios", "pureza_retornos", "pureza_precios"),
    valor = c(ari(cl_mejor, sectores), ari(cl_precios, sectores),
              pureza(cl_mejor, sectores), pureza(cl_precios, sectores))
  ),
  file.path(DIR, "06_confusion.csv"), row.names = FALSE
)

p_conf <- ggplot(cm, aes(Cluster, Sector, fill = Freq)) +
  geom_tile(colour = "white") +
  geom_text(aes(label = Freq), size = 3.4, colour = "#0F2942") +
  facet_wrap(~Modelo) +
  scale_fill_gradient(low = "#F8FAFC", high = "#2563EB") +
  labs(title = "Matriz de confusión: retornos vs. precios", x = "Clúster", y = NULL) +
  tema
guardar(p_conf, "09_confusion.png", 9.2, 4.2)

sil_obj <- silhouette(cl_mejor, d_mejor)
df_sil <- data.frame(Activo = tickers,
                     Cluster = factor(sil_obj[, "cluster"]),
                     Sil = sil_obj[, "sil_width"])
df_sil <- df_sil[order(df_sil$Cluster, df_sil$Sil), ]
df_sil$Activo <- factor(df_sil$Activo, levels = df_sil$Activo)

p_sil <- ggplot(df_sil, aes(Activo, Sil, fill = Cluster)) +
  geom_col() +
  geom_hline(yintercept = mean(df_sil$Sil), linetype = "dashed",
             colour = "#64748B") +
  coord_flip() +
  labs(title = sprintf("Silhouette por activo: %s (media = %.3f)",
                       mejor$Metodo, mean(df_sil$Sil)),
       x = NULL, y = "Ancho de Silhouette") +
  tema
guardar(p_sil, "10_silhouette.png", 9, 5)

# ----------------------------------------------------------------------------
# 12. Cierre
# ----------------------------------------------------------------------------
writeLines(capture.output(sessionInfo()), file.path(DIR, "sessionInfo.txt"))
cat("\nListo. Figuras y tablas en:", normalizePath(DIR), "\n")
