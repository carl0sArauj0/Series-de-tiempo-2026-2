# ==============================================================================
# FIGURAS TEÓRICAS PARA LA PRESENTACIÓN DE AGRUPAMIENTO DE SERIES DE TIEMPO
# ------------------------------------------------------------------------------
# Genera 5 diagramas pedagógicos en alta resolución (dpi = 220) en figuras_teoria/:
#   teo_01_espuria_vs_estacionaria.png
#   teo_02_zscore_geometria.png
#   teo_03_euclidiana_vs_dtw.png
#   teo_04_mantegna_metrica.png
#   teo_05_flujo_metodologico.png
#
# Paleta alineada con custom.css de la presentación:
#   fondo #F8FAFC · azul marino #0F2942 · azul #2563EB · teal #0D9488
#   coral #DC2626 · gris #64748B
# ==============================================================================

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(scales)
  library(grid)
})

PAL <- list(
  bg     = "#F8FAFC",
  navy   = "#0F2942",
  blue   = "#2563EB",
  teal   = "#0D9488",
  coral  = "#DC2626",
  gray   = "#64748B",
  grid   = "#E2E8F0",
  soft   = "#F1F5F9",
  white  = "#FFFFFF"
)

DIR_FIG <- "figuras_teoria"
dir.create(DIR_FIG, showWarnings = FALSE)

tema_teo <- function(base = 12) {
  theme_minimal(base_size = base, base_family = "sans") +
    theme(
      plot.background      = element_rect(fill = PAL$bg, colour = NA),
      panel.background     = element_rect(fill = PAL$bg, colour = NA),
      panel.grid.minor     = element_blank(),
      panel.grid.major     = element_line(colour = PAL$grid, linewidth = 0.35),
      plot.title           = element_text(colour = PAL$navy, face = "bold",
                                          size = base + 1.5, margin = margin(b = 4)),
      plot.subtitle        = element_text(colour = PAL$gray, size = base - 1.5,
                                          margin = margin(b = 8)),
      plot.caption         = element_text(colour = PAL$gray, size = base - 2.5, hjust = 0),
      axis.text            = element_text(colour = PAL$gray, size = base - 1.5),
      axis.title           = element_text(colour = PAL$navy, size = base - 0.5),
      legend.position      = "bottom",
      legend.title         = element_blank(),
      legend.text          = element_text(colour = PAL$navy, size = base - 1.5),
      strip.text           = element_text(colour = PAL$navy, face = "bold"),
      plot.margin          = margin(14, 18, 10, 14)
    )
}

guardar <- function(p, nombre, ancho, alto) {
  ruta <- file.path(DIR_FIG, nombre)
  ggsave(ruta, p, width = ancho, height = alto, dpi = 220, bg = PAL$bg)
  cat(sprintf("  [ok] %-42s %6.2f x %6.2f in\n", nombre, ancho, alto))
  invisible(ruta)
}

# ------------------------------------------------------------------------------
# 1. CORRELACIÓN ESPURIA VS. ESTACIONARIEDAD
# ------------------------------------------------------------------------------
cat("1) Espuria vs. estacionaria...\n")

buscar_semilla <- function(n = 260, intentos = 4000) {
  mejor <- NULL
  mejor_score <- -Inf
  for (s in seq_len(intentos)) {
    set.seed(s)
    x <- cumsum(rnorm(n))
    y <- cumsum(rnorm(n))
    rp <- cor(x, y)
    rd <- cor(diff(x), diff(y))
    score <- rp - 2 * abs(rd)
    if (rp > 0.90 && abs(rd) < 0.10 && score > mejor_score) {
      mejor <- list(seed = s, x = x, y = y, rp = rp, rd = rd)
      mejor_score <- score
    }
  }
  mejor
}

sim <- buscar_semilla()
stopifnot(!is.null(sim))
cat(sprintf("   semilla %d | rho niveles = %.3f | rho diferencias = %.3f\n",
            sim$seed, sim$rp, sim$rd))

n <- length(sim$x)
df_niv <- data.frame(
  t = rep(seq_len(n), 2),
  valor = c(sim$x, sim$y),
  serie = factor(rep(c("X (I(1))", "Y (I(1))"), each = n),
                 levels = c("X (I(1))", "Y (I(1))"))
)
df_dif <- data.frame(
  t = rep(seq_len(n - 1), 2),
  valor = c(diff(sim$x), diff(sim$y)),
  serie = factor(rep(c("ΔX (I(0))", "ΔY (I(0))"), each = n - 1),
                 levels = c("ΔX (I(0))", "ΔY (I(0))"))
)

rango_sup <- range(df_niv$valor)

p_niv <- ggplot(df_niv, aes(t, valor, colour = serie)) +
  geom_line(linewidth = 0.85, alpha = 0.95) +
  scale_colour_manual(values = c("X (I(1))" = PAL$blue, "Y (I(1))" = PAL$teal)) +
  annotate("label", x = n * 0.035, y = rango_sup[2] * 0.94,
           hjust = 0, vjust = 1,
           label = sprintf("ρ muestral = %.2f  (espuria)", sim$rp),
           fill = "#FEF2F2", colour = PAL$coral,
           size = 4.8, fontface = "bold") +
  labs(title = "Niveles: dos caminatas aleatorias independientes",
       subtitle = "Ambas son I(1): la tendencia compartida infla la correlación",
       x = NULL, y = "Nivel") +
  tema_teo(16) +
  theme(legend.position = "none")

p_dif <- ggplot(df_dif, aes(t, valor, colour = serie)) +
  geom_hline(yintercept = 0, colour = PAL$gray, linewidth = 0.3) +
  geom_line(linewidth = 0.55, alpha = 0.9) +
  scale_colour_manual(values = c("ΔX (I(0))" = PAL$blue, "ΔY (I(0))" = PAL$teal)) +
  annotate("label", x = n * 0.035, y = max(df_dif$valor) * 0.92,
           hjust = 0, vjust = 1,
           label = sprintf("ρ diferencias = %.2f  (verdadera ≈ 0)", sim$rd),
           fill = "#F0FDFA", colour = PAL$teal,
           size = 4.8, fontface = "bold") +
  labs(title = "Primeras diferencias: procesos estacionarios",
       subtitle = "Al diferenciar, la co-tendencia desaparece y emerge la relación real",
       x = "t", y = "Δ Nivel") +
  tema_teo(16) +
  theme(legend.position = "none")

p1 <- (p_niv / p_dif) +
  plot_annotation(
    title = "Correlación espuria (Granger & Newbold, 1974) vs. estacionariedad",
    caption = "Simulación propia en R: dos caminatas aleatorias gaussianas independientes, n = 260.",
    theme = theme(
      plot.background = element_rect(fill = PAL$bg, colour = NA),
      plot.title = element_text(colour = PAL$navy, face = "bold", size = 16,
                                margin = margin(4, 0, 2, 12)),
      plot.caption = element_text(colour = PAL$gray, size = 9, hjust = 0,
                                  margin = margin(6, 0, 0, 12))
    )
  )
guardar(p1, "teo_01_espuria_vs_estacionaria.png", 8.8, 5.4)

# ------------------------------------------------------------------------------
# 2. GEOMETRÍA DEL Z-SCORE
# ------------------------------------------------------------------------------
cat("2) Geometría del z-score...\n")

t <- seq_len(140)
forma <- sin(2 * pi * t / 38) + 0.40 * cos(2 * pi * t / 17) + 0.012 * t
x <- 1.0 * forma
y <- 4.3 * forma
zx <- as.numeric(scale(x))
zy <- as.numeric(scale(y))

df_raw <- data.frame(t = rep(t, 2), valor = c(x, y),
                     serie = factor(rep(c("X  (sigma = 1.0)", "Y  (sigma = 4.3)"), each = length(t)),
                                    levels = c("X  (sigma = 1.0)", "Y  (sigma = 4.3)")))
df_z <- data.frame(t = rep(t, 2), valor = c(zx, zy),
                   serie = factor(rep(c("z(X)", "z(Y)"), each = length(t)),
                                  levels = c("z(X)", "z(Y)")))

p_raw <- ggplot(df_raw, aes(t, valor, colour = serie)) +
  geom_line(linewidth = 0.95) +
  scale_colour_manual(values = c("X  (sigma = 1.0)" = PAL$blue, "Y  (sigma = 4.3)" = PAL$teal)) +
  labs(title = "Antes: misma forma, distinta volatilidad",
       subtitle = "La escala domina la distancia euclidiana",
       x = NULL, y = "Valor") +
  tema_teo(15.5) +
  theme(legend.position = "bottom")

p_z <- ggplot(df_z, aes(t, valor, colour = serie, linetype = serie)) +
  geom_line(linewidth = 1.05) +
  scale_colour_manual(values = c("z(X)" = PAL$blue, "z(Y)" = PAL$coral)) +
  scale_linetype_manual(values = c("z(X)" = "solid", "z(Y)" = "22")) +
  annotate("label", x = 6, y = 2.55, hjust = 0,
           label = "z(X) = z(Y): colapsan",
           fill = "#EFF6FF", colour = PAL$blue,
           size = 4.7, fontface = "bold") +
  coord_cartesian(ylim = c(-2.8, 3.1)) +
  labs(title = "Después: z-score iguala la escala",
       subtitle = "La forma queda aislada; la distancia mide correlación",
       x = "t", y = "Valor z") +
  tema_teo(15.5) +
  theme(legend.position = "bottom")

p2 <- (p_raw | p_z) +
  plot_annotation(
    title = "Estandarizar es proyectar sobre la esfera unitaria",
    caption = "Series sintéticas proporcionales: Y = 4.3 X. Tras z-score, z(X) = z(Y) exactamente.",
    theme = theme(
      plot.background = element_rect(fill = PAL$bg, colour = NA),
      plot.title = element_text(colour = PAL$navy, face = "bold", size = 16,
                                margin = margin(4, 0, 2, 12)),
      plot.caption = element_text(colour = PAL$gray, size = 9, hjust = 0,
                                  margin = margin(6, 0, 0, 12))
    )
  )
guardar(p2, "teo_02_zscore_geometria.png", 9.2, 4.5)

# ------------------------------------------------------------------------------
# 3. EUCLIDIANA (LOCK-STEP) VS. DTW
# ------------------------------------------------------------------------------
cat("3) Euclidiana vs. DTW...\n")

n3 <- 64L
w3 <- 10L
tt <- seq(0, 2 * pi, length.out = n3)
x3 <- sin(tt) + 0.16 * sin(3 * tt)
y3 <- sin(1.18 * tt - 0.72) + 0.16 * sin(3 * (1.18 * tt - 0.72))

C <- outer(x3, y3, function(a, b) (a - b)^2)
D <- matrix(Inf, n3, n3)
D[1, 1] <- C[1, 1]
for (j in 2:min(n3, w3 + 1L)) D[1, j] <- C[1, j] + D[1, j - 1]
for (i in 2:min(n3, w3 + 1L)) D[i, 1] <- C[i, 1] + D[i - 1, 1]
for (i in 2:n3) {
  for (j in 2:n3) {
    if (abs(i - j) <= w3) {
      D[i, j] <- C[i, j] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    }
  }
}
dtw_dist <- sqrt(D[n3, n3])

camino_i <- n3; camino_j <- n3
camino <- matrix(c(camino_i, camino_j), ncol = 2)
while (camino_i > 1 || camino_j > 1) {
  opciones <- rbind(
    c(camino_i - 1, camino_j),
    c(camino_i, camino_j - 1),
    c(camino_i - 1, camino_j - 1)
  )
  validas <- opciones[, 1] >= 1 & opciones[, 2] >= 1
  opciones <- opciones[validas, , drop = FALSE]
  vals <- D[opciones]
  k <- which.min(vals)
  camino_i <- opciones[k, 1]; camino_j <- opciones[k, 2]
  camino <- rbind(c(camino_i, camino_j), camino)
}
colnames(camino) <- c("i", "j")
camino <- as.data.frame(camino)

df_lineas <- data.frame(
  i = rep(seq_len(n3), 2),
  valor = c(x3, y3),
  serie = factor(rep(c("X", "Y"), each = n3), levels = c("X", "Y"))
)

paso <- 5L
seg_lock <- data.frame(
  i = seq(1, n3, by = paso),
  y1 = x3[seq(1, n3, by = paso)],
  y2 = y3[seq(1, n3, by = paso)]
)

p_lock <- ggplot(df_lineas, aes(i, valor, colour = serie)) +
  geom_segment(data = seg_lock, aes(x = i, xend = i, y = y1, yend = y2),
               inherit.aes = FALSE, colour = PAL$coral, alpha = 0.55, linewidth = 0.45) +
  geom_line(linewidth = 1.0) +
  scale_colour_manual(values = c(X = PAL$blue, Y = PAL$teal)) +
  labs(title = "(a) Lock-step: L2",
       subtitle = "Empareja el mismo instante t con t",
       x = "t", y = "Valor") +
  tema_teo(14) +
  theme(legend.position = "none")

paso_c <- 4L
idx_c <- seq(1, nrow(camino), by = paso_c)
seg_dtw <- data.frame(
  x    = camino$i[idx_c],
  xend = camino$j[idx_c],
  y    = x3[camino$i[idx_c]],
  yend = y3[camino$j[idx_c]]
)

p_dtw <- ggplot(df_lineas, aes(i, valor, colour = serie)) +
  geom_segment(data = seg_dtw, aes(x = x, xend = xend, y = y, yend = yend),
               inherit.aes = FALSE, colour = PAL$teal, alpha = 0.55, linewidth = 0.55) +
  geom_line(linewidth = 1.0) +
  scale_colour_manual(values = c(X = PAL$blue, Y = PAL$teal)) +
  labs(title = "(b) Alineamiento elástico: DTW",
       subtitle = "Conecta picos con picos y valles con valles",
       x = "t", y = "Valor") +
  tema_teo(14) +
  theme(legend.position = "none")

banda <- expand.grid(i = seq_len(n3), j = seq_len(n3))
banda$D <- as.vector(D)
banda$D[!is.finite(banda$D)] <- NA_real_

p_costo <- ggplot(banda, aes(j, i, fill = D)) +
  geom_raster() +
  scale_fill_gradientn(
    colours = c("#F8FAFC", "#DBEAFE", "#3B82F6", "#1E3A8A"),
    na.value = PAL$bg, trans = "sqrt", name = "D(i,j)"
  ) +
  geom_abline(slope = 1, intercept = c(-w3, w3), linetype = "dashed",
              colour = PAL$coral, linewidth = 0.55) +
  geom_path(data = camino, aes(j, i), inherit.aes = FALSE,
            colour = PAL$coral, linewidth = 0.95) +
  coord_fixed(expand = FALSE) +
  annotate("text", x = n3 * 0.20, y = n3 * 0.90,
           label = sprintf("banda |i - j| <= %d", w3),
           colour = PAL$coral, size = 4.0, fontface = "bold", hjust = 0) +
  labs(title = "(c) Costo acumulado D(i,j)",
       subtitle = sprintf("DTW(w=%d) = %.2f  ·  camino óptimo en coral", w3, dtw_dist),
       x = "indice j (Y)", y = "indice i (X)") +
  tema_teo(14) +
  theme(legend.position = "right",
        legend.key.height = unit(0.7, "cm"),
        legend.title = element_text(size = 9))

p3 <- (p_lock | p_dtw | p_costo) +
  plot_layout(widths = c(1, 1, 1.05)) +
  plot_annotation(
    title = "Distancia rígida vs. alineamiento elástico con banda de Sakoe-Chiba",
    caption = sprintf("Dos ondas desfasadas y deformadas (n = %d). DTW = sqrt(D(n,n)) = %.2f; costo O(T·w).", n3, dtw_dist),
    theme = theme(
      plot.background = element_rect(fill = PAL$bg, colour = NA),
      plot.title = element_text(colour = PAL$navy, face = "bold", size = 15,
                                margin = margin(4, 0, 2, 12)),
      plot.caption = element_text(colour = PAL$gray, size = 9, hjust = 0,
                                  margin = margin(6, 0, 0, 12))
    )
  )
guardar(p3, "teo_03_euclidiana_vs_dtw.png", 12.6, 4.7)

# ------------------------------------------------------------------------------
# 4. MÉTRICA DE MANTEGNA
# ------------------------------------------------------------------------------
cat("4) Métrica de Mantegna...\n")

rho <- seq(-1, 1, length.out = 500)
dcor <- sqrt(2 * (1 - rho))
puntos <- data.frame(rho = c(-1, 0, 1), d = sqrt(2 * (1 - c(-1, 0, 1))))
etiquetas <- data.frame(
  rho = c(-1, 0, 1),
  d = sqrt(2 * (1 - c(-1, 0, 1))),
  label = c("ρ = −1  →  2", "ρ = 0  →  √2", "ρ = 1  →  0"),
  hjust = c(0.05, 0.5, 0.95),
  vjust = c(-0.75, -0.9, 1.55)
)

p_curva <- ggplot(data.frame(rho = rho, d = dcor), aes(rho, d)) +
  geom_hline(yintercept = c(0, sqrt(2), 2), linetype = "dotted",
             colour = PAL$grid, linewidth = 0.5) +
  geom_line(colour = PAL$blue, linewidth = 1.2) +
  geom_point(data = puntos, aes(rho, d), colour = PAL$coral, size = 3.2) +
  geom_label(data = etiquetas, aes(rho, d, label = label, hjust = hjust, vjust = vjust),
             size = 4.4, colour = PAL$navy,
             fill = "#FFFFFF", linewidth = 0.25, alpha = 0.95) +
  scale_x_continuous(breaks = c(-1, -0.5, 0, 0.5, 1)) +
  scale_y_continuous(limits = c(-0.15, 2.35), breaks = c(0, sqrt(2), 2),
                     labels = c("0", "sqrt(2)", "2")) +
  labs(title = "(a) La curva d_COR = √(2(1 − ρ))",
       subtitle = "Monótona decreciente, acotada en [0, 2]",
       x = expression(rho), y = expression(d[COR])) +
  tema_teo(15)

theta <- pi / 3
circ <- data.frame(x = cos(seq(0, 2 * pi, length.out = 200)),
                   y = sin(seq(0, 2 * pi, length.out = 200)))
u <- c(1, 0)
v <- c(cos(theta), sin(theta))
arco <- data.frame(x = cos(seq(0, theta, length.out = 80)),
                   y = sin(seq(0, theta, length.out = 80)))

p_geo <- ggplot() +
  geom_path(data = circ, aes(x, y), colour = PAL$gray, linewidth = 0.6) +
  geom_path(data = arco, aes(x, y), colour = PAL$coral, linewidth = 0.9) +
  geom_segment(aes(x = 0, y = 0, xend = u[1], yend = u[2]),
               arrow = arrow(length = unit(0.13, "in"), type = "closed"),
               colour = PAL$blue, linewidth = 1.0) +
  geom_segment(aes(x = 0, y = 0, xend = v[1], yend = v[2]),
               arrow = arrow(length = unit(0.13, "in"), type = "closed"),
               colour = PAL$teal, linewidth = 1.0) +
  geom_segment(aes(x = u[1], y = u[2], xend = v[1], yend = v[2]),
               colour = PAL$coral, linewidth = 1.1) +
  annotate("text", x = 0.50, y = 0.10, label = "theta", parse = TRUE,
           colour = PAL$coral, size = 4.8, fontface = "bold") +
  annotate("text", x = 0.84, y = 0.52, label = "d[COR]", parse = TRUE,
           colour = PAL$coral, size = 4.8, fontface = "bold") +
  annotate("text", x = 1.02, y = -0.05, label = "u[X]", parse = TRUE,
           colour = PAL$blue, size = 4.6, hjust = 0) +
  annotate("text", x = 0.47, y = 0.91, label = "u[Y]", parse = TRUE,
           colour = PAL$teal, size = 4.6) +
  annotate("text", x = 0, y = -0.16, label = "rho == cos(theta)", parse = TRUE,
           colour = PAL$navy, size = 4.6) +
  coord_fixed(xlim = c(-0.06, 1.20), ylim = c(-0.22, 1.10), expand = FALSE) +
  labs(title = "(b) Vectores unitarios y ángulo",
       subtitle = "d_COR es la cuerda: una norma, por tanto métrica") +
  tema_teo(15) +
  theme(axis.text = element_blank(), axis.title = element_blank(),
        panel.grid = element_blank(), axis.ticks = element_blank())

p4 <- (p_curva | p_geo) +
  plot_layout(widths = c(1.25, 1)) +
  plot_annotation(
    title = "Transformación de Mantegna (1999): de correlación a distancia métrica",
    caption = "Si rho = 1, d = 0; si rho = 0, d = sqrt(2); si rho = -1, d = 2. La desigualdad triangular se hereda de la norma euclidiana.",
    theme = theme(
      plot.background = element_rect(fill = PAL$bg, colour = NA),
      plot.title = element_text(colour = PAL$navy, face = "bold", size = 15,
                                margin = margin(4, 0, 2, 12)),
      plot.caption = element_text(colour = PAL$gray, size = 8.5, hjust = 0,
                                  margin = margin(6, 0, 0, 12))
    )
  )
guardar(p4, "teo_04_mantegna_metrica.png", 9.8, 4.4)

# ------------------------------------------------------------------------------
# 5. FLUJO METODOLÓGICO (pipeline)
# ------------------------------------------------------------------------------
cat("5) Flujo metodológico...\n")

nodos <- data.frame(
  x = c(8.5, 24.5, 40.5, 56.5, 72.5, 88.5),
  titulo = c("16 series\nP[t]",
             "ADF\nI(1) -> r[t]",
             "z-score\nmedia 0\nsd 1",
             "Distancias\nMantegna · DTW\nSBD",
             "Algoritmos\nWard · PAM\nk-Shape",
             "Validación\nARI · Sil · CH\nEstabilidad"),
  paso = c("datos", "diferenciar", "escalar", "medir", "agrupar", "validar"),
  color = c("#0F2942", "#2563EB", "#2563EB", "#0D9488", "#0F2942", "#DC2626"),
  fill  = c("#F1F5F9", "#EFF6FF", "#EFF6FF", "#F0FDFA", "#F1F5F9", "#FEF2F2")
)

cajas <- data.frame(
  xmin = nodos$x - 6.6, xmax = nodos$x + 6.6,
  ymin = 40, ymax = 70,
  fill = nodos$fill, border = nodos$color,
  label = nodos$titulo, text_col = "#0F2942", size = 2.9
)

flechas <- data.frame(
  x = nodos$x[-nrow(nodos)] + 6.9,
  xend = nodos$x[-1] - 6.9,
  y = 55, yend = 55
)

p5 <- ggplot() +
  geom_rect(data = cajas,
            aes(xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax,
                fill = fill, colour = border),
            linewidth = 0.45, inherit.aes = FALSE) +
  geom_text(data = cajas,
            aes(x = (xmin + xmax) / 2, y = (ymin + ymax) / 2,
                label = label, colour = text_col, size = size),
            lineheight = 1.05, fontface = "bold", inherit.aes = FALSE) +
  geom_segment(data = flechas,
               aes(x = x, xend = xend, y = y, yend = yend),
               colour = PAL$gray, linewidth = 0.55,
               arrow = arrow(length = unit(0.12, "in"), type = "closed"),
               inherit.aes = FALSE) +
  geom_point(data = nodos, aes(x = x, y = 76), colour = PAL$navy,
             size = 4.4, inherit.aes = FALSE) +
  geom_text(data = nodos, aes(x = x, y = 76, label = seq_len(nrow(nodos))),
            colour = PAL$white, size = 2.5, fontface = "bold",
            inherit.aes = FALSE) +
  geom_text(data = nodos, aes(x = x, y = 31, label = paso),
            colour = PAL$gray, size = 2.4, inherit.aes = FALSE) +
  annotate("text", x = 50, y = 11,
           label = "Cada decisión se justifica con un diagnóstico:  ADF  ->  ACF/PACF + BIC  ->  Silhouette / estabilidad",
           colour = PAL$gray, size = 3.0, fontface = "italic") +
  scale_fill_identity() +
  scale_colour_identity() +
  scale_size_identity() +
  coord_cartesian(xlim = c(0, 100), ylim = c(4, 84), expand = FALSE) +
  theme_void(base_size = 12) +
  theme(
    plot.background = element_rect(fill = PAL$bg, colour = NA),
    plot.margin = margin(6, 8, 4, 8)
  )

guardar(p5, "teo_05_flujo_metodologico.png", 11.8, 4.4)

cat("\nListo. Figuras en:", normalizePath(DIR_FIG), "\n")
