# Figuras para la Parte 1: datos, log y aprendizaje automático.
# Ejecutar desde proyecto_R: Rscript presentacion/figuras_parte1.R
library(ggplot2)
library(patchwork)

raiz <- "."
for (f in c("datos", "evaluacion", "sarima", "ml", "graficos"))
  source(file.path(raiz, "R", paste0(f, ".R")), encoding = "UTF-8")

d <- leer_pm10(raiz)
y <- serie_ts(log(d$pm10))
y_ent <- hasta(y, FIN_ENTRENA)
res <- readRDS(file.path(raiz, "data", "resultados.rds"))

# 1. Serie original y logarítmica, con tendencia STL y cortes
ggsave("presentacion/01_serie.png", graf_serie(d, tendencia = TRUE), width = 10, height = 4.5, dpi = 170)
ggsave("presentacion/02_log.png", graf_serie(d, log = TRUE, tendencia = TRUE), width = 10, height = 4.5, dpi = 170)

# 2. Box-Cox sobre el entrenamiento
x_ent <- serie_ts(d$pm10[1:FIN_ENTRENA])
ggsave("presentacion/03_boxcox.png", graf_boxcox(x_ent), width = 8, height = 4.5, dpi = 170)

# 3. ACF y PACF
ggsave("presentacion/04_acf.png",
       graf_acf(y_ent, "log(PM10), entrenamiento") /
       graf_acf(diff(y_ent, 12), "Diferencia estacional, entrenamiento"),
       width = 10, height = 7, dpi = 170)

# 4. Estacionalidad
ggsave("presentacion/05_caja.png", graf_caja_mes(d, log = TRUE), width = 9, height = 4.5, dpi = 170)
png("presentacion/06_monthplot.png", width = 1500, height = 800, res = 160)
graf_monthplot(y)
dev.off()

# 5. Árbol para h = 1
png("presentacion/07_arbol.png", width = 1600, height = 1000, res = 160)
graf_arbol(res$arbol$modelo[[1]], h = 1)
dev.off()

# 6. Pronósticos con origen rodante: comparación de los tres modelos de ML
modelos_ml <- c("Árbol", "MLP", "LSTM")
ggsave("presentacion/08_ml_validacion.png",
       graf_prediccion(res$pron, "Validación", 1, res$sarima_final, modelos_ml) /
       graf_prediccion(res$pron, "Validación", 6, res$sarima_final, modelos_ml),
       width = 10, height = 7, dpi = 170)
ggsave("presentacion/09_ml_prueba.png",
       graf_prediccion(res$pron, "Prueba", 1, res$sarima_final, modelos_ml) /
       graf_prediccion(res$pron, "Prueba", 6, res$sarima_final, modelos_ml),
       width = 10, height = 7, dpi = 170)

# 7. Comparación de RECM en log: validación y prueba
seleccion <- unique(c(modelos_ml, "Ingenuo estacional", res$sarima_final))
gv <- tabla_global(res$pron, "Validación")
gp <- tabla_global(res$pron, "Prueba")
comp <- rbind(
  data.frame(Conjunto = "Validación", Modelo = gv$modelo, RECM = gv$RECM_log),
  data.frame(Conjunto = "Prueba",     Modelo = gp$modelo, RECM = gp$RECM_log)
)
comp <- comp[comp$Modelo %in% seleccion, ]
comp$Modelo <- factor(comp$Modelo, levels = rev(seleccion))
ggsave("presentacion/10_comparacion.png",
       ggplot(comp, aes(Modelo, RECM, fill = Conjunto)) +
         geom_col(position = "dodge", width = 0.65) +
         geom_text(aes(label = sprintf("%.3f", RECM)), position = position_dodge(width = 0.65),
                   hjust = -0.12, size = 3) +
         coord_flip() + scale_y_continuous(expand = expansion(c(0, 0.15))) +
         scale_fill_manual(values = c(Validación = "#9dc8f7", Prueba = "#257de0")) +
         labs(x = NULL, y = "RECM en log, h = 1 a 6", title = "Aprendizaje automático frente a referencias") +
         tema() + theme(panel.grid.major.y = element_blank()),
       width = 9, height = 5, dpi = 170)

# 8. Costo de búsqueda y parámetros
costo <- res$costo[res$costo$Modelo %in% c(modelos_ml, res$sarima_final), ]
costo$Modelo <- factor(costo$Modelo, levels = rev(c(modelos_ml, res$sarima_final)))
p_t <- ggplot(costo, aes(Modelo, t_búsqueda_s)) +
  geom_col(fill = "#27ae60", width = 0.6) + coord_flip() +
  scale_y_log10() + labs(x = NULL, y = "segundos (log)", title = "Tiempo de búsqueda") + tema()
p_p <- ggplot(costo, aes(Modelo, Parámetros)) +
  geom_col(fill = "#8e44ad", width = 0.6) + coord_flip() +
  scale_y_log10() + labs(x = NULL, y = "parámetros (log)", title = "Complejidad") + tema()
ggsave("presentacion/11_costo.png", p_t + p_p, width = 10, height = 4.5, dpi = 170)

# 9. Próximos 6 meses según los modelos de ML y el SARIMA
fut <- res$futuro6
png("presentacion/12_futuro_ml.png", width = 1600, height = 800, res = 160)
matplot(as.Date(paste0(fut$Mes, "-01")), as.matrix(fut[, -1]), type = "b", pch = 16,
        lty = 1, xlab = "Mes", ylab = "PM10 (µg/m³)",
        main = "Pronóstico 2025: SARIMA, árbol, MLP y LSTM")
legend("topright", names(fut)[-1], col = seq_len(ncol(fut) - 1), pch = 16, lty = 1, bty = "n")
dev.off()

# 10. Estrategias de pronóstico en validación
ggsave("presentacion/13_estrategias.png", graf_estrategias(res$estrategias), width = 10, height = 4.5, dpi = 170)
