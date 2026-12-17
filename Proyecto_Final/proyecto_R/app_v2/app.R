# App del proyecto, versión 2. Desde proyecto_R:  shiny::runApp("app_v2")
# Mismo contenido que app/: usa R/, data/redes.rds y data/resultados.rds, y no entrena nada.
# Además de los paquetes de paquetes.R necesita bsicons:  install.packages("bsicons")
library(shiny)
library(bslib)
library(bsicons)
library(plotly)

raiz <- ".."
aqui <- environment()     # las funciones quedan en este entorno para poder cambiar su tema
for (f in c("datos", "evaluacion", "sarima", "ml", "graficos"))
  source(file.path(raiz, "R", paste0(f, ".R")), local = aqui, encoding = "UTF-8")

# ---- Datos y resultados guardados ----------------------------------------------
d <- leer_pm10(raiz)
y <- serie_ts(log(d$pm10))
y_ent <- hasta(y, FIN_ENTRENA)
res <- readRDS(file.path(raiz, "data", "resultados.rds"))
redes <- readRDS(file.path(raiz, "data", "redes.rds"))
ml <- list(`Árbol` = res$arbol, MLP = redes$MLP, LSTM = redes$LSTM)
ELEGIDO <- res$sarima_final
g_val <- tabla_global(res$pron, "Validación")
g_pru <- tabla_global(res$pron, "Prueba")
error_de <- function(g, m, med = "RECM_log") g[[med]][g$modelo == m]

CONJ <- c("Validación", "Prueba")
MEDIDAS <- c("RECM en log" = "RECM_log", "MAE en log" = "MAE_log", "RECM en niveles (µg/m³)" = "RECM_nivel",
             "MAE en niveles (µg/m³)" = "MAE_nivel", "MAPE (%)" = "MAPE")
nombre_med <- function(m) names(MEDIDAS)[MEDIDAS == m]
valor <- function(v, med) sprintf(if (grepl("log", med)) "%.3f" else "%.2f", v)
texto_p <- function(p) if (p < 0.001) "p < 0.001" else sprintf("p = %.3f", p)
enumerar <- function(x) if (length(x) < 2) x else
  paste(paste(head(x, -1), collapse = ", "), "y", tail(x, 1))

# ---- Colores: uno por modelo, en claro y en oscuro ------------------------------
PALETA <- list(
  claro = list(modelos = c(Real = "#1f2a3a", SARIMA = "#257de0", `Árbol` = "#f47230", MLP = "#00b894",
                           LSTM = "#f2a600", `Ingenuo estacional` = "#64707f", Persistencia = "#9aa5b1",
                           ARMA = "#84b9f3", ARIMA = "#84b9f3"),
               texto = "#1f2a3a", tenue = "#5b6675", rejilla = "#e9edf2", sup = "#ffffff", ref = "#dc3c3d"),
  oscuro = list(modelos = c(Real = "#e6ebf1", SARIMA = "#338ced", `Árbol` = "#e76624", MLP = "#00a888",
                            LSTM = "#d28e05", `Ingenuo estacional` = "#9aa5b1", Persistencia = "#6f7b89",
                            ARMA = "#1b64be", ARIMA = "#1b64be"),
                texto = "#e6ebf1", tenue = "#a3afbd", rejilla = "#2b3541", sup = "#1a212b", ref = "#eb6263"))
P <- PALETA$claro

# Las cuatro variantes del SARIMA comparten color
familia <- function(m) ifelse(grepl("^SARIMA", m), "SARIMA", m)

# Fija los colores que leen las funciones de R/graficos.R. `base` es el color de la serie dibujada.
modo <- function(oscuro, base = "Real") {
  P <<- if (isTRUE(oscuro)) PALETA$oscuro else PALETA$claro
  COL <<- P$modelos[names(LIN)]
  AZUL <<- P$modelos[[familia(base)]]
  ROJO <<- P$ref
}

tema <- function() theme_minimal(base_size = 12) +
  theme(text = element_text(color = P$texto), axis.text = element_text(color = P$tenue),
        axis.title = element_text(color = P$tenue), strip.text = element_text(color = P$texto, face = "bold"),
        panel.grid.minor = element_blank(), panel.grid.major.x = element_blank(),
        panel.grid.major.y = element_line(color = P$rejilla, linewidth = 0.4),
        legend.position = "top", legend.title = element_blank())

# ggplot -> plotly con tipografía, fechas y etiquetas comunes.
# nombres: rótulo de cada traza de línea sin leyenda (NA = sin etiqueta al pasar el cursor)
vestir <- function(g, fecha = FALSE, nombres = NULL, formato = ".2f", texto = FALSE, junto = fecha, arriba = 30,
                   posicion = "middle center") {
  p <- ggplotly(g + labs(title = NULL, subtitle = NULL), tooltip = if (texto) "text" else "all")
  a_fecha <- function(x) format(as.Date(as.numeric(x), origin = "1970-01-01"), "%Y-%m-%d")
  banda <- 0
  for (i in seq_along(p$x$data)) {
    t <- p$x$data[[i]]
    if (fecha && !is.null(t$x)) t$x <- a_fecha(t$x)
    if (identical(t$fill, "toself") && identical(t$type, "scatter")) {
      banda <- banda + 1
      t$fillcolor <- c("rgba(51,140,237,.18)", "rgba(51,140,237,.30)")[min(banda, 2)]
      t$hoverinfo <- "skip"
      t$text <- NULL
    } else if (identical(t$mode, "text")) {
      t$textfont$color <- P$texto
      t$hoverinfo <- "skip"
      t$textposition <- posicion
    } else if (identical(t$type, "box")) {
      t$marker <- list(color = P$ref, size = 5)
    } else if (!texto && identical(t$type, "scatter")) {
      n <- if (!is.null(nombres)) nombres[i] else if (is.null(t$name)) "" else t$name
      if (length(unique(t$x)) <= 2 || is.na(n)) {
        t$hoverinfo <- "skip"
      } else {
        t$name <- n
        t$hovertemplate <- paste0("%{y:", formato, "}<extra>", n, "</extra>")
      }
      t$text <- NULL
    }
    p$x$data[[i]] <- t
  }
  if (fecha) for (eje in grep("^xaxis", names(p$x$layout), value = TRUE)) {
    e <- p$x$layout[[eje]]
    e[c("ticktext", "tickvals", "categoryorder", "categoryarray")] <- NULL
    e$type <- "date"; e$tickmode <- "auto"; e$nticks <- 10; e$hoverformat <- "%b %Y"
    e$range <- a_fecha(e$range)
    p$x$layout[[eje]] <- e
  }
  p |>
    plotly::layout(font = list(family = "Inter, sans-serif", color = P$texto),
                   paper_bgcolor = "rgba(0,0,0,0)", plot_bgcolor = "rgba(0,0,0,0)",
                   hovermode = if (junto) "x unified" else "closest",
                   hoverlabel = list(bgcolor = P$sup, bordercolor = P$rejilla,
                                     font = list(family = "Inter, sans-serif", color = P$texto)),
                   legend = list(orientation = "h", x = 0, y = 1.05, yanchor = "bottom",
                                 title = list(text = ""), font = list(color = P$texto)),
                   margin = list(t = arriba)) |>
    config(displayModeBar = FALSE, locale = "es")
}

# ---- Gráficos propios de esta versión -------------------------------------------
v2_caja <- function(d, log) {
  d$mes <- factor(MESES[as.integer(format(d$fecha, "%m"))], MESES)
  d$v <- if (log) log(d$pm10) else d$pm10
  ggplot(d, aes(mes, v)) + geom_boxplot(fill = P$modelos[["Ingenuo estacional"]], alpha = 0.35, color = P$texto,
                                        outlier.color = ROJO, width = 0.6, linewidth = 0.4) +
    labs(x = NULL, y = if (log) "log(PM10)" else "PM10 (µg/m³)") + tema()
}

v2_monthplot <- function(d) {
  d$m <- as.integer(format(d$fecha, "%m"))
  d$v <- log(d$pm10)
  d$x <- d$m - 0.4 + 0.8 * (as.integer(format(d$fecha, "%Y")) - 2007) / 17
  d$et <- sprintf("%s: %.2f", d$mes, d$v)
  md <- aggregate(v ~ m, d, mean)
  md$et <- sprintf("Media de %s: %.2f", MESES[md$m], md$v)
  ggplot(d, aes(x, v, group = m, text = et)) + geom_line(color = AZUL, linewidth = 0.5) +
    geom_segment(data = md, aes(x = m - 0.4, xend = m + 0.4, y = v, yend = v, text = et),
                 color = ROJO, linewidth = 1, inherit.aes = FALSE) +
    scale_x_continuous(breaks = 1:12, labels = MESES) + labs(x = NULL, y = "log(PM10)") + tema()
}

v2_barras <- function(conj, med) {
  r <- metricas(res$pron[res$pron$conjunto == conj, ])
  r$v <- r[[med]]
  r <- r[order(-r$v), ]
  r$rot <- ifelse(r$modelo == ELEGIDO, paste0(r$modelo, " (elegido)"), r$modelo)
  r$rot <- factor(r$rot, r$rot)
  r$et <- sprintf("%s: %s", r$modelo, valor(r$v, med))
  ggplot(r, aes(v, rot, fill = familia(modelo), text = et)) + geom_col(width = 0.62) +
    geom_text(aes(x = v + max(v) * 0.01, label = valor(v, med)), color = P$texto, size = 3.4) +
    scale_fill_manual(values = P$modelos) + guides(fill = "none") +
    scale_x_continuous(expand = expansion(c(0, 0.14))) + labs(x = nombre_med(med), y = NULL) + tema() +
    theme(panel.grid.major.y = element_blank(), legend.position = "none")
}

# Árbol de rpart dibujado con ggplot: el hijo izquierdo cumple la condición
v2_arbol <- function(a) {
  nodo <- as.integer(rownames(a$frame))
  hoja <- a$frame$var == "<leaf>"
  x <- setNames(rep(NA_real_, length(nodo)), nodo)
  orden <- nodo[hoja]                             # rpart guarda los nodos en preorden
  x[as.character(orden)] <- seq_along(orden)
  for (n in sort(nodo[!hoja], decreasing = TRUE))
    x[as.character(n)] <- mean(x[as.character(c(2 * n, 2 * n + 1))])
  z <- data.frame(n = nodo, x = as.numeric(x), y = -floor(log2(nodo)), hoja,
                  et = ifelse(hoja, sprintf("<b>%.3f</b><br>n = %d", a$frame$yval, a$frame$n), ""))
  cond <- labels(a)[match(2 * nodo, nodo)]
  z$et[!hoja] <- paste0("<b>", gsub(">= *", " ≥ ", gsub("< *", " &lt; ", cond[!hoja])), "</b>")
  r <- z[z$n > 1, ]
  pa <- match(r$n %/% 2, z$n)
  r$xp <- z$x[pa]; r$yp <- z$y[pa]
  ggplot(z) +
    geom_segment(data = r, aes(x = xp, xend = x, y = yp, yend = yp), color = P$tenue, linewidth = 0.4) +
    geom_segment(data = r, aes(x = x, xend = x, y = yp, yend = y), color = P$tenue, linewidth = 0.4) +
    geom_point(aes(x, y, shape = hoja), color = P$modelos[["Árbol"]], size = 3.5) +
    geom_text(aes(x, y - ifelse(hoja, 0.24, 0.13), label = et), color = P$texto, size = 3.7) +
    scale_shape_manual(values = c(16, 15)) + scale_y_continuous(limits = c(min(z$y) - 0.4, 0.3)) +
    scale_x_continuous(expand = expansion(0.12)) + tema() +
    theme(axis.text = element_blank(), axis.title = element_blank(), panel.grid.major.y = element_blank(),
          legend.position = "none")
}

# ---- Tablas ----------------------------------------------------------------------
ROTULOS <- c(modelo = "Modelo", RECM_log = "RECM (log)", MAE_log = "MAE (log)", RECM_nivel = "RECM (µg/m³)",
             MAE_nivel = "MAE (µg/m³)", MAPE = "MAPE (%)", p_valor = "p-valor", Error_est = "Error estándar",
             Efecto_pct = "Efecto (%)", t_búsqueda_s = "Búsqueda (s)", t_modelo_s = "Ajuste final (s)",
             RECM_log_validación = "RECM (log) validación", RECM_log_prueba = "RECM (log) prueba",
             RECM_entrena = "RECM entren.", RECM_valida = "RECM valid.", parametros = "Parám.", maxdepth = "Prof.", minbucket = "Mín. hoja", capas = "Capas", dropout = "Dropout",
             unidades = "Unid.", epocas = "Épocas", max_p = "p máximo", todos_signif = "Todos significativos",
             regular_ok = "Causal e invertible", raiz_SMA = "Raíz SMA", ADF_tendencia = "ADF con tendencia",
             crítico_5 = "Crítico 5 %", ADF_constante = "ADF con constante", crítico_5c = "Crítico 5 % (const.)",
             KPSS_tend_p = "KPSS tendencia (p)", KPSS_nivel_p = "KPSS nivel (p)", fecha = "Mes",
             media = "Pronóstico", mediana = "Mediana", li80 = "Inf. 80 %", ls80 = "Sup. 80 %",
             li95 = "Inf. 95 %", ls95 = "Sup. 95 %")
RESALTE <- "rgba(37,125,224,.16)"

# fila: valor de la primera columna que se resalta; columna: nombre de la columna que se resalta
tab <- function(x, dig = 3, fila = NULL, columna = NULL) {
  num <- names(x)[sapply(x, function(v) is.double(v) && any(v %% 1 != 0, na.rm = TRUE))]
  pv <- intersect(c("p_valor", "max_p", "LB24", "LB36"), names(x))
  x[pv] <- lapply(x[pv], function(v) ifelse(is.na(v), "", ifelse(v < 1e-4, "< 0.0001", sprintf("%.4f", v))))
  x[] <- lapply(x, function(v) if (is.logical(v)) ifelse(v, "Sí", "No") else v)
  num <- setdiff(num, pv)
  rot <- ifelse(names(x) %in% names(ROTULOS), ROTULOS[names(x)], names(x))
  t <- DT::datatable(
    x, rownames = FALSE, colnames = unname(rot), class = "table table-hover", style = "bootstrap5",
    fillContainer = FALSE, selection = "none",
    options = list(dom = if (nrow(x) > 12) "tp" else "t", pageLength = 12, scrollX = TRUE, ordering = nrow(x) > 7,
                   language = list(paginate = list(previous = "Anterior", `next` = "Siguiente"),
                                   emptyTable = "Sin datos")))
  dos_dec <- intersect(num, c("RECM_nivel", "MAE_nivel", "MAPE", "Efecto_pct", "t_búsqueda_s", "t_modelo_s"))
  if (length(setdiff(num, dos_dec))) t <- DT::formatRound(t, setdiff(num, dos_dec), dig)
  if (length(dos_dec)) t <- DT::formatRound(t, dos_dec, 2)
  if (!is.null(fila))
    t <- DT::formatStyle(t, names(x), valueColumns = names(x)[1], fontWeight = DT::styleEqual(fila, "600"),
                         backgroundColor = DT::styleEqual(fila, RESALTE))
  if (!is.null(columna)) t <- DT::formatStyle(t, columna, backgroundColor = RESALTE, fontWeight = "600")
  t
}

# Tabla de ECM o MAE por horizonte con el menor valor de cada columna resaltado
tab_min <- function(t) {
  x <- tab(t, 4)
  for (k in names(t)[-1]) {
    corte <- mean(sort(t[[k]])[1:2])     # entre el menor y el segundo
    x <- DT::formatStyle(x, k, fontWeight = DT::styleInterval(corte, c("700", "400")),
                         backgroundColor = DT::styleInterval(corte, c(RESALTE, "transparent")))
  }
  x
}
salida_tab <- function(id) DT::DTOutput(id, fill = FALSE)

# ---- Piezas de la interfaz --------------------------------------------------------
nota <- function(...) div(class = "nota", bs_icon("info-circle"), div(...))
tarjeta <- function(titulo, ..., nota_ = NULL)
  card(card_header(titulo), card_body(..., if (!is.null(nota_)) nota(nota_), fillable = FALSE), full_screen = TRUE)
grafico <- function(id, alto = 340) plotlyOutput(id, height = alto)
cifra <- function(titulo, valor, detalle, icono)
  value_box(titulo, valor, p(detalle), showcase = bs_icon(icono), showcase_layout = "left center")
dos <- function(..., anchos = c(6, 6)) layout_columns(..., col_widths = breakpoints(sm = 12, xl = anchos), gap = "1.25rem")
cifras <- function(...) layout_column_wrap(..., width = "230px", fill = FALSE, gap = "1.25rem")
pestana <- function(titulo, icono, barra, ...)
  nav_panel(titulo, icon = bs_icon(icono), layout_sidebar(sidebar = barra, fillable = FALSE, ...))
hallazgo <- function(icono, ...) div(class = "hallazgo", bs_icon(icono), div(...))

mejor_pru <- g_pru$modelo[1]
media_anual <- tapply(d$pm10, format(d$fecha, "%Y"), mean)
ajuste_ele <- res$modelos_s[[ELEGIDO]]$m

# ---- Interfaz -----------------------------------------------------------------------
ui <- page_navbar(
  id = "nav", title = span(bs_icon("wind"), "PM10 de Bogotá"), window_title = "PM10 mensual de Bogotá",
  fillable = FALSE, lang = "es", padding = 0,
  theme = bs_theme(version = 5, primary = "#257de0", secondary = "#64707f",
                   base_font = font_google("Inter", wght = c(400, 500, 600, 700), local = FALSE),
                   "min-contrast-ratio" = 3, "border-radius" = "0.6rem", "font-size-base" = "0.95rem"),
  header = tags$head(tags$link(rel = "stylesheet", href = "estilo.css")),

  nav_panel("Resumen", icon = bs_icon("house"), div(class = "portada",
    h1("PM10 mensual de Bogotá, 2007-2024"),
    p(class = "entrada", "Promedio de 9 estaciones de la RMCAB. Se comparan un árbol de regresión, dos redes neuronales y ",
      "modelos SARIMA con la misma partición y el mismo horizonte. Carlos Araújo y Julián Mesa, Series de Tiempo, UNAL."),
    cifras(
      cifra("Modelo elegido en validación", "SARIMA (0,1,1)(0,1,1)₁₂", "Con d = 1 y tres intervenciones", "trophy"),
      cifra("RECM en log, prueba", valor(error_de(g_pru, ELEGIDO), "RECM_log"),
            sprintf("%.2f µg/m³ en niveles; MAPE %.1f %%", error_de(g_pru, ELEGIDO, "RECM_nivel"),
                    error_de(g_pru, ELEGIDO, "MAPE")), "bullseye"),
      cifra("Horizonte", paste("1 a", H, "meses"), "Origen rodante, 31 orígenes por conjunto", "arrow-repeat"),
      cifra("Partición", "144 / 36 / 36 meses", "2007-2018, 2019-2021 y 2022-2024", "calendar-range")),
    dos(anchos = c(7, 5),
      tarjeta("Error de todos los modelos en la prueba", grafico("g_res_bar", 400),
              nota_ = "Barras más cortas son mejores. Las variantes del SARIMA comparten color. Todos se estimaron solo con 2007-2018."),
      card(card_header("Hallazgos clave"), card_body(fillable = FALSE,
        hallazgo("trophy", sprintf("El SARIMA elegido supera a las redes en la prueba: %.3f frente a %.3f de la MLP y %.3f de la LSTM.",
                                   error_de(g_pru, ELEGIDO), error_de(g_pru, "MLP"), error_de(g_pru, "LSTM"))),
        hallazgo("exclamation-triangle", sprintf("El menor error de la prueba es de %s (%.3f). La elección no se cambió, porque sería usar la prueba para escoger.",
                                                 mejor_pru, g_pru$RECM_log[1])),
        hallazgo("activity", sprintf("Frente al ingenuo estacional, el modelo elegido baja el RECM de %.3f a %.3f y el MAE de %.3f a %.3f, en log.",
                                     error_de(g_pru, "Ingenuo estacional"), error_de(g_pru, ELEGIDO),
                                     error_de(g_pru, "Ingenuo estacional", "MAE_log"), error_de(g_pru, ELEGIDO, "MAE_log"))),
        hallazgo("arrow-down-right", sprintf("La media anual bajó de %.0f µg/m³ en 2007 a %.0f en 2024 y se aplana desde 2020.",
                                             media_anual[["2007"]], media_anual[["2024"]])),
        hallazgo("stopwatch", sprintf("Buscar el SARIMA tomó %.0f s; la MLP, %.1f min, y la LSTM, %.1f min.",
                                      res$costo$t_búsqueda_s[1], redes$MLP$t_busqueda / 60, redes$LSTM$t_busqueda / 60))))),
    tarjeta("Serie observada y pronóstico de 2025", grafico("g_res_fut", 320),
            nota_ = "Pronóstico del SARIMA elegido con corrección de sesgo. Las bandas son los intervalos del 80 % y del 95 %."))),

  pestana("Descriptivo", "graph-up-arrow",
    sidebar(title = "Controles", width = 270,
      radioButtons("escala", "Escala", c("Original", "Logaritmo")),
      input_switch("tend", "Mostrar tendencia (STL)", TRUE),
      selectInput("dif", "Serie de la ACF y la PACF", c("log(PM10)" = "0", "Diferencia regular" = "1",
                                                      "Diferencia estacional" = "12", "Ambas diferencias" = "ambas")),
      div(class = "ayuda", "La escala cambia la serie y el boxplot. Box-Cox, ACF y PACF usan solo el entrenamiento.")),
    cifras(
      cifra("Periodo", paste(d$mes[1], "a", d$mes[nrow(d)]), "Datos mensuales", "calendar3"),
      cifra("Meses", nrow(d), "Sin faltantes", "check2-circle"),
      cifra("Media de 2007", sprintf("%.1f µg/m³", media_anual[["2007"]]), "Promedio de los 12 meses", "wind"),
      cifra("Media de 2024", sprintf("%.1f µg/m³", media_anual[["2024"]]),
            sprintf("%.0f %% frente a 2007", 100 * (media_anual[["2024"]] / media_anual[["2007"]] - 1)), "arrow-down-right")),
    tarjeta("Serie mensual de PM10", grafico("g_serie", 380),
            nota_ = "La serie baja desde 2007, con una caída más fuerte hacia 2019-2020, y después se aplana. Las líneas verticales separan entrenamiento, validación y prueba."),
    dos(tarjeta("Distribución por mes", grafico("g_caja"),
                nota_ = "Febrero y marzo tienen los valores más altos, y junio y julio los más bajos. Hay un segundo máximo hacia noviembre."),
        tarjeta("Evolución de cada mes (monthplot)", grafico("g_month"),
                nota_ = "Cada tramo es un mes a lo largo de los años y la línea roja es su media. Todos los meses bajan con un perfil parecido.")),
    dos(anchos = c(7, 5),
        tarjeta("ACF y PACF, entrenamiento", grafico("g_acf"), nota_ = textOutput("n_acf")),
        tarjeta("Box-Cox, entrenamiento", grafico("g_bc"),
                nota_ = "La línea roja marca el intervalo del 95 % para λ. El cero queda dentro, así que se usa el logaritmo.")),
    tarjeta("Partición de los datos", salida_tab("t_part"),
            nota_ = "Es la misma para todos los modelos. Un origen es el último mes observado antes de pronosticar.")),

  pestana("Aprendizaje automático", "cpu",
    sidebar(title = "Controles", width = 270,
      selectInput("ml_mod", "Modelo", names(ml)),
      radioButtons("ml_conj", "Conjunto", CONJ),
      sliderInput("ml_h", "Horizonte h (meses)", 1, H, 1, step = 1, ticks = FALSE),
      div(class = "ayuda", "Entrada: 12 rezagos de la diferencia estacional de log(PM10). Salida: h = 1 a 6. ",
          textOutput("ml_est", inline = TRUE),
          " Se entrenó solo con 2007-2018 y la validación escogió la estrategia y los hiperparámetros.")),
    uiOutput("ml_cifras"),
    tarjeta("Pronóstico con origen rodante", grafico("g_ml", 380), nota_ = textOutput("n_ml")),
    tarjeta(textOutput("tit_est", inline = TRUE), grafico("g_est", 340), salida_tab("t_est"), nota_ = textOutput("n_est")),
    tarjeta("Modelos elegidos", salida_tab("t_ml"),
            nota_ = "Se resalta la fila con menor RECM de validación de las tres. Las redes promedian 5 semillas."),
    dos(anchos = c(12, 12), tarjeta("Error por horizonte", salida_tab("t_ml_h"),
                nota_ = "Se resalta el horizonte con menor RECM en log. En validación el error es optimista, porque con ella se eligieron la estrategia y los hiperparámetros."),
        tarjeta("Búsqueda de hiperparámetros", salida_tab("t_busca"),
                nota_ = "Solo la estrategia elegida, ordenada por RECM de validación. La primera fila es la combinación elegida.")),
    tarjeta(if (res$arbol$estrategia == "recursiva") "Árbol de regresión (el mismo en los 6 pasos)" else
              "Árbol de regresión del horizonte elegido", grafico("g_arbol", 400),
            nota_ = "Si se cumple la condición se baja por la izquierda. z_0 es la diferencia estacional del último mes observado y z_11 la de 11 meses antes. Cada hoja muestra la diferencia estacional pronosticada y su número de ventanas.")),

  pestana("SARIMA", "activity",
    sidebar(title = "Controles", width = 270,
      selectInput("s_mod", "Modelo", names(res$modelos_s), ELEGIDO),
      selectInput("s_bus", "Búsqueda de candidatos", names(res$busquedas), "SARIMA d = 1"),
      sliderInput("s_h", "Meses del pronóstico", 1, 12, 12, step = 1, ticks = FALSE),
      div(class = "ayuda", sprintf("Ajustado con %s a %s (n = %d). Pronóstico recursivo con parámetros fijos. ",
                                   mes_txt(1), mes_txt(FIN_ENTRENA), FIN_ENTRENA), "Modelo final: ", strong(ELEGIDO, .noWS = "after"), ".")),
    uiOutput("s_cifras"),
    navset_underline(id = "s_tab",
      nav_panel("Modelo",
        dos(tarjeta("Coeficientes", salida_tab("t_coef"), nota_ = textOutput("n_coef")),
            tarjeta("Raíces inversas", grafico("g_raices", 340),
                    nota_ = "Dentro del círculo, la parte AR es causal y la MA invertible. Las de SMA están en B¹²: sobre el borde indican una estacionalidad casi fija.")),
        tarjeta("Diagnóstico de residuales", salida_tab("t_diag"), nota_ = textOutput("n_diag")),
        tarjeta("Raíz unitaria, entrenamiento", salida_tab("t_raiz"),
                nota_ = "Con tendencia, la ADF rechaza la raíz unitaria en log(PM10) y la KPSS no rechaza la estacionariedad. Eso apunta a d = 0; la validación prefirió d = 1."),
        tarjeta("Candidatos ordenados por AICc", salida_tab("t_cand"),
                nota_ = "Se elige el menor AICc con coeficientes significativos, parte regular causal e invertible y Ljung-Box sin rechazo. Si ninguno pasa Ljung-Box, se omite esa condición. El AICc no se compara entre búsquedas con distinto d o D.")),
      nav_panel("Residuales",
        dos(tarjeta("Residuales en el tiempo", grafico("g_res"),
                    nota_ = "Las líneas punteadas marcan ±3 desviaciones. Los primeros meses son casi cero por la inicialización de las diferencias."),
            tarjeta("ACF y PACF de los residuales", grafico("g_racf"), nota_ = textOutput("n_racf"))),
        tarjeta("CUSUM y CUSUMSQ", grafico("g_cusum"), nota_ = textOutput("n_cusum"))),
      nav_panel("Outliers", uiOutput("s_out")),
      nav_panel("Pronóstico",
        tarjeta(textOutput("tit_fut", inline = TRUE), grafico("g_fut", 400),
                nota_ = "Incluye la corrección de sesgo exp(μ + σ²/2). Las bandas son los intervalos del 80 % y del 95 %, y suponen normalidad."),
        tarjeta("Valores del pronóstico (µg/m³)", salida_tab("t_fut"),
                nota_ = "Los parámetros son los de 2007-2018. Los datos de 2019 a 2024 solo actualizan el estado del modelo.")))),

  pestana("Comparación", "bar-chart-line",
    sidebar(title = "Controles", width = 270,
      radioButtons("c_conj", "Conjunto", CONJ, "Prueba"),
      selectInput("c_med", "Medida", MEDIDAS),
      sliderInput("c_h", "Horizonte del gráfico de pronósticos", 1, H, 1, step = 1, ticks = FALSE),
      div(class = "ayuda", "En las tablas se resalta el modelo con menor error. En los gráficos de líneas, SARIMA es ", strong(ELEGIDO, .noWS = "after"), ".")),
    uiOutput("c_cifras"),
    navset_underline(id = "c_tab",
      nav_panel("Errores",
        dos(tarjeta("Error global, h = 1 a 6", grafico("g_bar", 400), nota_ = textOutput("n_bar")),
            tarjeta("Error por horizonte", grafico("g_hor", 400), nota_ = textOutput("n_hor"))),
        tarjeta("Todas las medidas, h = 1 a 6", salida_tab("t_glob"),
                nota_ = "RECM y MAE en log permiten comparar modelos. Las medidas en niveles y el MAPE incluyen la corrección de sesgo."),
        tarjeta("Medida elegida, por horizonte", salida_tab("t_hor"),
                nota_ = "Las filas van del menor al mayor error promedio en los 6 horizontes.")),
      nav_panel("Pronósticos",
        tarjeta("Observado y pronosticado", grafico("g_comp", 420), nota_ = textOutput("n_comp")),
        tarjeta("Próximos 6 meses según cada modelo (µg/m³)", salida_tab("t_f6"),
                nota_ = "Pronóstico desde diciembre de 2024. Se resalta la columna del SARIMA elegido, el de menor error de prueba entre estos cuatro.")),
      nav_panel("ECM y MAE",
        tarjeta("ECM y MAE contra h, en log", grafico("g_ecm", 480), nota_ = textOutput("n_ecm")),
        tarjeta("ECM por horizonte, en log", salida_tab("t_ecm"),
                nota_ = "Promedio de e²(t,h) sobre los 31 orígenes del rolling. Se resalta el menor valor de cada columna. La raíz del promedio es el RECM en log."),
        tarjeta("MAE por horizonte, en log", salida_tab("t_mae"),
                nota_ = "Promedio de |e(t,h)| sobre los 31 orígenes del rolling. Se resalta el menor valor de cada columna.")),
      nav_panel("Costo computacional",
        tarjeta("Costo y error", salida_tab("t_costo"),
                nota_ = "Se resalta el de menor error de prueba entre los cuatro. Los parámetros de las redes suman 5 semillas y los del árbol son hojas. Los tiempos son de un solo portátil.")))),

  nav_spacer(),
  nav_item(input_dark_mode(id = "modo"))
)

# ---- Servidor -------------------------------------------------------------------------
server <- function(input, output, session) {
  osc <- reactive(identical(input$modo, "dark"))
  # Dibuja con los colores del modo activo. `g` se evalúa después de fijarlos.
  dibujar <- function(g, ..., base = "Real") { modo(osc(), base); vestir(g, ...) }

  # Resumen
  output$g_res_bar <- renderPlotly(dibujar(v2_barras("Prueba", "RECM_log"), texto = TRUE, posicion = "middle right"))
  output$g_res_fut <- renderPlotly(dibujar(graf_futuro(d, res$futuro, as.Date("2007-01-01")), fecha = TRUE,
    nombres = c(NA, NA, "Observado", "Pronóstico"), formato = ".1f", base = "SARIMA"))

  # Descriptivo
  esc <- reactive(input$escala == "Logaritmo")
  output$g_serie <- renderPlotly({
    n_v <- if (input$tend) 2 else 1
    p <- dibujar(graf_serie(d, esc(), input$tend), fecha = TRUE, formato = if (esc()) ".2f" else ".1f")
    # Las últimas trazas son la serie y la tendencia; antes van las líneas verticales
    k <- tail(seq_along(p$x$data), n_v)
    for (j in seq_along(k)) {
      p$x$data[[k[j]]]$name <- c("PM10", "Tendencia")[j]
      p$x$data[[k[j]]]$hovertemplate <- paste0("%{y:", if (esc()) ".2f" else ".1f", "}<extra>", c("PM10", "Tendencia")[j], "</extra>")
    }
    p
  })
  output$g_caja <- renderPlotly(dibujar(v2_caja(d, esc())))
  output$g_month <- renderPlotly(dibujar(v2_monthplot(d), texto = TRUE))
  output$g_acf <- renderPlotly(dibujar(graf_acf(switch(input$dif, "0" = y_ent, "1" = diff(y_ent), "12" = diff(y_ent, 12),
                                                       ambas = diff(diff(y_ent, 12))), "")))
  output$n_acf <- renderText(switch(input$dif,
    "0" = "La ACF sube en 12, 24 y 36 y baja despacio: hay tendencia y estacionalidad anual.",
    "1" = "Sin la tendencia siguen los picos en 12, 24 y 36, que bajan muy poco. Falta la diferencia estacional.",
    "12" = "Queda correlación en los primeros rezagos y un pico negativo en 12, propio de un MA estacional.",
    ambas = "Aparecen picos negativos en 1 y en 12, propios de un MA(1) y un MA estacional."))
  output$g_bc <- renderPlotly(dibujar(graf_boxcox(serie_ts(d$pm10[1:FIN_ENTRENA])), formato = ".1f"))
  output$t_part <- DT::renderDT({
    t <- tabla_particion()
    t$Orígenes <- ifelse(is.na(t$Orígenes), "-", t$Orígenes)
    tab(t)
  })

  # Aprendizaje automático
  m_ml <- reactive(metricas(res$pron[res$pron$modelo == input$ml_mod & res$pron$conjunto == input$ml_conj, ], "h"))
  output$ml_cifras <- renderUI({
    g <- if (input$ml_conj == "Prueba") g_pru else g_val
    k <- match(input$ml_mod, res$tabla_ml$Modelo)
    cifras(
      cifra("Modelo", paste0(input$ml_mod, ", ", nombre_est(ml[[input$ml_mod]])),
            paste("Estrategia", texto_est(ml[[input$ml_mod]]), "con", res$tabla_ml$Hiperparámetros[k]), "sliders"),
      cifra(paste("RECM en log,", tolower(input$ml_conj)), valor(error_de(g, input$ml_mod), "RECM_log"),
            sprintf("Ingenuo estacional: %.3f", error_de(g, "Ingenuo estacional")), "bullseye"),
      cifra("Parámetros", res$tabla_ml$Parámetros[k], "Estimados con 2007-2018", "layers"),
      cifra("Tiempo de búsqueda", sprintf("%.1f s", res$tabla_ml$t_búsqueda_s[k]),
            paste(res$tabla_ml$Combinaciones[k], "combinaciones"), "stopwatch"))
  })
  output$g_ml <- renderPlotly(dibujar(graf_prediccion(res$pron, input$ml_conj, input$ml_h, ELEGIDO, input$ml_mod),
                                      fecha = TRUE, formato = ".1f"))
  output$n_ml <- renderText({
    f <- m_ml()[m_ml()$h == input$ml_h, ]
    sprintf("A h = %d, el RECM es %.3f en log y %.2f µg/m³ en niveles, con un MAPE de %.1f %%.",
            input$ml_h, f$RECM_log, f$RECM_nivel, f$MAPE)
  })
  # Estrategias de pronóstico del modelo seleccionado
  est <- reactive(res$estrategias[res$estrategias$modelo == input$ml_mod, ])
  output$ml_est <- renderText(sprintf("Estrategia %s: %s.", if (input$ml_mod == "Árbol") "del árbol" else paste("de la", input$ml_mod),
                                      texto_est(ml[[input$ml_mod]])))
  output$tit_est <- renderText(paste0("Estrategias de pronóstico en validación: ", input$ml_mod))
  output$g_est <- renderPlotly({
    e <- est()
    modo(osc())
    p <- vestir(graf_estrategias(e) + facet_null(), formato = ".4f", junto = TRUE)
    p
  })
  output$t_est <- DT::renderDT({
    b <- est()[is.na(est()$h), ]
    t <- cbind(tabla_estrategias(est())[-1], MAE_log = b$MAE_log, Modelos = b$modelos, parametros = b$parametros,
               t_búsqueda_s = b$t_busqueda)
    names(t)[names(t) == "Promedio"] <- "RECM 1 a 6"
    tab(t, 4, fila = b$estrategia[b$ganadora])
  })
  output$n_est <- renderText({
    b <- est()[is.na(est()$h), ]
    paste0("Gana la ", b$estrategia[b$ganadora], ", con el menor RECM en log de validación para h = 1 a 6 juntos (",
           sprintf("%.4f", b$RECM_log[b$ganadora]), "). Las columnas h = 1 a 6 son el RECM por horizonte y los parámetros ",
           if (input$ml_mod == "Árbol") "son hojas. El árbol no tiene MIMO porque rpart ajusta una sola salida." else
             "son los de una semilla.")
  })
  output$t_ml <- DT::renderDT(tab(res$tabla_ml, 2, fila = names(which.min(sapply(names(ml), function(m) error_de(g_val, m))))))
  output$t_ml_h <- DT::renderDT(tab(m_ml(), fila = m_ml()$h[which.min(m_ml()$RECM_log)]))
  output$t_busca <- DT::renderDT({
    t <- ml[[input$ml_mod]]$tabla
    tab(t[, names(t) %in% c("RECM_entrena", "RECM_valida", "parametros", "epocas") |
              sapply(t, function(v) length(unique(v)) > 1)], 4)
  })
  output$g_arbol <- renderPlotly({
    # texto = TRUE conserva las etiquetas de los nodos
    p <- dibujar(v2_arbol(res$arbol$modelo[[input$ml_h]]), texto = TRUE)
    p$x$data <- lapply(p$x$data, function(t) { t$hoverinfo <- "skip"; t })
    p
  })

  # SARIMA
  s <- reactive(res$modelos_s[[input$s_mod]])
  diag <- reactive(tabla_diagnostico(s()$m))
  lb24 <- reactive(diag()$p_valor[diag()$Prueba == "Ljung-Box (24)"])
  output$s_cifras <- renderUI({
    o <- ordenes(s()$m)
    ord <- sprintf("(%s)", paste(o$orden, collapse = ","))
    if (any(o$est > 0)) ord <- paste0(ord, sprintf("(%s)₁₂", paste(o$est, collapse = ",")))
    cifras(
      cifra("Orden", ord, input$s_mod, "sliders"),
      cifra("Datos del ajuste", paste("n =", FIN_ENTRENA), paste(mes_txt(1), "a", mes_txt(FIN_ENTRENA)), "calendar-range"),
      cifra("AICc", sprintf("%.1f", s()$m$aicc), "Comparable solo con igual d y D", "layers"),
      cifra("RECM en log", sprintf("%.3f", error_de(g_pru, input$s_mod)),
            sprintf("En prueba. Validación: %.3f", error_de(g_val, input$s_mod)), "bullseye"))
  })
  output$t_coef <- DT::renderDT(tab(tabla_coef(s()$m), 4))
  output$n_coef <- renderText({
    cf <- coef(s()$m)
    paste0("Los códigos AO, LS y TC son intervenciones; el número es la observación. ",
           if ("sma1" %in% names(cf) && cf[["sma1"]] < -0.99)
             "sma1 está en la frontera de invertibilidad, así que su error estándar y su p-valor no son confiables.")
  })
  output$t_diag <- DT::renderDT(tab(diag()))
  output$n_diag <- renderText({
    r <- diag()$Prueba[diag()$Resultado %in% c("Rechaza H0", "Sale de los límites")]
    if (!length(r)) "Ninguna prueba rechaza al 5 % y CUSUM y CUSUMSQ quedan dentro de los límites." else
      paste0("Al 5 % fallan: ", enumerar(r), ". Las demás no muestran problemas.")
  })
  output$g_raices <- renderPlotly({
    p <- dibujar(graf_raices(s()$m), base = input$s_mod)
    # plotly recalcula mal los ejes de coord_equal: se fijan rango y proporción
    eje <- list(range = c(-1.15, 1.15), autorange = FALSE, tickmode = "array", tickvals = c(-1, -0.5, 0, 0.5, 1),
                ticktext = c("-1", "-0.5", "0", "0.5", "1"), constrain = "domain", scaleratio = NULL, scaleanchor = NULL)
    p$x$layout$xaxis <- modifyList(p$x$layout$xaxis, eje)
    p$x$layout$yaxis <- modifyList(p$x$layout$yaxis, eje)
    p$x$layout$yaxis$scaleanchor <- "x"
    p
  })
  output$t_raiz <- DT::renderDT(tab(res$raiz_u, 2))
  output$t_cand <- DT::renderDT({
    b <- res$busquedas[[input$s_bus]]
    ok <- b[b$todos_signif & b$regular_ok, ]
    lb <- ok[ok$LB24 > 0.05 & ok$LB36 > 0.05, ]
    tab(b, 2, fila = if (nrow(lb)) lb$Modelo[1] else ok$Modelo[1])
  })
  output$g_res <- renderPlotly(dibujar(graf_residuales(s()$m), fecha = TRUE, formato = ".3f", junto = FALSE, base = input$s_mod))
  output$g_racf <- renderPlotly(dibujar(graf_acf(residuals(s()$m), "", 36), base = input$s_mod))
  output$n_racf <- renderText(paste0("Ljung-Box con 24 rezagos: ", texto_p(lb24()), ". ",
    if (lb24() > 0.05) "No se detecta autocorrelación al 5 %." else "Queda autocorrelación: el modelo no recoge toda la dinámica."))
  output$g_cusum <- renderPlotly(dibujar(graf_cusum(s()$m), fecha = TRUE, junto = FALSE, base = input$s_mod))
  output$n_cusum <- renderText({
    r <- diag()$Resultado[match(c("CUSUM", "CUSUMSQ"), diag()$Prueba)]
    if (all(r == "Dentro de los límites")) "Las dos curvas quedan dentro de los límites: no hay señales de cambio en la media ni en la varianza." else
      sprintf("CUSUM: %s. CUSUMSQ: %s.", tolower(r[1]), tolower(r[2]))
  })
  output$s_out <- renderUI(if (is.null(s()$out)) {
    tarjeta("Sin intervenciones", p(paste0("El modelo ", input$s_mod, " no incluye outliers. ",
      "Elige una variante «+ outliers» en la barra lateral para verlos.")))
  } else tagList(
    tarjeta("Intervenciones en el entrenamiento", grafico("g_out", 380),
            nota_ = "Los puntos son los outliers finales y la línea gris es la serie sin su efecto. TC es un cambio transitorio y AO un mes aislado."),
    dos(tarjeta("Outliers finales", salida_tab("t_out"),
                nota_ = "El efecto en % es exp(coeficiente) − 1: lo que se apartó el mes del nivel esperado."),
        tarjeta("Iteraciones", salida_tab("t_iter"),
                nota_ = "En cada vuelta se detecta, se reajusta y se retiran las intervenciones con p > 0.05, hasta que no aparezcan nuevas."))))
  output$g_out <- renderPlotly({
    req(s()$out)
    dibujar(graf_intervenciones(y_ent, s()$out), fecha = TRUE, base = input$s_mod, junto = FALSE, posicion = "top center")
  })
  output$t_out <- DT::renderDT({ req(s()$out); tab(tabla_outliers(s()$out), 4) })
  output$t_iter <- DT::renderDT({ req(s()$out); tab(s()$out$historia, 2) })
  fut <- reactive(pronosticar(s()$m, y, FIN_PRUEBA, input$s_h, s()$out))
  output$tit_fut <- renderText(sprintf("Pronóstico de %s a %d %s", input$s_mod, input$s_h, if (input$s_h == 1) "mes" else "meses"))
  output$g_fut <- renderPlotly(dibujar(graf_futuro(d, fut()), fecha = TRUE, formato = ".1f", base = input$s_mod,
                                       nombres = c(NA, NA, "Observado", "Pronóstico")))
  output$t_fut <- DT::renderDT(tab(transform(
    fut()[, c("fecha", "h", "media", "mediana", "li80", "ls80", "li95", "ls95")], fecha = format(fecha, "%Y-%m")), 2))

  # Comparación
  glob <- reactive(if (input$c_conj == "Prueba") g_pru else g_val)
  mejor <- reactive(glob()$modelo[which.min(glob()[[input$c_med]])])
  por_h <- reactive(tabla_horizonte(res$pron, input$c_conj, input$c_med))
  output$c_cifras <- renderUI({
    v <- function(m) valor(error_de(glob(), m, input$c_med), input$c_med)
    ml_m <- names(ml)[which.min(sapply(names(ml), function(m) error_de(glob(), m, input$c_med)))]
    cifras(
      cifra("Menor error", mejor(), paste0(nombre_med(input$c_med), ": ", v(mejor())), "trophy"),
      cifra("SARIMA elegido", v(ELEGIDO), ELEGIDO, "bullseye"),
      cifra("Mejor de aprendizaje automático", v(ml_m), ml_m, "cpu"),
      cifra("Ingenuo estacional", v("Ingenuo estacional"), "Referencia: mismo mes del año anterior", "arrow-repeat"))
  })
  output$g_bar <- renderPlotly(dibujar(v2_barras(input$c_conj, input$c_med), texto = TRUE, posicion = "middle right"))
  output$n_bar <- renderText({
    r <- rank(glob()[[input$c_med]])[glob()$modelo == ELEGIDO]
    sprintf("El menor error es de %s. El SARIMA elegido ocupa el puesto %d de %d.", mejor(), as.integer(r), nrow(glob()))
  })
  output$g_hor <- renderPlotly({
    g <- input$c_med
    dibujar(graf_horizonte(res$pron, input$c_conj, ELEGIDO, g) + labs(y = nombre_med(g)),
            formato = if (grepl("log", g)) ".3f" else ".2f", junto = TRUE, arriba = 75)
  })
  output$n_hor <- renderText({
    t <- por_h()[por_h()$Modelo %in% c(ELEGIDO, names(ml), "Ingenuo estacional", "Persistencia"), ]
    m <- sapply(paste0("h=", 1:H), function(h) t$Modelo[which.min(t[[h]])])
    if (length(unique(m)) == 1) sprintf("Entre los modelos del gráfico, %s tiene el menor error en los 6 horizontes.", m[1]) else
      sprintf("Entre los modelos del gráfico, el menor error a h = 1 es de %s y a h = 6 es de %s.", m[1], m[H])
  })
  output$t_glob <- DT::renderDT(tab(glob(), fila = mejor()))
  output$t_hor <- DT::renderDT(tab(por_h(), if (grepl("log", input$c_med)) 3 else 2, fila = por_h()$Modelo[1]))
  output$g_comp <- renderPlotly(dibujar(graf_prediccion(res$pron, input$c_conj, input$c_h, ELEGIDO), fecha = TRUE, formato = ".1f"))
  output$n_comp <- renderText({
    p <- res$pron[res$pron$conjunto == input$c_conj & res$pron$h == input$c_h & res$pron$modelo %in% c(ELEGIDO, names(ml)), ]
    m <- metricas(p)
    e <- p[p$modelo == ELEGIDO, ]
    k <- which.max(abs(e$real - e$pred))
    sprintf("A h = %d, el menor RECM en log entre estos cuatro es de %s (%.3f). El mayor error del SARIMA elegido es en %s: %.1f observado y %.1f pronosticado.",
            input$c_h, m$modelo[which.min(m$RECM_log)], min(m$RECM_log), format(e$fecha[k], "%Y-%m"), e$real[k], e$pred[k])
  })
  t_em <- reactive(list(ECM = tabla_ecm_mae(res$pron, input$c_conj, "ECM"), MAE = tabla_ecm_mae(res$pron, input$c_conj, "MAE")))
  output$t_ecm <- DT::renderDT(tab_min(t_em()$ECM))
  output$t_mae <- DT::renderDT(tab_min(t_em()$MAE))
  output$g_ecm <- renderPlotly({
    modo(osc())      # los colores dependen del modo, así que se fijan antes de armar el gráfico
    vestir(graf_ecm_mae(res$pron, input$c_conj, setNames(P$modelos[familia(MODELOS)], MODELOS)),
           formato = ".4f", arriba = 100) |>
      plotly::layout(legend = list(xanchor = "left"))
  })
  output$n_ecm <- renderText({
    f <- function(t) sprintf("%s (%.4f; SARIMA elegido: %.4f)", t$Modelo[1], t$Promedio[1], t$Promedio[t$Modelo == ELEGIDO])
    sprintf("Menor promedio de h = 1 a 6. ECM: %s. MAE: %s. Las variantes del SARIMA comparten color y cambian de trazo.",
            f(t_em()$ECM), f(t_em()$MAE))
  })
  output$t_costo <- DT::renderDT(tab(res$costo, fila = res$costo$Modelo[which.min(res$costo$RECM_log_prueba)]))
  output$t_f6 <- DT::renderDT(tab(res$futuro6, 2, columna = "SARIMA"))

  # Un texto vacío mide cero y Shiny lo toma por oculto: sin esto algunas notas no se calculan
  for (n in c("n_acf", "n_ml", "ml_est", "tit_est", "n_est", "n_coef", "n_diag", "n_racf", "n_cusum", "tit_fut", "n_bar", "n_hor", "n_comp", "n_ecm"))
    outputOptions(output, n, suspendWhenHidden = FALSE)
}

shinyApp(ui, server)
