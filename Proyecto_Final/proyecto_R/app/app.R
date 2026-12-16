# App del proyecto. Desde proyecto_R:  shiny::runApp("app")
# No entrena nada: usa las funciones de R/, data/redes.rds y data/resultados.rds (lo genera el Rmd).
library(shiny)
library(bslib)
library(plotly)

raiz <- ".."
for (f in c("datos", "evaluacion", "sarima", "ml", "graficos"))
  source(file.path(raiz, "R", paste0(f, ".R")), encoding = "UTF-8")

d <- leer_pm10(raiz)
y <- serie_ts(log(d$pm10))
y_ent <- hasta(y, FIN_ENTRENA)
res <- readRDS(file.path(raiz, "data", "resultados.rds"))
redes <- readRDS(file.path(raiz, "data", "redes.rds"))
ml <- list(`Árbol` = res$arbol, MLP = redes$MLP, LSTM = redes$LSTM)

CONJ <- c("Validación", "Prueba")
MEDIDAS <- c("RECM en log" = "RECM_log", "MAE en log" = "MAE_log", "RECM en niveles" = "RECM_nivel",
             "MAE en niveles" = "MAE_nivel", "MAPE (%)" = "MAPE")

# Tabla con decimales fijos; los p-valores van con más cifras
tab <- function(x, dig = 3) {
  num <- names(x)[sapply(x, function(v) is.double(v) && any(v %% 1 != 0, na.rm = TRUE))]
  pv <- intersect(c("p_valor", "max_p", "LB24", "LB36"), names(x))
  x[pv] <- lapply(x[pv], function(v) ifelse(is.na(v), "", format.pval(v, digits = 2, eps = 1e-4)))
  DT::datatable(x, rownames = FALSE, options = list(dom = "tp", pageLength = 12, scrollX = TRUE)) |>
    DT::formatRound(setdiff(num, pv), dig)
}
# El título va en la tarjeta o en los controles, para que no choque con la leyenda
interactivo <- function(g) ggplotly(g + ggplot2::ggtitle(NULL)) |>
  layout(hovermode = "x unified", legend = list(orientation = "h", y = 1.15, title = list(text = "")))
# Tabla de ECM o MAE por horizonte con el menor valor de cada columna resaltado
tab_min <- function(t) {
  x <- tab(t, 4)
  for (k in names(t)[-1]) {
    corte <- mean(sort(t[[k]])[1:2])     # entre el menor y el segundo
    x <- DT::formatStyle(x, k, fontWeight = DT::styleInterval(corte, c("bold", "normal")),
                         backgroundColor = DT::styleInterval(corte, c("#cce3fd", "transparent")))
  }
  x
}
tarjeta <- function(titulo, ..., alto = NULL) card(card_header(titulo), ..., full_screen = TRUE, min_height = alto)

ui <- page_navbar(
  title = "PM10 mensual de Bogotá", theme = bs_theme(version = 5, primary = AZUL), fillable = FALSE,

  nav_panel("Descriptivo",
    layout_columns(fill = FALSE,
      value_box("Periodo", paste(d$mes[1], "a", d$mes[nrow(d)])),
      value_box("Meses", paste(nrow(d), "sin faltantes")),
      value_box("Media 2007 y 2024 (µg/m³)",
                paste(round(mean(d$pm10[1:12]), 1), "y", round(mean(d$pm10[205:216]), 1)))),
    layout_columns(fill = FALSE,
      radioButtons("escala", "Escala", c("Original", "Logaritmo"), inline = TRUE),
      checkboxInput("tend", "Mostrar tendencia (STL)", TRUE)),
    tarjeta("Serie (las líneas verticales separan entrenamiento, validación y prueba)", plotlyOutput("g_serie")),
    layout_columns(tarjeta("Boxplot por mes", plotOutput("g_caja")), tarjeta("Monthplot", plotOutput("g_month"))),
    layout_columns(col_widths = c(7, 5),
      tarjeta("ACF y PACF (entrenamiento)",
              selectInput("dif", NULL, c("log(PM10)" = "0", "Diferencia regular" = "1",
                                         "Diferencia estacional" = "12", "Ambas diferencias" = "ambas")),
              plotOutput("g_acf")),
      tarjeta("Box-Cox (entrenamiento)", plotOutput("g_bc"))),
    tarjeta("Partición", tableOutput("t_part"))),

  nav_panel("Aprendizaje automático",
    p("Entrada: 12 rezagos de la diferencia estacional de log(PM10). Salida: h = 1 a 6 (árbol directo, un modelo por h; MLP y LSTM MIMO, un modelo con 6 salidas). ",
      "Los modelos se entrenaron solo con 2007-2018; la validación escogió los hiperparámetros."),
    tarjeta("Modelos elegidos", DT::DTOutput("t_ml")),
    layout_columns(fill = FALSE,
      selectInput("ml_mod", "Modelo", names(ml)), selectInput("ml_conj", "Conjunto", CONJ),
      sliderInput("ml_h", "Horizonte h (meses)", 1, H, 1, step = 1)),
    tarjeta("Pronóstico con origen rodante", plotlyOutput("g_ml")),
    layout_columns(
      tarjeta("Error por horizonte", DT::DTOutput("t_ml_h")),
      tarjeta("Búsqueda de hiperparámetros", DT::DTOutput("t_busca"))),
    tarjeta("Árbol del horizonte elegido", plotOutput("g_arbol", height = 420))),

  nav_panel("SARIMA",
    p(sprintf("Ajustado con %s a %s (n = %d). Pronóstico recursivo con parámetros fijos. Modelo final: %s.",
              mes_txt(1), mes_txt(FIN_ENTRENA), FIN_ENTRENA, res$sarima_final)),
    selectInput("s_mod", "Modelo", names(res$modelos_s), res$sarima_final),
    layout_columns(tarjeta("Coeficientes", DT::DTOutput("t_coef")), tarjeta("Diagnóstico", DT::DTOutput("t_diag"))),
    layout_columns(tarjeta("Residuales", plotOutput("g_res")), tarjeta("ACF y PACF de residuales", plotOutput("g_racf"))),
    layout_columns(tarjeta("CUSUM y CUSUMSQ", plotOutput("g_cusum")), tarjeta("Raíces", plotOutput("g_raices"))),
    uiOutput("s_out"),
    layout_columns(
      tarjeta("Candidatos por AICc", selectInput("s_bus", NULL, names(res$busquedas), "SARIMA d = 1"), DT::DTOutput("t_cand")),
      tarjeta("Raíz unitaria (entrenamiento)", DT::DTOutput("t_raiz"))),
    tarjeta("Pronóstico final", sliderInput("s_h", "Meses", 1, 12, 12, step = 1),
            plotlyOutput("g_fut"), DT::DTOutput("t_fut"))),

  nav_panel("Comparación",
    layout_columns(fill = FALSE,
      selectInput("c_conj", "Conjunto", CONJ, "Prueba"), selectInput("c_med", "Medida", MEDIDAS),
      sliderInput("c_h", "Horizonte del gráfico", 1, H, 1, step = 1)),
    tarjeta("Todos los horizontes (h = 1 a 6)", DT::DTOutput("t_glob")),
    layout_columns(tarjeta("Error global", plotOutput("g_bar")), tarjeta("Error por horizonte", plotlyOutput("g_hor"))),
    tarjeta("Medida elegida, por horizonte", DT::DTOutput("t_hor")),
    tarjeta("Pronósticos", plotlyOutput("g_comp")),
    tarjeta("ECM por horizonte, en log (promedio de e² sobre los 31 orígenes)", DT::DTOutput("t_ecm")),
    tarjeta("MAE por horizonte, en log (promedio de |e| sobre los 31 orígenes)", DT::DTOutput("t_mae")),
    tarjeta("ECM y MAE contra h", plotlyOutput("g_ecm", height = 460)),
    tarjeta("Costo computacional", DT::DTOutput("t_costo")),
    tarjeta("Pronóstico de los próximos 6 meses (µg/m³)", DT::DTOutput("t_f6")))
)

server <- function(input, output, session) {
  esc <- reactive(input$escala == "Logaritmo")
  output$g_serie <- renderPlotly(ggplotly(graf_serie(d, esc(), input$tend)))
  output$g_caja <- renderPlot(graf_caja_mes(d, esc()))
  output$g_month <- renderPlot(graf_monthplot(y))
  output$g_acf <- renderPlot(graf_acf(switch(input$dif, "0" = y_ent, "1" = diff(y_ent), "12" = diff(y_ent, 12),
                                             ambas = diff(diff(y_ent, 12))), "Entrenamiento"))
  output$g_bc <- renderPlot(graf_boxcox(serie_ts(d$pm10[1:FIN_ENTRENA])))
  output$t_part <- renderTable(tabla_particion(), na = "-")

  output$t_ml <- DT::renderDT(tab(res$tabla_ml, 2))
  output$g_ml <- renderPlotly(interactivo(
    graf_prediccion(res$pron, input$ml_conj, input$ml_h, res$sarima_final, input$ml_mod)))
  output$t_ml_h <- DT::renderDT(tab(metricas(
    res$pron[res$pron$modelo == input$ml_mod & res$pron$conjunto == input$ml_conj, ], "h")))
  output$t_busca <- DT::renderDT(tab(ml[[input$ml_mod]]$tabla, 4))
  output$g_arbol <- renderPlot(graf_arbol(res$arbol$modelo[[input$ml_h]], input$ml_h))

  s <- reactive(res$modelos_s[[input$s_mod]])
  output$t_coef <- DT::renderDT(tab(tabla_coef(s()$m), 4))
  output$t_diag <- DT::renderDT(tab(tabla_diagnostico(s()$m)))
  output$g_res <- renderPlot(graf_residuales(s()$m))
  output$g_racf <- renderPlot(graf_acf(residuals(s()$m), "Residuales", 36))
  output$g_cusum <- renderPlot(graf_cusum(s()$m))
  output$g_raices <- renderPlot(graf_raices(s()$m))
  output$s_out <- renderUI(if (!is.null(s()$out)) tagList(
    tarjeta("Intervenciones", plotOutput("g_out")),
    layout_columns(tarjeta("Outliers finales", DT::DTOutput("t_out")),
                   tarjeta("Iteraciones", DT::DTOutput("t_iter")))))
  output$g_out <- renderPlot({ req(s()$out); graf_intervenciones(y_ent, s()$out) })
  output$t_out <- DT::renderDT({ req(s()$out); tab(tabla_outliers(s()$out), 4) })
  output$t_iter <- DT::renderDT({ req(s()$out); tab(s()$out$historia, 2) })
  output$t_cand <- DT::renderDT(tab(res$busquedas[[input$s_bus]]))
  output$t_raiz <- DT::renderDT(tab(res$raiz_u))
  fut <- reactive(pronosticar(s()$m, y, FIN_PRUEBA, input$s_h, s()$out))
  output$g_fut <- renderPlotly(ggplotly(graf_futuro(d, fut()) + ggplot2::labs(
    title = paste0(input$s_mod, ": ", input$s_h, " meses, con corrección de sesgo"))))
  output$t_fut <- DT::renderDT(tab(transform(
    fut()[, c("fecha", "h", "media", "mediana", "li80", "ls80", "li95", "ls95")], fecha = format(fecha, "%Y-%m")), 2))

  output$t_glob <- DT::renderDT(tab(tabla_global(res$pron, input$c_conj)))
  output$g_bar <- renderPlot(graf_barras(res$pron, input$c_conj, input$c_med))
  output$g_hor <- renderPlotly(interactivo(graf_horizonte(res$pron, input$c_conj, res$sarima_final, input$c_med)))
  output$t_hor <- DT::renderDT(tab(tabla_horizonte(res$pron, input$c_conj, input$c_med)))
  output$g_comp <- renderPlotly(interactivo(graf_prediccion(res$pron, input$c_conj, input$c_h, res$sarima_final)))
  output$t_ecm <- DT::renderDT(tab_min(tabla_ecm_mae(res$pron, input$c_conj, "ECM")))
  output$t_mae <- DT::renderDT(tab_min(tabla_ecm_mae(res$pron, input$c_conj, "MAE")))
  output$g_ecm <- renderPlotly(interactivo(graf_ecm_mae(res$pron, input$c_conj)))
  output$t_costo <- DT::renderDT(tab(res$costo))
  output$t_f6 <- DT::renderDT(tab(res$futuro6, 2))
}

shinyApp(ui, server)
