# Aprendizaje supervisado. Los tres modelos comparten entradas y salidas:
#   z[t] = log(PM10[t]) - log(PM10[t-12])          (la diferencia estacional del SARIMA)
#   entrada: z[o-11], ..., z[o]    salida: z[o+1], ..., z[o+6]
#   árbol: directo (un modelo por h)    MLP y LSTM: MIMO (un modelo con 6 salidas)
#   log(PM10)[o+h] = log(PM10)[o+h-12] + z[o+h]    (h <= 6 < 12: siempre hay dato observado)

ventanas <- function(y, oris) {
  v <- as.numeric(y); z <- c(rep(NA, 12), diff(v, 12))
  X <- t(sapply(oris, function(o) z[(o - VENTANA + 1):o]))
  Y <- t(sapply(oris, function(o) z[o + 1:H]))
  B <- t(sapply(oris, function(o) v[o + 1:H - 12]))
  colnames(X) <- paste0("z_", (VENTANA - 1):0)
  list(X = X, Y = Y, base = B, oris = oris)
}

# Orígenes de entrenamiento: la ventana empieza en el dato 13 y la salida termina en 144
ORI_ENTRENA <- (12L + VENTANA):(FIN_ENTRENA - H)

recm <- function(a, b) sqrt(mean((a - b)^2))
escala <- function(y) { z <- ventanas(y, ORI_ENTRENA); c(m = mean(z$X), s = sd(z$X)) }

# ---- Árbol: uno por horizonte, con los mismos hiperparámetros ------------------
ajustar_arbol <- function(tr, hp) lapply(1:H, function(h) rpart::rpart(
  y ~ ., data = data.frame(y = tr$Y[, h], tr$X), method = "anova",
  control = rpart::rpart.control(cp = hp$cp, maxdepth = hp$maxdepth, minbucket = hp$minbucket,
                                 minsplit = 2 * hp$minbucket, xval = 0)))
predecir_arbol <- function(a, X) matrix(sapply(a, predict, newdata = data.frame(X)), nrow(X))
hojas <- function(a) sum(sapply(a, function(t) sum(t$frame$var == "<leaf>")))

buscar_arbol <- function(y) {
  tr <- ventanas(y, ORI_ENTRENA); va <- ventanas(y, origenes("Validación"))
  g <- expand.grid(maxdepth = 1:6, minbucket = c(5, 10, 15), cp = c(0.001, 0.01, 0.03))
  t0 <- proc.time()[[3]]
  for (i in seq_len(nrow(g))) {
    a <- ajustar_arbol(tr, g[i, ])
    g$RECM_entrena[i] <- recm(tr$Y, predecir_arbol(a, tr$X))
    g$RECM_valida[i]  <- recm(va$Y, predecir_arbol(a, va$X))
    g$parametros[i] <- hojas(a)
  }
  busqueda <- proc.time()[[3]] - t0
  g <- g[order(g$RECM_valida, g$parametros), ]
  t0 <- proc.time()[[3]]
  a <- ajustar_arbol(tr, g[1, ])
  list(tipo = "arbol", modelo = a, hp = g[1, ], tabla = g, parametros = hojas(a),
       t_busqueda = busqueda, t_modelo = proc.time()[[3]] - t0)
}

# ---- Redes: predicción en R base con los pesos guardados -----------------------
# Así el Rmd y la app usan las redes sin reentrenarlas y sin necesitar torch.
predecir_mlp <- function(w, X) {
  capas <- length(w) / 2
  for (i in seq_len(capas)) {
    X <- sweep(X %*% t(w[[2 * i - 1]]), 2, w[[2 * i]], "+")
    if (i < capas) X <- pmax(X, 0)
  }
  X
}

predecir_lstm <- function(w, X) {
  u <- nrow(w[[1]]) / 4; n <- nrow(X); h <- c <- matrix(0, n, u)
  s <- function(k) (k - 1) * u + seq_len(u)          # compuertas: entrada, olvido, celda, salida
  for (t in seq_len(ncol(X))) {
    a <- X[, t, drop = FALSE] %*% t(w[[1]]) + h %*% t(w[[2]])
    a <- sweep(a, 2, w[[3]] + w[[4]], "+")
    c <- plogis(a[, s(2), drop = FALSE]) * c + plogis(a[, s(1), drop = FALSE]) * tanh(a[, s(3), drop = FALSE])
    h <- plogis(a[, s(4), drop = FALSE]) * tanh(c)
  }
  sweep(h %*% t(w[[5]]), 2, w[[6]], "+")
}

# Promedio de las redes (una por semilla), en las unidades de z
predecir_red <- function(red, X) {
  f <- if (red$tipo == "mlp") predecir_mlp else predecir_lstm
  Xs <- (X - red$escala[["m"]]) / red$escala[["s"]]
  P <- Reduce(`+`, lapply(red$pesos, function(w) f(w, Xs))) / length(red$pesos)
  P * red$escala[["s"]] + red$escala[["m"]]
}

# ---- Redes: entrenamiento con torch (solo lo usa analisis/01_entrenar_redes.R) --
crear_red <- function(tipo, hp) {
  if (tipo == "mlp") {
    capas <- list(); ent <- VENTANA
    for (i in seq_len(hp$capas)) {
      capas <- c(capas, torch::nn_linear(ent, hp$unidades), torch::nn_relu(),
                 torch::nn_dropout(hp$dropout))
      ent <- hp$unidades
    }
    do.call(torch::nn_sequential, c(capas, torch::nn_linear(ent, H)))
  } else {
    torch::nn_module(
      initialize = function(u, p) {
        self$lstm <- torch::nn_lstm(1, u, batch_first = TRUE)
        self$drop <- torch::nn_dropout(p)
        self$salida <- torch::nn_linear(u, H)
      },
      forward = function(x) {
        s <- self$lstm(x$unsqueeze(3))[[1]]
        self$salida(self$drop(s[, s$size(2), ]))
      })(hp$unidades, hp$dropout)
  }
}

# Los pesos se estiman con el entrenamiento. La validación solo decide en qué época parar.
entrenar_red <- function(tipo, hp, tr, va, esc, semilla, epocas = 400, paciencia = 30, lote = 16) {
  torch::torch_manual_seed(semilla); set.seed(semilla)
  te <- function(a) torch::torch_tensor((a - esc[["m"]]) / esc[["s"]], dtype = torch::torch_float())
  X <- te(tr$X); Y <- te(tr$Y); Xv <- te(va$X); Yv <- te(va$Y)
  red <- crear_red(tipo, hp)
  opt <- torch::optim_adam(red$parameters, lr = hp$lr, weight_decay = hp$wd)
  mejor <- Inf; mejor_ep <- 0; pesos <- NULL
  for (ep in seq_len(epocas)) {
    red$train(); idx <- sample(nrow(tr$X))
    for (b in split(idx, ceiling(seq_along(idx) / lote))) {
      opt$zero_grad()
      perdida <- torch::nnf_mse_loss(red(X[b, , drop = FALSE]), Y[b, , drop = FALSE])
      perdida$backward(); opt$step()
    }
    red$eval()
    v <- torch::with_no_grad(torch::nnf_mse_loss(red(Xv), Yv)$item())
    if (v < mejor) {
      mejor <- v; mejor_ep <- ep
      pesos <- lapply(red$parameters, function(p) torch::as_array(p$detach()$clone()))
    } else if (ep - mejor_ep >= paciencia) break
  }
  list(pesos = unname(pesos), epoca = mejor_ep)
}

buscar_red <- function(tipo, g, y, semillas = 1:5) {
  tr <- ventanas(y, ORI_ENTRENA); va <- ventanas(y, origenes("Validación")); esc <- escala(y)
  redes <- list(); t0 <- proc.time()[[3]]
  for (i in seq_len(nrow(g))) {
    ti <- proc.time()[[3]]
    e <- lapply(semillas, function(s) entrenar_red(tipo, g[i, ], tr, va, esc, s))
    redes[[i]] <- list(tipo = tipo, hp = g[i, ], escala = esc, pesos = lapply(e, `[[`, "pesos"),
                       epocas = sapply(e, `[[`, "epoca"),
                       parametros = sum(lengths(e[[1]]$pesos)))
    redes[[i]]$t_modelo <- proc.time()[[3]] - ti
    g$epocas[i] <- round(mean(redes[[i]]$epocas))
    g$parametros[i] <- redes[[i]]$parametros
    g$RECM_entrena[i] <- recm(tr$Y, predecir_red(redes[[i]], tr$X))
    g$RECM_valida[i]  <- recm(va$Y, predecir_red(redes[[i]], va$X))
    cat(sprintf("%s %d/%d  valida = %.4f  (%.1f s)\n", tipo, i, nrow(g), g$RECM_valida[i],
                redes[[i]]$t_modelo))
  }
  k <- order(g$RECM_valida, g$parametros)
  c(redes[[k[1]]], list(tabla = g[k, ], semillas = semillas, t_busqueda = proc.time()[[3]] - t0))
}

# ---- Pronóstico común -----------------------------------------------------------
predecir_ml <- function(m, X) if (m$tipo == "arbol") predecir_arbol(m$modelo, X) else predecir_red(m, X)

# Desviación por horizonte, de los residuales de entrenamiento: solo para corregir el sesgo
se_ml <- function(m, y) {
  tr <- ventanas(y, ORI_ENTRENA)
  apply(tr$Y - predecir_ml(m, tr$X), 2, function(e) sqrt(mean(e^2)))
}

rodar_ml <- function(nombre, m, y, conjunto) {
  w <- ventanas(y, origenes(conjunto))
  armar_pronosticos(nombre, conjunto, w$oris, w$base + predecir_ml(m, w$X), se_ml(m, y), y)
}

pronosticar_ml <- function(m, y, origen) {
  w <- ventanas(y, origen)
  exp(as.numeric(w$base + predecir_ml(m, w$X)) + se_ml(m, y)^2 / 2)
}
