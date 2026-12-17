# Aprendizaje supervisado. Los tres modelos comparten entradas y salidas:
#   z[t] = log(PM10[t]) - log(PM10[t-12])          (la diferencia estacional del SARIMA)
#   entrada: z[o-11], ..., z[o]    salida: z[o+1], ..., z[o+6]
#   estrategias (notas de clase, sección 3.3); la validación escoge una por modelo:
#     recursiva: un modelo de 1 salida (h = 1) que se reutiliza 6 veces con su propio pronóstico
#     directa:   6 modelos de 1 salida, uno por horizonte
#     mimo:      un modelo con 6 salidas (solo redes: rpart tiene una sola salida)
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

# Salidas (columnas de Y) que aprende cada modelo de una estrategia
SALIDAS <- list(recursiva = list(1L), directa = as.list(1:H), mimo = list(1:H))

# Compara las estrategias con los orígenes de validación y deja la de menor RECM (h = 1 a 6).
# `candidatos`: lista con nombre (estrategia) de modelos que ya tienen sus mejores hiperparámetros.
elegir_estrategia <- function(candidatos, y) {
  va <- ventanas(y, origenes("Validación"))
  comp <- do.call(rbind, lapply(names(candidatos), function(e) {
    m <- candidatos[[e]]
    err <- va$Y - predecir_ml(m, va$X)       # igual al error en log: la base es observada
    data.frame(estrategia = e, h = c(1:H, NA),          # h = NA: los 6 horizontes juntos
               RECM_log = sqrt(c(colMeans(err^2), mean(err^2))),
               MAE_log = c(colMeans(abs(err)), mean(abs(err))),
               modelos = length(SALIDAS[[e]]), parametros = m$parametros,
               t_busqueda = m$t_busqueda, t_modelo = m$t_modelo)
  }))
  total <- comp[is.na(comp$h), ]
  gana <- total$estrategia[which.min(total$RECM_log)]
  comp$ganadora <- comp$estrategia == gana
  c(candidatos[[gana]], list(comparacion = comp))
}

# ---- Árbol: uno por salida, con los mismos hiperparámetros ---------------------
ajustar_arbol <- function(tr, hp, salidas = 1:H) lapply(salidas, function(h) rpart::rpart(
  y ~ ., data = data.frame(y = tr$Y[, h], tr$X), method = "anova",
  control = rpart::rpart.control(cp = hp$cp, maxdepth = hp$maxdepth, minbucket = hp$minbucket,
                                 minsplit = 2 * hp$minbucket, xval = 0)))
predecir_arbol <- function(a, X) matrix(sapply(a, predict, newdata = data.frame(X)), nrow(X))
hojas <- function(a) sum(sapply(a, function(t) sum(t$frame$var == "<leaf>")))

buscar_arbol_est <- function(estrategia, y) {
  tr <- ventanas(y, ORI_ENTRENA); va <- ventanas(y, origenes("Validación"))
  g <- expand.grid(maxdepth = 1:6, minbucket = c(5, 10, 15), cp = c(0.001, 0.01, 0.03))
  ajustar <- function(hp) list(tipo = "arbol", estrategia = estrategia, hp = hp,
                               modelo = ajustar_arbol(tr, hp, unlist(SALIDAS[[estrategia]])))
  t0 <- proc.time()[[3]]
  for (i in seq_len(nrow(g))) {
    m <- ajustar(g[i, ])
    g$RECM_entrena[i] <- recm(tr$Y, predecir_ml(m, tr$X))
    g$RECM_valida[i]  <- recm(va$Y, predecir_ml(m, va$X))
    g$parametros[i] <- hojas(m$modelo)
  }
  busqueda <- proc.time()[[3]] - t0
  g <- g[order(g$RECM_valida, g$parametros), ]
  t0 <- proc.time()[[3]]
  m <- ajustar(g[1, names(g) %in% c("maxdepth", "minbucket", "cp")])
  t_modelo <- proc.time()[[3]] - t0
  c(m, list(tabla = g, parametros = hojas(m$modelo), t_busqueda = busqueda, t_modelo = t_modelo))
}
buscar_arbol <- function(y)
  elegir_estrategia(sapply(c("recursiva", "directa"), buscar_arbol_est, y = y, simplify = FALSE), y)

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

# Promedio de las redes (una por semilla), en las unidades de z.
# red$pesos[[j]][[s]]: pesos del modelo j de la estrategia con la semilla s
predecir_red <- function(red, X) {
  f <- if (red$tipo == "mlp") predecir_mlp else predecir_lstm
  Xs <- (X - red$escala[["m"]]) / red$escala[["s"]]
  P <- do.call(cbind, lapply(red$pesos, function(p) Reduce(`+`, lapply(p, function(w) f(w, Xs))) / length(p)))
  P * red$escala[["s"]] + red$escala[["m"]]
}

# ---- Redes: entrenamiento con torch (solo lo usa analisis/01_entrenar_redes.R) --
crear_red <- function(tipo, hp, n_sal = H) {
  if (tipo == "mlp") {
    capas <- list(); ent <- VENTANA
    for (i in seq_len(hp$capas)) {
      capas <- c(capas, torch::nn_linear(ent, hp$unidades), torch::nn_relu(),
                 torch::nn_dropout(hp$dropout))
      ent <- hp$unidades
    }
    do.call(torch::nn_sequential, c(capas, torch::nn_linear(ent, n_sal)))
  } else {
    torch::nn_module(
      initialize = function(u, p) {
        self$lstm <- torch::nn_lstm(1, u, batch_first = TRUE)
        self$drop <- torch::nn_dropout(p)
        self$salida <- torch::nn_linear(u, n_sal)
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
  red <- crear_red(tipo, hp, ncol(tr$Y))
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

# Una red por salida de la estrategia y por semilla, con los mismos hiperparámetros.
# Cada red para con la pérdida de validación de sus propias salidas.
ajustar_red <- function(tipo, estrategia, hp, y, semillas) {
  tr <- ventanas(y, ORI_ENTRENA); va <- ventanas(y, origenes("Validación")); esc <- escala(y)
  parte <- function(w, k) list(X = w$X, Y = w$Y[, k, drop = FALSE])
  t0 <- proc.time()[[3]]
  e <- lapply(SALIDAS[[estrategia]], function(k)
    lapply(semillas, function(s) entrenar_red(tipo, hp, parte(tr, k), parte(va, k), esc, s)))
  t_modelo <- proc.time()[[3]] - t0
  red <- list(tipo = tipo, estrategia = estrategia, hp = hp, escala = esc,
              pesos = lapply(e, lapply, `[[`, "pesos"), epocas = unlist(lapply(e, sapply, `[[`, "epoca")),
              parametros = sum(sapply(e, function(x) sum(lengths(x[[1]]$pesos)))),     # por semilla
              semillas = semillas, t_modelo = t_modelo)
  red$RECM <- c(entrena = recm(tr$Y, predecir_ml(red, tr$X)), valida = recm(va$Y, predecir_ml(red, va$X)))
  red
}

# Malla completa de cada estrategia. `aplicar` permite repartir las combinaciones entre procesos: cada
# red fija su semilla, así que el resultado no depende del reparto. Los tiempos son la suma de los ajustes.
buscar_red <- function(tipo, g, y, semillas = 1:5, aplicar = lapply) {
  force(tipo); force(y); force(semillas)       # los otros procesos reciben los valores
  casos <- expand.grid(i = seq_len(nrow(g)), estrategia = names(SALIDAS), stringsAsFactors = FALSE)
  redes <- aplicar(seq_len(nrow(casos)), function(k)
    ajustar_red(tipo, casos$estrategia[k], g[casos$i[k], ], y, semillas))
  candidatos <- lapply(split(redes, factor(casos$estrategia, names(SALIDAS))), function(r) {
    g$epocas <- sapply(r, function(m) round(mean(m$epocas)))
    g$parametros <- sapply(r, `[[`, "parametros")
    g$RECM_entrena <- sapply(r, function(m) m$RECM[["entrena"]])
    g$RECM_valida <- sapply(r, function(m) m$RECM[["valida"]])
    k <- order(g$RECM_valida, g$parametros)
    c(r[[k[1]]], list(tabla = g[k, ], t_busqueda = sum(sapply(r, `[[`, "t_modelo"))))
  })
  elegir_estrategia(candidatos, y)
}

# ---- Pronóstico común -----------------------------------------------------------
salida_ml <- function(m, X) if (m$tipo == "arbol") predecir_arbol(m$modelo, X) else predecir_red(m, X)

# Los 6 horizontes. En la recursiva, cada pronóstico entra como el último rezago del paso siguiente.
predecir_ml <- function(m, X) {
  if (m$estrategia != "recursiva") return(salida_ml(m, X))
  P <- matrix(NA_real_, nrow(X), H)
  for (h in 1:H) {
    P[, h] <- salida_ml(m, X)[, 1]
    X[] <- cbind(X[, -1, drop = FALSE], P[, h])       # X[] conserva los nombres z_11, ..., z_0
  }
  P
}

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

# ---- Textos y tablas de la estrategia -------------------------------------------
NOMBRE_EST <- c(recursiva = "recursiva", directa = "directa", mimo = "MIMO")
nombre_est <- function(m) NOMBRE_EST[[m$estrategia]]
texto_est <- function(m) paste0(nombre_est(m), " (", switch(m$estrategia,
  recursiva = "un modelo de 1 salida que se reutiliza 6 veces",
  directa = "6 modelos de 1 salida, uno por h", mimo = "un modelo con 6 salidas"), ")")

# Una fila por modelo, estrategia y h (h = NA: h = 1 a 6 juntos)
comparar_estrategias <- function(ml) {
  t <- do.call(rbind, lapply(names(ml), function(n) cbind(modelo = n, ml[[n]]$comparacion)))
  t$estrategia <- unname(NOMBRE_EST[t$estrategia])
  t
}

# Una medida por horizonte y los 6 juntos, con modelo x estrategia en filas
tabla_estrategias <- function(comp, medida = "RECM_log") {
  base <- comp[is.na(comp$h), ]
  v <- t(sapply(seq_len(nrow(base)), function(i)
    comp[comp$modelo == base$modelo[i] & comp$estrategia == base$estrategia[i], medida]))
  colnames(v) <- c(paste0("h=", 1:H), "Promedio")
  data.frame(Modelo = base$modelo, Estrategia = base$estrategia, v, check.names = FALSE)
}
