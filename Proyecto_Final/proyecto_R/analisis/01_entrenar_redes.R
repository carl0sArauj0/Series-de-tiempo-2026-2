# Busca hiperparámetros y entrena la MLP y la LSTM con torch, con las tres estrategias de pronóstico
# (recursiva, directa y MIMO). Guarda en data/redes.rds la ganadora de cada red y la comparación.
# Solo hace falta volver a correrlo si cambian los datos, la partición o las ventanas.
# Desde proyecto_R:  Rscript analisis/01_entrenar_redes.R
raiz <- if (file.exists("R/datos.R")) "." else ".."
for (f in c("datos.R", "ml.R")) source(file.path(raiz, "R", f), encoding = "UTF-8")
library(torch)
library(parallel)

y <- serie_ts(log(leer_pm10(raiz)$pm10))
y <- hasta(y, FIN_VALIDA)          # la prueba ni siquiera entra a este script

g_mlp <- expand.grid(unidades = c(4, 8, 16, 32), capas = 1:2, dropout = c(0, 0.2),
                     lr = c(0.001, 0.005), wd = 0.001)
g_lstm <- expand.grid(unidades = c(4, 8, 16, 32), dropout = c(0, 0.2),
                      lr = c(0.005, 0.01), wd = 0.001)

# Dos procesos (cada uno ocupa memoria), con un hilo de torch cada uno.
# Las semillas se fijan en cada red: el reparto no cambia el resultado.
cl <- makeCluster(2)
clusterExport(cl, "raiz")
invisible(clusterEvalQ(cl, {
  for (f in c("datos.R", "ml.R")) source(file.path(raiz, "R", f), encoding = "UTF-8")
  torch::torch_set_num_threads(1)
}))
repartir <- function(x, f) parLapplyLB(cl, x, f, chunk.size = 1)
t0 <- proc.time()[[3]]
redes <- list(MLP = buscar_red("mlp", g_mlp, y, aplicar = repartir),
              LSTM = buscar_red("lstm", g_lstm, y, aplicar = repartir))
stopCluster(cl)
cat(sprintf("Tiempo de reloj: %.1f min\n", (proc.time()[[3]] - t0) / 60))

# La predicción en R base debe coincidir con la de torch
set.seed(1); Xp <- matrix(rnorm(5 * VENTANA), 5)
for (r in redes) {
  w <- r$pesos[[1]][[1]]
  red <- crear_red(r$tipo, r$hp, length(SALIDAS[[r$estrategia]][[1]])); red$eval()
  with_no_grad(for (j in seq_along(red$parameters))
    red$parameters[[j]]$copy_(torch_tensor(w[[j]])))
  a <- as_array(red(torch_tensor(Xp, dtype = torch_float()))$detach())
  b <- (if (r$tipo == "mlp") predecir_mlp else predecir_lstm)(w, Xp)
  stopifnot(max(abs(a - b)) < 1e-5)
}
saveRDS(redes, file.path(raiz, "data", "redes.rds"))
for (r in redes) { print(r$comparacion[is.na(r$comparacion$h), ]); print(head(r$tabla)) }
