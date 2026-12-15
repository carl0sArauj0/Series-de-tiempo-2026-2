# Instala lo que falte:  source("paquetes.R")
necesarios <- c("forecast", "tsoutliers", "urca", "uroot", "tseries", "lmtest", "rpart", "ggplot2", "patchwork",
                "rmarkdown", "knitr", "shiny", "bslib", "DT", "plotly")
reentrenar <- "torch"   # solo para analisis/01_entrenar_redes.R; después: torch::install_torch()
faltan <- setdiff(necesarios, rownames(installed.packages()))
if (length(faltan)) install.packages(faltan)
