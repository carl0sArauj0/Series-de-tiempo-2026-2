# Instala lo que falte:  source("paquetes.R")
necesarios <- c("forecast", "tsoutliers", "urca", "uroot", "tseries", "lmtest", "rpart", "ggplot2", "patchwork",
                "rmarkdown", "knitr", "shiny", "bslib", "DT", "plotly", "bsicons")
reentrenar <- "torch"   # solo para analisis/01_entrenar_redes.R; después: torch::install_torch()
faltan <- setdiff(necesarios, rownames(installed.packages()))
if (length(faltan)) install.packages(faltan)
# Las tablas de app_v2 usan style = "bootstrap5": DT 0.34 o posterior
if (packageVersion("DT") < "0.34") install.packages("DT")
