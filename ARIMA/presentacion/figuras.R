# Genera las figuras de la guía de exposición.
library(readxl)
library(forecast)
library(tseries)
library(urca)
library(lmtest)

datos <- read_excel("../Bases_de_datos/ISE2005_2026.xlsx")
ISE <- ts(datos$Iset, start = c(2005, 1), frequency = 12)
logISE <- log(ISE)
dlogISE <- diff(logISE)

# 1. Serie original y logaritmo
png("presentacion/01_serie.png", width = 1600, height = 650, res = 150)
par(mfrow = c(1, 2), mar = c(4, 4, 3, 1))
plot(ISE, main = "ISE", ylab = "Índice", col = "steelblue", lwd = 2)
plot(logISE, main = "log(ISE)", ylab = "log(Índice)", col = "darkgreen", lwd = 2)
dev.off()

# 2. ACF y PACF de la serie diferenciada
png("presentacion/02_acf_pacf.png", width = 1600, height = 650, res = 150)
par(mfrow = c(1, 2), mar = c(4, 4, 3, 1))
acf(dlogISE, 48, main = "ACF de diff(log(ISE))")
pacf(dlogISE, 48, main = "PACF de diff(log(ISE))")
dev.off()

# Modelos finales
m_arma <- Arima(dlogISE, order = c(1, 0, 2), include.mean = TRUE,
                fixed = c(NA, 0, NA, NA), method = "CSS-ML")
m_s <- Arima(ISE, order = c(0, 1, 2), seasonal = c(0, 1, 1), lambda = 0,
             method = "CSS-ML")

# 3. Raíces sobre el círculo unitario
plot_raices <- function(raices, titulo, lim = NULL) {
  if (is.null(lim)) lim <- max(1.3, max(Mod(raices)) + 0.2)
  plot(Re(raices), Im(raices), asp = 1, pch = 19, cex = 1.3,
       xlim = c(-lim, lim), ylim = c(-lim, lim),
       xlab = "Parte real", ylab = "Parte imaginaria", main = titulo)
  symbols(0, 0, circles = 1, inches = FALSE, add = TRUE, fg = "red", lwd = 2)
  abline(h = 0, v = 0, lty = 3, col = "gray")
  text(Re(raices), Im(raices), round(Mod(raices), 2), pos = 3, cex = 0.8)
}
cf_a <- coef(m_arma)
raices_a <- c(polyroot(c(1, -cf_a[grepl("^ar", names(cf_a))])),
               polyroot(c(1, cf_a[grepl("^ma", names(cf_a))])))
cf_s <- coef(m_s)
pol <- list(ar = c(1, -cf_s[grepl("^ar", names(cf_s))]),
            ma = c(1, cf_s[grepl("^ma", names(cf_s))]),
            sar = c(1, -cf_s[grepl("^sar", names(cf_s))]),
            sma = c(1, cf_s[grepl("^sma", names(cf_s))]))
raices_s <- unlist(lapply(pol, function(p) if (length(p) > 1) polyroot(p) else NULL))
png("presentacion/03_raices.png", width = 1600, height = 700, res = 150)
par(mfrow = c(1, 2), mar = c(4, 4, 3, 1))
plot_raices(raices_a, "ARMA(1,2), ma1 = 0")
plot_raices(raices_s, "SARIMA(0,1,2)(0,1,1)12")
dev.off()

# 4. Residuales del SARIMA
res <- residuals(m_s)
png("presentacion/04_residuales.png", width = 1800, height = 1200, res = 150)
par(mfrow = c(2, 3), mar = c(4, 4, 3, 1))
plot(res, main = "Residuales", ylab = "Residuo"); abline(h = 0, lty = 2)
acf(res, 24, main = "ACF")
pacf(res, 24, main = "PACF")
qqnorm(res, main = "QQ normal"); qqline(res, col = "red")
N <- length(res); t <- 1:N
cum <- cumsum(res) / sd(res); cumq <- cumsum(res^2) / sum(res^2)
LS <- 0.948 * sqrt(N) + 2 * 0.948 * t / sqrt(N)
LQS <- 0.14422 + t / N; LQI <- -0.14422 + t / N
plot(cum, type = "l", ylim = range(cum, -LS, LS), main = "CUSUM", ylab = "")
lines(LS, type = "S", col = "red"); lines(-LS, type = "S", col = "red")
plot(cumq, type = "l", ylim = range(cumq, LQI, LQS), main = "CUSUMSQ", ylab = "")
lines(LQS, type = "S", col = "red"); lines(LQI, type = "S", col = "red")
dev.off()

# 5. Validación a 6 meses
N <- length(ISE); H <- 6; pos <- floor(N * 0.80) + 1
train <- window(ISE, end = time(ISE)[pos - 1])
origenes <- (pos - 1):(N - H)
ajustes <- list(
  "ARIMA" = Arima(train, order = c(1, 1, 2), include.drift = TRUE, lambda = 0,
                  fixed = c(NA, 0, NA, NA), method = "CSS-ML"),
  "SARIMA" = Arima(train, order = c(0, 1, 2), seasonal = c(0, 1, 1), lambda = 0,
                   method = "CSS-ML")
)
real <- sapply(origenes, function(o) ISE[o + H])
pred <- sapply(ajustes, function(a) sapply(origenes, function(o) {
  x <- window(ISE, end = time(ISE)[o])
  forecast(Arima(x, model = a), h = H)$mean[H]
}))
pred <- cbind(pred, "Ingenuo estacional" = sapply(origenes, function(o) ISE[o + H - 12]))
fechas <- as.Date(zoo::as.yearmon(time(ISE)[origenes + H]))
png("presentacion/05_validacion.png", width = 1600, height = 700, res = 150)
matplot(fechas, cbind(real, pred), type = "l", lty = c(1, 1, 2, 3),
        col = c("black", "blue", "orange", "gray40"), lwd = 2,
        xaxt = "n", xlab = "Mes pronosticado", ylab = "ISE",
        main = "Prueba a 6 meses")
at <- c(min(fechas), seq(as.Date("2023-01-01"), max(fechas), by = "1 year"))
axis.Date(1, fechas, at = at, format = "%Y")
legend("topleft", c("Real", "ARIMA", "SARIMA", "Ingenuo estacional"),
       col = c("black", "blue", "orange", "gray40"), lty = c(1, 1, 2, 3), bty = "n")
dev.off()

# 6. Pronóstico final
png("presentacion/06_pronostico.png", width = 1600, height = 700, res = 150)
plot(forecast(m_s, h = 12, level = c(80, 95)), include = 60,
     main = "Pronóstico SARIMA a 12 meses", ylab = "ISE")
dev.off()

# 7. Comparación con redes
png("presentacion/07_comparacion.png", width = 1600, height = 650, res = 150)
par(mfrow = c(1, 2), mar = c(4, 5, 3, 1))
rmse <- c(3.153, 3.184, 3.438, 6.501, 8.652)
names(rmse) <- c("LSTM", "MLP", "SARIMA", "Árbol", "Persist.")
barplot(rmse, col = c("#c0392b", "#2980b9", "#165D89", "#27ae60", "gray60"),
        las = 2, ylab = "RECM a 6 meses", main = "Error")
tiempos <- c(1044, 491, 2.4, 2.5)
names(tiempos) <- c("LSTM", "MLP", "SARIMA", "Árbol")
barplot(tiempos, log = "y", col = c("#c0392b", "#2980b9", "#165D89", "#27ae60"),
        las = 2, ylab = "segundos (escala log)", main = "Tiempo de búsqueda")
dev.off()

# 8. Pronóstico ARIMA (para contrastar con el SARIMA)
m_arima <- Arima(ISE, order = c(1, 1, 2), include.drift = TRUE, lambda = 0,
                 fixed = c(NA, 0, NA, NA), method = "CSS-ML")
png("presentacion/08_arima_pronostico.png", width = 1600, height = 700, res = 150)
plot(forecast(m_arima, h = 12, level = c(80, 95)), include = 60,
     main = "Pronóstico ARIMA a 12 meses", ylab = "ISE")
dev.off()

# 9. ACF de residuales del ARIMA
png("presentacion/09_acf_res_arima.png", width = 1600, height = 650, res = 150)
acf(residuals(m_arima), 48, main = "ACF de residuales ARIMA")
dev.off()

# 10. Ajuste del SARIMA
png("presentacion/10_ajuste_sarima.png", width = 1600, height = 700, res = 150)
plot(ISE, col = "red", main = "ISE real y ajustado (SARIMA)", ylab = "ISE")
lines(fitted(m_s), col = "blue", lwd = 2)
legend("topleft", c("Real", "Ajustado"), col = c("red", "blue"), lty = 1, bty = "n")
dev.off()

# 11. Residuales del ARMA
res_a <- residuals(m_arma)
png("presentacion/11_residuales_arma.png", width = 1800, height = 1200, res = 150)
par(mfrow = c(2, 3), mar = c(4, 4, 3, 1))
plot(res_a, main = "Residuales ARMA", ylab = "Residuo"); abline(h = 0, lty = 2)
acf(res_a, 36, main = "ACF"); pacf(res_a, 36, main = "PACF")
qqnorm(res_a, main = "QQ normal"); qqline(res_a, col = "red")
N <- length(res_a); t <- 1:N
cum <- cumsum(res_a) / sd(res_a); cumq <- cumsum(res_a^2) / sum(res_a^2)
LS <- 0.948 * sqrt(N) + 2 * 0.948 * t / sqrt(N)
LQS <- 0.14422 + t / N; LQI <- -0.14422 + t / N
plot(cum, type = "l", ylim = range(cum, -LS, LS), main = "CUSUM", ylab = "")
lines(LS, type = "S", col = "red"); lines(-LS, type = "S", col = "red")
plot(cumq, type = "l", ylim = range(cumq, LQI, LQS), main = "CUSUMSQ", ylab = "")
lines(LQS, type = "S", col = "red"); lines(LQI, type = "S", col = "red")
dev.off()

# 12. Raíces del AR(12) que muestran la raíz unitaria estacional
fijos_ar12 <- rep(0, 12); fijos_ar12[c(1, 2, 12)] <- NA
ar12 <- Arima(dlogISE, order = c(12, 0, 0), include.mean = TRUE,
              fixed = c(fijos_ar12, NA), method = "CSS-ML")
raices12 <- polyroot(c(1, -coef(ar12)[1:12]))
png("presentacion/12_raices_ar12.png", width = 1600, height = 700, res = 150)
par(mfrow = c(1, 2), mar = c(4, 4, 3, 1))
plot_raices(raices12, "Raíces del AR(12)")
plot_raices(raices12, "Zoom: módulos 1.006 - 1.027", lim = 1.08)
dev.off()

# 13. Diferencias regular y estacional
d12 <- diff(logISE, 12)
dd12 <- diff(d12)
png("presentacion/13_diferencias.png", width = 1600, height = 650, res = 150)
par(mfrow = c(1, 2), mar = c(4, 4, 3, 1))
plot(d12, main = "(1 - B^12) log(ISE)", ylab = "")
plot(dd12, main = "(1 - B)(1 - B^12) log(ISE)", ylab = "")
dev.off()

# 3b. Raíces del SARIMA por separado (para la Parte 2)
png("presentacion/03b_raices_sarima.png", width = 900, height = 800, res = 150)
par(mar = c(4, 4, 3, 1))
plot_raices(raices_s, "SARIMA(0,1,2)(0,1,1)12")
dev.off()
