"""Datos, pruebas y modelos ARMA/ARIMA/SARIMA para el PM10 de Bogotá.

Traducción a Python de las funciones auxiliares de ARIMA/ISE_ARMA_ARIMA_SARIMA.Rmd
(entrega 3). Se conservan los nombres: resumen_modelo, elegir_modelo, depurar,
diagnostico_residuales, cusum_cusumsq, rezagos_significativos...

Equivalencias R -> Python
  forecast::Arima(method="CSS-ML") -> statsmodels SARIMAX sobre la serie ya diferenciada
      (máxima verosimilitud exacta). La media/deriva y las variables xreg entran como
      regresores, igual que en R (regresión con errores ARMA).
  forecast::Arima(method="CSS")    -> minimos_css(): suma de cuadrados condicional con
      scipy. Solo se usa en la serie horaria (126 240 datos de entrenamiento), donde la
      máxima verosimilitud exacta de 36 candidatos es inviable; con n tan grande ambos
      estimadores coinciden (se comprueba en el cuaderno horario).
  fixed = c(NA, 0, ...)            -> listas de rezagos libres (los que no están valen 0).
  urca::ur.df / tseries::kpss.test -> statsmodels adfuller / kpss.
  forecast::ndiffs / nsdiffs       -> pmdarima ndiffs / nsdiffs.
  forecast::dm.test                -> diebold_mariano() (misma corrección y Bartlett).
"""
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, signal, stats
from statsmodels.tsa.arima_process import arma_acf, arma_pacf
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf
from statsmodels.tsa.statespace.sarimax import SARIMAX

RAIZ = Path(__file__).resolve().parent
CARPETA_DATOS = RAIZ.parent / "Series_de_tiempo_Proyecto_Final"
RESULTADOS = RAIZ / "resultados"

# s: periodo estacional (se verifica con la ACF en cada cuaderno).
# H: horizonte de evaluación = medio ciclo, la misma regla de las entregas 2 y 3
#    (6 meses de 12). Con H = s el ingenuo estacional y la persistencia serían
#    el mismo pronóstico y no habría dos referencias.
CONFIG = {
    "mensual": dict(archivo="bogota_pm10_mensual.csv", col="mes", freq="MS", s=12, H=6,
                    unidad="meses", ciclo="Mes", por_anio=12,
                    etiquetas=["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]),
    "diaria": dict(archivo="bogota_pm10_diaria.csv", col="fecha", freq="D", s=7, H=3,
                   unidad="días", ciclo="Día de la semana", por_anio=365.25,
                   etiquetas=["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]),
    "horaria": dict(archivo="bogota_pm10_horaria.csv", col="fecha_hora", freq="h", s=24, H=12,
                    unidad="horas", ciclo="Hora", por_anio=8766,
                    etiquetas=[f"{h:02d}" for h in range(24)]),
}


# ------------------------------------------------------------------ datos
def cargar(frecuencia, verboso=True):
    """Lee el CSV, verifica que no falten fechas e imputa por interpolación lineal."""
    c = CONFIG[frecuencia]
    df = pd.read_csv(CARPETA_DATOS / c["archivo"], parse_dates=[c["col"]]).set_index(c["col"])
    completo = pd.date_range(df.index[0], df.index[-1], freq=c["freq"])
    assert df.index.equals(completo), "Hay fechas faltantes o repetidas"
    y = df["pm10"].astype(float)
    y.index = completo
    faltan = y.isna()
    if verboso:
        print(f"Observaciones: {len(y)} | de {y.index[0]} a {y.index[-1]} | faltantes: {faltan.sum()}")
        if faltan.any():
            bloque = (faltan != faltan.shift()).cumsum()[faltan]
            print(pd.DataFrame({"inicio": bloque.index, "b": bloque.values}).groupby("b")["inicio"]
                  .agg(["first", "size"]).rename(columns={"first": "inicio", "size": "datos seguidos"}).to_string(index=False))
            print("Imputación: interpolación lineal entre el último dato antes y el primero después del hueco.")
    return y.interpolate(method="linear")


def posicion_ciclo(fechas, frecuencia):
    """Posición dentro del ciclo estacional, desde 0: mes, día de la semana u hora."""
    f = pd.DatetimeIndex(fechas)
    return np.asarray({"mensual": f.month - 1, "diaria": f.dayofweek, "horaria": f.hour}[frecuencia])


# ------------------------------------------------------------------ Box-Cox
def verosimilitud_boxcox(y, posicion, grado, lambdas=np.arange(-2, 3.001, 0.01)):
    """Perfil de Box-Cox con tendencia polinómica + dummies estacionales (MASS::boxcox)."""
    t = np.linspace(-1, 1, len(y))
    X = np.column_stack([np.polynomial.legendre.legvander(t, grado),
                         (posicion[:, None] == np.unique(posicion)[1:]).astype(float)])
    Q, _ = np.linalg.qr(X)
    ly = np.log(y / np.exp(np.mean(np.log(y))))
    ll = []
    for lam in lambdas:
        z = ly if abs(lam) < 1e-9 else np.expm1(lam * ly) / lam     # y escalada por su media geométrica
        r = z - Q @ (Q.T @ z)
        ll.append(-len(y) / 2 * np.log(r @ r))
    ll = np.array(ll)
    ic = lambdas[ll > ll.max() - stats.chi2.ppf(0.95, 1) / 2]
    return lambdas[ll.argmax()], ic.min(), ic.max()


def lambda_guerrero(y, s):
    """Lambda de Guerrero: minimiza el CV de de_i / media_i^(1-lambda) en bloques de s datos."""
    b = np.asarray(y)[len(y) % s:].reshape(-1, s)
    m, d = b.mean(1), b.std(1, ddof=1)
    cv = lambda lam: np.std(d / m ** (1 - lam), ddof=1) / np.mean(d / m ** (1 - lam))
    return optimize.minimize_scalar(cv, bounds=(-1, 3), method="bounded").x


def boxcox(y, lam):
    return np.log(y) if lam == 0 else (np.asarray(y) ** lam - 1) / lam


# ------------------------------------------------------------------ pruebas de raíz unitaria
def prueba_adf(x, s, tendencia=False):
    """ADF con rezagos por BIC, máximo dos ciclos (24 en la entrega 3 = 2 x 12). H0: raíz unitaria."""
    est, p, rez, _, crit, _ = adfuller(x, maxlag=2 * s, regression="ct" if tendencia else "c", autolag="BIC")
    print(f"ADF ({'deriva y tendencia' if tendencia else 'deriva'}): tau = {est:.3f} | crítico 5% = {crit['5%']:.3f} | "
          f"p = {p:.4f} | rezagos (BIC) = {rez} -> {'se rechaza' if est < crit['5%'] else 'NO se rechaza'} la raíz unitaria")
    return est < crit["5%"]


def prueba_kpss(x, tendencia=False):
    """KPSS con los rezagos de tseries::kpss.test, trunc(4 (n/100)^0.25). H0: estacionaria."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est, p, rez, crit = kpss(x, regression="ct" if tendencia else "c", nlags=int(4 * (len(x) / 100) ** 0.25))
    print(f"KPSS ({'tendencia' if tendencia else 'nivel'}): {est:.3f} | crítico 5% = {crit['5%']:.3f} | rezagos = {rez} | "
          f"p {'<=' if p <= .01 else '>=' if p >= .1 else '='} {p:.3f} -> "
          f"{'se rechaza' if est > crit['5%'] else 'NO se rechaza'} estacionariedad")
    return est <= crit["5%"]


def fuerza_estacional(x, s):
    """Prueba 'seas' de forecast::nsdiffs: D = 1 si la fuerza estacional de STL supera 0.64."""
    from statsmodels.tsa.seasonal import STL
    r = STL(np.asarray(x), period=s).fit()
    return max(0, 1 - np.var(r.resid) / np.var(r.resid + r.seasonal))


def rezagos_significativos(x, lag_max, tipo="acf"):
    """Rezagos cuya ACF/PACF sale de la banda ±1.96/sqrt(n)."""
    v = (acf(x, nlags=lag_max, fft=True) if tipo == "acf" else pacf(x, nlags=lag_max, method="ywm"))[1:]
    banda = 1.96 / np.sqrt(len(x))
    k = np.flatnonzero(np.abs(v) > banda)
    return pd.Series(v[k].round(3), index=k + 1, name=tipo.upper())


def graficar_acf_pacf(x, lag_max, titulo, s=None):
    """ACF y PACF muestrales con la banda; en rojo los múltiplos del periodo s."""
    fig, ejes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    for eje, v, n in zip(ejes, (acf(x, nlags=lag_max, fft=True), pacf(x, nlags=lag_max, method="ywm")), ("ACF", "PACF")):
        k = np.arange(1, lag_max + 1)
        color = np.where(k % s == 0, "#dc3c3d", "#257de0") if s else "#257de0"
        eje.vlines(k, 0, v[1:], color=color, lw=2)
        eje.axhline(0, color="black", lw=.6)
        for b in (-1, 1):
            eje.axhline(b * 1.96 / np.sqrt(len(x)), color="gray", ls="--", lw=1)
        eje.set_title(f"{n} - {titulo}")
    ejes[1].set_xlabel("Rezago" + (f" (rojo: múltiplos de {s})" if s else ""))
    plt.tight_layout(); plt.show()


# ------------------------------------------------------------------ modelo SARIMA
def _polinomio(coefs, rezagos, paso=1):
    """1 + sum coef_k B^(paso k) como arreglo."""
    p = np.zeros(paso * max(rezagos, default=0) + 1)
    p[0] = 1
    for c, k in zip(coefs, rezagos):
        p[paso * k] = c
    return p


def diferenciar(x, d, D, s):
    x = np.asarray(x, float)
    for _ in range(D):
        x = x[s:] - x[:-s]
    for _ in range(d):
        x = x[1:] - x[:-1]
    return x


class Sarima:
    """SARIMA(p,d,q)(P,D,Q)s con deriva/xreg opcionales sobre una serie ya transformada.

    p, q: entero u lista de rezagos libres. Los coeficientes usan la convención de las
    notas: phi(z) = 1 - phi1 z - ..., theta(z) = 1 + theta1 z + ...
    """

    def __init__(self, y, orden, estacional=(0, 0, 0), s=1, media=False, xreg=None, nombres_xreg=(), metodo="ML", inicio=None):
        lista = lambda k: list(range(1, k + 1)) if isinstance(k, int) else list(k)
        self.ar, self.d, self.ma = lista(orden[0]), orden[1], lista(orden[2])
        self.sar, self.D, self.sma = lista(estacional[0]), estacional[1], lista(estacional[2])
        self.s, self.media, self.metodo = s, media, metodo
        self.inicio = inicio                     # opcional: coeficientes de un ajuste anterior, otro punto de partida
        self.y = np.asarray(y, float)
        self.w = diferenciar(self.y, self.d, self.D, s)
        # La media de w es la deriva del modelo en niveles (Def. 7.1)
        cols = [np.ones(len(self.w))] if media else []
        self.nombres = (["media" if self.d + self.D == 0 else "deriva"] if media else [])
        if xreg is not None:
            cols += [diferenciar(c, self.d, self.D, s) for c in np.asarray(xreg, float).T]
            self.nombres += list(nombres_xreg)
        self.X = np.column_stack(cols) if cols else None
        self.n_reg = 0 if self.X is None else self.X.shape[1]
        self.nombres_arma = ([f"ar{k}" for k in self.ar] + [f"ma{k}" for k in self.ma]
                             + [f"sar{k}" for k in self.sar] + [f"sma{k}" for k in self.sma])
        self.nombres = self.nombres + self.nombres_arma
        self.k = len(self.nombres_arma)
        (self._ajustar_ml if metodo == "ML" else self._ajustar_css)()
        self._criterios()

    # --- estimación
    def _sarimax(self, w, X):
        return SARIMAX(w, exog=X, order=(self.ar or 0, 0, self.ma or 0),
                       seasonal_order=(self.sar or 0, 0, self.sma or 0, self.s if (self.sar or self.sma) else 0))

    def _ajustar_ml(self):
        self._ajustar_css()                      # como CSS-ML de R: CSS da los valores iniciales
        inicio = np.append(self.params, self.sigma2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = self._sarimax(self.w, self.X).fit(
                inicio, disp=0, maxiter=200, cov_type="approx")
        # orden de statsmodels: exog, ar, ma, sar, sma, sigma2 (el mismo de self.nombres)
        self.params, self.ee = r.params[:-1], r.bse[:-1]
        self.sigma2, self.loglik, self.resid = r.params[-1], r.llf, np.asarray(r.resid)

    def _residuales_css(self, params, w, X):
        b = params[:self.n_reg]
        u = w - X @ b if self.n_reg else w
        phi, theta = self.polinomios(params)
        return signal.lfilter(phi, theta, u)

    def _ajustar_css(self):
        w, X = self.w, self.X
        esc = w.std()

        def f(par):
            _, theta = self.polinomios(par)
            if len(theta) > 1 and np.abs(np.roots(theta)).max(initial=0) >= 1:   # fuera de la región invertible
                return np.full(len(w), 10.0)
            return self._residuales_css(par, w, X) / esc
        # Dos arranques (AR poco persistente y AR persistente + MA) para no quedar en un óptimo local
        reg = np.linalg.lstsq(X, w, rcond=None)[0] if self.n_reg else []
        ajustes = []
        for ar1, ma1 in ((0.1, 0.1), (0.95, -0.6)):
            x0 = np.concatenate([reg, [ar1] + [0.0] * (len(self.ar) - 1) if self.ar else [],
                                 [ma1] + [0.0] * (len(self.ma) - 1) if self.ma else [],
                                 [0.0] * len(self.sar), [-0.5] * len(self.sma)])
            ajustes.append(optimize.least_squares(f, x0, method="trf", x_scale="jac"))
        if self.inicio is not None:
            ajustes.append(optimize.least_squares(f, self.inicio, method="trf", x_scale="jac"))
        r = min(ajustes, key=lambda a: a.cost)
        self.params, self.resid = r.x, self._residuales_css(r.x, w, X)
        self.sigma2 = np.mean(self.resid ** 2)
        self.ee = np.sqrt(np.diag(np.linalg.pinv(r.jac.T @ r.jac)) * self.sigma2 / esc ** 2)
        self.loglik = -len(w) / 2 * (np.log(2 * np.pi * self.sigma2) + 1)

    def _criterios(self):
        n, m = len(self.w), len(self.params) + 1
        self.aic = -2 * self.loglik + 2 * m
        self.aicc = self.aic + 2 * m * (m + 1) / (n - m - 1)
        self.bic = -2 * self.loglik + m * np.log(n)
        self.p = 2 * stats.norm.sf(np.abs(self.params / self.ee))
        self.coef = dict(zip(self.nombres, self.params))

    # --- polinomios y raíces
    def _partes(self, params):
        c = params[self.n_reg:]
        i = np.cumsum([len(self.ar), len(self.ma), len(self.sar)])
        return np.split(c, i)

    def polinomios(self, params=None):
        ar, ma, sar, sma = self._partes(self.params if params is None else params)
        phi = np.convolve(_polinomio(-ar, self.ar), _polinomio(-sar, self.sar, self.s))
        theta = np.convolve(_polinomio(ma, self.ma), _polinomio(sma, self.sma, self.s))
        return phi, theta

    def raices(self):
        """Raíces de cada polinomio (los estacionales, en la variable z^s)."""
        ar, ma, sar, sma = self._partes(self.params)
        r = {}
        for nom, c, rez in (("phi(z)", -ar, self.ar), ("theta(z)", ma, self.ma),
                            (f"Phi(z^{self.s})", -sar, self.sar), (f"Theta(z^{self.s})", sma, self.sma)):
            if rez:
                r[nom] = np.roots(_polinomio(c, rez)[::-1])
        return r

    def _fuera_del_circulo(self, letra):
        """Raíces de phi/Phi (causal) o theta/Theta (invertible) fuera del círculo unitario.

        Raíces regulares: módulo > 1.001, como en la entrega 3. Raíz estacional: módulo > 1.
        Cambio frente a la entrega 3: en el PM10 la MA estacional da cerca de -1 (estacionalidad
        casi determinística) y con la tolerancia 1.001 se descartarían justo los modelos que
        pasan Ljung-Box. El estimador garantiza |Theta| < 1, así que siguen siendo invertibles.
        """
        return all(np.abs(v).min() > (1.001 if k.endswith("(z)") else 1.0)
                   for k, v in self.raices().items() if k.split("(")[0].lower() == letra)

    # --- tablas
    def coeficientes(self):
        """Equivalente a lmtest::coeftest."""
        return pd.DataFrame({"Estimado": self.params, "Error est.": self.ee,
                             "z": self.params / self.ee, "p": self.p}, index=self.nombres).round(4)

    def resumen(self, nombre, lags):
        arma_p = self.p[self.n_reg:]
        lb = [ljung_box(self.resid, L, self.k) for L in lags]
        return {"Modelo": nombre, "k": self.k, "AIC": self.aic, "AICc": self.aicc, "BIC": self.bic,
                "max_p_coef": arma_p.max(initial=0), "todos_signif": bool((arma_p < 0.05).all()),
                "causal": self._fuera_del_circulo("phi"), "invertible": self._fuera_del_circulo("theta"),
                **({"Theta_s": self.coef[f"sma{self.sma[0]}"]} if self.sma else {}),
                **{f"LB{L}_p": v[1] for L, v in zip(lags, lb)}}

    # --- pronóstico
    def con_datos(self, y):
        """Mismos parámetros sobre otra serie (Arima(x, model = ajuste) en R): residuales un paso."""
        assert not self.n_reg or self.media and self.n_reg == 1, "Con xreg no se usa para pronosticar"
        w = diferenciar(y, self.d, self.D, self.s)
        X = np.ones((len(w), 1)) if self.n_reg else None
        if self.metodo == "ML":
            e = np.asarray(self._sarimax(w, X).filter(np.append(self.params, self.sigma2)).resid)
        else:
            e = self._residuales_css(self.params, w, X)
        return np.concatenate([np.zeros(len(y) - len(w)), e])

    def pronosticar(self, y, origenes, H):
        """Pronóstico a 1..H pasos desde cada origen (posición del último dato conocido).

        Se usa la ecuación en diferencias del modelo (sec. 7.3) con los residuales hasta el
        origen y cero de ahí en adelante, para todos los orígenes a la vez.
        """
        y = np.asarray(y, float)
        origenes = np.atleast_1d(origenes)
        e = self.con_datos(y)
        phi, theta = self.polinomios()
        c = self.params[0] * phi.sum() if self.media else 0.0
        for _ in range(self.d):
            phi = np.convolve(phi, [1, -1])
        for _ in range(self.D):
            phi = np.convolve(phi, _polinomio([-1], [1], self.s))
        P = np.empty((len(origenes), H))
        for h in range(1, H + 1):
            v = np.full(len(origenes), c)
            for k in np.flatnonzero(phi[1:]) + 1:
                v -= phi[k] * (P[:, h - k - 1] if k < h else y[origenes + h - k])
            for k in range(h, len(theta)):
                if theta[k]:
                    v += theta[k] * e[origenes + h - k]
            P[:, h - 1] = v
        return P

    def error_estandar(self, H):
        """Error estándar de predicción: sigma * sqrt(sum psi_j^2)."""
        phi, theta = self.polinomios()
        for _ in range(self.d):
            phi = np.convolve(phi, [1, -1])
        for _ in range(self.D):
            phi = np.convolve(phi, _polinomio([-1], [1], self.s))
        psi = signal.lfilter(theta, phi, np.r_[1, np.zeros(H - 1)])
        return np.sqrt(self.sigma2 * np.cumsum(psi ** 2))

    def ajustados(self):
        return self.y[len(self.y) - len(self.w):] - self.resid

    def ecuacion(self, etiqueta):
        ar, ma, sar, sma = self._partes(self.params)
        pol = lambda c, rez, paso: "(1 " + " ".join(f"{v:+.4f}B^{k * paso}" for v, k in zip(c, rez)) + ")" if rez else ""
        dif = ("(1 - B)" * self.d) + (f"(1 - B^{self.s})" * self.D)
        izq = pol(-ar, self.ar, 1) + pol(-sar, self.sar, self.s)
        mu = f"[{dif}{etiqueta}_t {-self.params[0]:+.6f}]" if self.media else f"{dif}{etiqueta}_t"
        return f"{izq}{mu} = {pol(ma, self.ma, 1)}{pol(sma, self.sma, self.s)} Z_t,  Z_t ~ RB(0, {self.sigma2:.4g})"


def ajustar(y, *a, **k):
    """Como el tryCatch de R: devuelve None si el ajuste falla o un error estándar no es válido."""
    try:
        m = Sarima(y, *a, **k)
    except (np.linalg.LinAlgError, ValueError):
        return None
    return m if np.isfinite(m.ee).all() and (m.ee > 0).all() else None


def depurar(y, orden, estacional=(0, 0, 0), alfa=0.05, **k):
    """Quita (fija en 0) el coeficiente ARMA menos significativo hasta que todos tengan p < alfa."""
    lista = lambda v: list(range(1, v + 1)) if isinstance(v, int) else list(v)
    rez = {"ar": lista(orden[0]), "ma": lista(orden[2]), "sar": lista(estacional[0]), "sma": lista(estacional[2])}
    quitados = []
    while True:
        m = ajustar(y, (rez["ar"], orden[1], rez["ma"]), (rez["sar"], estacional[1], rez["sma"]), **k)
        if m is None or m.k == 0:
            return None, quitados
        p = m.p[m.n_reg:]
        if (p < alfa).all():
            return m, quitados
        peor = m.nombres_arma[p.argmax()]
        tipo, num = peor.rstrip("0123456789"), int(peor.lstrip("arsm"))
        rez[tipo].remove(num)
        quitados.append(peor)


def elegir_modelo(tabla):
    """Regla de la entrega 3: causal, invertible y todo significativo; entre esos, los que pasan
    Ljung-Box en los dos rezagos más largos y, de ellos, el menor AICc. Si ninguno pasa, se avisa."""
    ok = tabla[tabla.todos_signif & tabla.causal & tabla.invertible]
    if ok.empty:
        # No ocurrió en la entrega 3. Una raíz de theta(z) sobre el círculo unitario es la señal de
        # haber diferenciado de más; se avisa y se sigue sin exigir invertibilidad para poder comparar.
        print(">>> NINGÚN candidato con coeficientes significativos es invertible (raíz MA de módulo 1: "
              "sobrediferenciación). Se elige entre los causales.")
        ok = tabla[tabla.todos_signif & tabla.causal]
    lb = [c for c in tabla.columns if c.startswith("LB")][1:]
    pasa = ok[(ok[lb] > 0.05).all(axis=1)]
    if pasa.empty:
        print(">>> NINGÚN candidato con coeficientes significativos pasa Ljung-Box: "
              "se elige el menor AICc, pero queda autocorrelación en los residuales.")
        pasa = ok
    return pasa.loc[pasa.AICc.idxmin(), "Modelo"]


# ------------------------------------------------------------------ diagnóstico
def ljung_box(res, lag, k):
    """Box.test(type = 'Ljung-Box', fitdf = k): devuelve (Q, p)."""
    n, r = len(res), acf(res, nlags=lag, fft=True)[1:]       # con FFT: n es grande en la horaria
    q = n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, lag + 1)))
    return float(q), float(stats.chi2.sf(q, lag - k)) if lag > k else np.nan


def diagnostico_residuales(modelo, titulo, s, fechas):
    """Gráficas, Ljung-Box (1, 2 y 3 ciclos... 12, 24 y 36 en la mensual), Jarque-Bera y atípicos."""
    res = modelo.resid
    f = pd.DatetimeIndex(fechas)[-len(res):]
    fig, ej = plt.subplots(2, 2, figsize=(11, 6.5))
    ej[0, 0].plot(f, res, lw=.6, color="#257de0"); ej[0, 0].set_title(f"Residuales - {titulo}")
    for b in (-3, 3):
        ej[0, 0].axhline(b * res.std(), color="red", ls=":")
    k = np.arange(1, 4 * s + 1)
    for eje, v, n in ((ej[0, 1], acf(res, nlags=4 * s, fft=True), "ACF"), (ej[1, 0], pacf(res, nlags=4 * s, method="ywm"), "PACF")):
        eje.vlines(k, 0, v[1:], color=np.where(k % s == 0, "#dc3c3d", "#257de0"), lw=2)
        for b in (-1, 1):
            eje.axhline(b * 1.96 / np.sqrt(len(res)), color="gray", ls="--")
        eje.set_title(f"{n} residuales (rojo: múltiplos de {s})")
    stats.probplot(res, plot=ej[1, 1]); ej[1, 1].set_title("QQ normal")
    ej[1, 1].set_xlabel("Cuantiles teóricos"); ej[1, 1].set_ylabel("Cuantiles muestrales")
    plt.tight_layout(); plt.show()
    print(f"--- Diagnóstico de residuales: {titulo} ---")
    for L in (s, 2 * s, 3 * s):
        if L > modelo.k:
            q, p = ljung_box(res, L, modelo.k)
            print(f"Ljung-Box lag={L:3d} gl={L - modelo.k:3d} Q={q:12.2f} p={p:.4f}")
    print(f"Ljung-Box residuales^2 (lag {2 * s}): p={ljung_box(res ** 2, 2 * s, modelo.k)[1]:.4f}")
    jb = stats.jarque_bera(res)
    print(f"Jarque-Bera = {jb.statistic:.2f}, p = {jb.pvalue:.4g} | curtosis = {stats.kurtosis(res, fisher=False):.2f}")
    a = acf(res, nlags=3 * s, fft=True)
    print(f"ACF residual en {s}, {2 * s}, {3 * s}: {a[[s, 2 * s, 3 * s]].round(3)} | banda ±{1.96 / np.sqrt(len(res)):.3f}"
          f" | mayor |ACF| en 1..{3 * s}: {np.abs(a[1:]).max():.3f} (rezago {np.abs(a[1:]).argmax() + 1})")
    at = np.flatnonzero(np.abs(res) > 3 * res.std())
    print(f"Residuales a más de 3 desviaciones estándar: {len(at)} de {len(res)} ({100 * len(at) / len(res):.2f} %). Los 5 mayores:")
    at = at[np.argsort(-np.abs(res[at]))][:5]
    print(pd.DataFrame({"fecha": f[at], "residual": res[at].round(3)}).to_string(index=False))


def cusum_cusumsq(res, titulo, replicas=2000):
    """CUSUM (estabilidad de la media) y CUSUMSQ (de la varianza), con cuantil simulado."""
    n = len(res)
    t = np.arange(1, n + 1)
    cum, cumq = np.cumsum(res) / res.std(ddof=1), np.cumsum(res ** 2) / np.sum(res ** 2)
    rng = np.random.default_rng(123)
    nsim = min(n, 2000)                       # sqrt(n) * c0 converge: se simula con n <= 2000 y se reescala
    u = np.cumsum(rng.standard_normal((replicas, nsim)) ** 2, axis=1)
    co = np.quantile(np.abs(u / u[:, -1:] - np.arange(1, nsim + 1) / nsim).max(1), .95) * np.sqrt(nsim / n)
    ls = 0.948 * np.sqrt(n) + 2 * 0.948 * t / np.sqrt(n)
    fig, ej = plt.subplots(1, 2, figsize=(11, 3.6))
    ej[0].plot(t, cum, lw=1); ej[0].plot(t, ls, "r", t, -ls, "r"); ej[0].set_title(f"CUSUM - {titulo}")
    ej[1].plot(t, cumq, lw=1); ej[1].plot(t, t / n + co, "r", t, t / n - co, "r"); ej[1].set_title(f"CUSUMSQ - {titulo}")
    plt.tight_layout(); plt.show()
    print(f"CUSUM fuera de bandas: {bool((np.abs(cum) > ls).any())} | "
          f"CUSUMSQ fuera de bandas: {bool((np.abs(cumq - t / n) > co).any())} (c0 simulado = {co:.4f})")


def graficar_raices(raices, titulo):
    """Raíces en el plano complejo: fuera del círculo unitario = causal / invertible."""
    fig, eje = plt.subplots(figsize=(5, 5))
    eje.add_patch(plt.Circle((0, 0), 1, fill=False, color="gray", lw=2))
    for (n, r), m, c in zip(raices.items(), "os^D", ("#dc3c3d", "#257de0", "#008a17", "#6a4ce2")):
        eje.scatter(r.real, r.imag, marker=m, color=c, label=n, zorder=3)
    lim = max(1.3, 1.1 * max(np.abs(r).max() for r in raices.values()))
    eje.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal", xlabel="Parte real", ylabel="Parte imaginaria", title=titulo)
    eje.axhline(0, color="gray", lw=.5); eje.axvline(0, color="gray", lw=.5); eje.legend()
    plt.show()


# ------------------------------------------------------------------ evaluación
def metricas(real, pred):
    e = np.asarray(real) - np.asarray(pred)
    return {"RMSE": np.sqrt(np.mean(e ** 2)), "MAE": np.mean(np.abs(e)), "MAPE": 100 * np.mean(np.abs(e / real))}


def diebold_mariano(e1, e2, h):
    """forecast::dm.test(power = 2, varestimator = 'bartlett'). H0: igual precisión.
    DM < 0: el primer modelo tiene menor error cuadrático."""
    d = np.asarray(e1) ** 2 - np.asarray(e2) ** 2
    n, c = len(d), d - d.mean()
    g = [c[k:] @ c[:n - k] / n for k in range(h)]
    var = (g[0] + 2 * sum((1 - k / h) * g[k] for k in range(1, h))) / n
    if var <= 0:
        return np.nan, np.nan
    dm = d.mean() / np.sqrt(var) * np.sqrt((n + 1 - 2 * h + h / n * (h - 1)) / n)
    return dm, 2 * stats.t.sf(abs(dm), n - 1)
