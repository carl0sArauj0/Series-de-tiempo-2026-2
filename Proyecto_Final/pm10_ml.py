"""Motor de aprendizaje automático: árbol, MLP y LSTM sobre la serie diferenciada.

Es el motor de Redes_Neuronales/Pronostico_ISE_Redes.ipynb (entrega 2) con tres cambios
de implementación, ninguno de método:
  1. El periodo s, el horizonte H y los rezagos son parámetros (antes 12, 6 y [1, 2, 3, 12]).
  2. Los entrenamientos se reparten entre procesos (joblib): la serie horaria tiene 157 800 datos.
  3. Los entrenamientos idénticos (mismos datos, parámetros y épocas) que piden dos búsquedas
     se corren una sola vez.
"""
import itertools
import os
import random
import time

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.tree import DecisionTreeRegressor

from pm10_arima import CONFIG, posicion_ciclo

SEMILLA = 123
EPOCAS_MAX, PACIENCIA = 60, 5
ESTRATEGIAS = ["recursiva", "directa_h", "directa_multi", "mimo"]
N_PROCESOS = int(os.environ.get("N_PROCESOS", 2))     # subirlo si hay memoria (hasta ~0.7 GB por proceso)
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):  # lo heredan los procesos: cada hilo reserva memoria
    os.environ.setdefault(v, "1")
CACHE = os.environ.get("CACHE_ML")                     # carpeta opcional para reanudar una corrida interrumpida


class Problema:
    """Tabla supervisada y partición temporal.

    Cada fila se identifica con t, la posición del primer dato que se pronostica; el origen es
    t-1. La ventana guarda los s rezagos lag_s..lag_1 con su posición en el ciclo, y lag_k es
    exactamente ΔY_{t-k}, el rezago k de la ACF.
    """

    def __init__(self, y, frecuencia, lags):
        c = CONFIG[frecuencia]
        self.frecuencia, self.s, self.H, self.lags = frecuencia, c["s"], c["H"], list(lags)
        assert max(self.lags) <= self.s
        s, H = self.s, self.H
        self.Y, self.fechas, self.N = y.to_numpy(float), y.index, len(y)
        N = self.N
        dY = np.r_[np.nan, np.diff(self.Y)]
        pos = posicion_ciclo(self.fechas, frecuencia)
        self.t = np.arange(s + 1, N + 1)                       # la última fila (t = N) es la de producción
        atras = self.t[:, None] - np.arange(s, 0, -1)
        self.W = np.stack([dY[atras], pos[atras]], axis=-1)
        dY_ext = np.r_[dY, np.full(H, np.nan)]
        self.Z = dY_ext[self.t[:, None] + np.arange(H)]        # Z_t..Z_{t+H-1}
        self.origen = self.Y[self.t - 1]
        # Partición: prueba = último 20 %; validación simple y secuencial como en la entrega 2
        self.corte_test, corte_val = int(N * .80), int(N * .70)
        f_test = self.fechas[self.corte_test]
        c_cv = [self.fechas.searchsorted(f_test - pd.DateOffset(months=24 * k)) for k in (3, 2, 1)]
        self.esquemas = {"simple": [(corte_val, self.corte_test)],
                         "secuencial": list(zip(c_cv, c_cv[1:] + [self.corte_test]))}
        ini = dY[1:c_cv[0]]
        self.media, self.de = ini.mean(), ini.std(ddof=1)
        self.filas_prueba = self.filas_evaluacion(self.corte_test, N)
        # Verificaciones de alineación
        assert np.allclose(self.W[:, -1, 0], dY[self.t - 1]) and np.allclose(self.W[:, 0, 0], dY[self.t - s])
        assert np.allclose(self.a_niveles(self.Z[self.filas_prueba], self.filas_prueba, "mimo"),
                           self.reales(self.filas_prueba))

    def filas_entrenamiento(self, corte, estrategia):
        """Hueco: la última respuesta de cada fila de entrenamiento es anterior al corte."""
        return np.flatnonzero(self.t + (0 if estrategia == "recursiva" else self.H - 1) < corte)

    def filas_evaluacion(self, inicio, fin):
        return np.flatnonzero((self.t >= inicio) & (self.t + self.H - 1 < fin))

    def respuestas(self, estrategia):
        return {"recursiva": self.Z[:, :1], "directa_h": self.Z.sum(1, keepdims=True)}.get(estrategia, self.Z)

    def a_z(self, x):
        return (np.asarray(x) - self.media) / self.de

    def a_puntos(self, z):
        return np.asarray(z) * self.de + self.media

    def a_niveles(self, pred, filas, estrategia):
        """Suma telescópica: Y_{t+h} = Y_t + suma de los cambios pronosticados."""
        o = self.origen[filas]
        if estrategia == "directa_h":
            P = np.full((len(filas), self.H), np.nan)
            P[:, -1] = o + pred[:, 0]
            return P
        return o[:, None] + np.cumsum(pred, axis=1)

    def reales(self, filas):
        return self.origen[filas, None] + np.cumsum(self.Z[filas], axis=1)

    def persistencia(self, filas):
        return np.repeat(self.origen[filas, None], self.H, axis=1)

    def recm(self, P, filas):
        return float(np.sqrt(np.mean((self.reales(filas)[:, -1] - P[:, -1]) ** 2)))

    # --- entradas de cada modelo
    def entrada_arbol(self, W):
        rez = W[:, [self.s - k for k in self.lags], 0]
        return np.column_stack([rez, (W[:, -1, 1][:, None] == np.arange(1, self.s)).astype(float)])

    def entrada_mlp(self, W):
        X = self.entrada_arbol(W)
        X[:, :len(self.lags)] = self.a_z(X[:, :len(self.lags)])
        return X.astype("float32")

    def entrada_lstm(self, W):
        a = 2 * np.pi * W[:, :, 1] / self.s
        return np.stack([self.a_z(W[:, :, 0]), np.sin(a), np.cos(a)], axis=-1).astype("float32")


# ------------------------------------------------------------------ modelos
def ajustar_arbol(prob, params, X, y, Xv, yv, epocas):
    arbol = DecisionTreeRegressor(**params, random_state=SEMILLA).fit(X, y if y.shape[1] > 1 else y.ravel())
    return (lambda Q: arbol.predict(Q).reshape(len(Q), -1)), None


def crear_red(tipo, forma, capas=(8,), activacion="relu", tasa=1e-3, n_salidas=1):
    import keras
    keras.utils.set_random_seed(SEMILLA)
    red = keras.Sequential([keras.Input(shape=forma)])
    for j, u in enumerate(capas):
        red.add(keras.layers.Dense(u, activation=activacion) if tipo == "MLP"
                else keras.layers.LSTM(u, return_sequences=(j < len(capas) - 1), unroll=True))   # unroll: mismo resultado, más rápido
    red.add(keras.layers.Dense(n_salidas))
    red.compile(optimizer=keras.optimizers.Adam(learning_rate=tasa), loss="mse")
    return red


def _ajustar_red(tipo, prob, params, X, y, Xv, yv, epocas):
    import keras
    p = dict(params)
    lote = p.pop("lote")
    keras.backend.clear_session()
    red = crear_red(tipo, X.shape[1:], **p, n_salidas=y.shape[1])
    if Xv is None:
        red.fit(X, prob.a_z(y), epochs=epocas, batch_size=lote, verbose=0)
        usadas = epocas
    else:
        parada = keras.callbacks.EarlyStopping(monitor="val_loss", patience=PACIENCIA, restore_best_weights=True)
        h = red.fit(X, prob.a_z(y), validation_data=(Xv, prob.a_z(yv)), validation_batch_size=4096,
                    epochs=epocas, batch_size=lote, callbacks=[parada], verbose=0)
        usadas = int(np.argmin(h.history["val_loss"])) + 1
    return (lambda Q: prob.a_puntos(red.predict(Q, batch_size=4096, verbose=0))), usadas


def ajustar_mlp(*a):
    return _ajustar_red("MLP", *a)


def ajustar_lstm(*a):
    return _ajustar_red("LSTM", *a)


MODELOS = {"Árbol": (Problema.entrada_arbol, ajustar_arbol),
           "MLP": (Problema.entrada_mlp, ajustar_mlp),
           "LSTM": (Problema.entrada_lstm, ajustar_lstm)}


def _entrenar(prob, nombre, params, estrategia, grupo, f_tr, f_ev, f_va, epocas):
    """Entrena un modelo y devuelve sus predicciones (cambios) en las filas f_ev."""
    if nombre != "Árbol":
        import tensorflow as tf
        try:                                  # un hilo por proceso: reproducible y sin competir por la CPU
            tf.config.threading.set_intra_op_parallelism_threads(1)
            tf.config.threading.set_inter_op_parallelism_threads(1)
        except RuntimeError:
            pass
    entrada, ajustar = MODELOS[nombre]
    R = prob.respuestas(estrategia)[:, grupo]
    val = (None, None) if f_va is None else (entrada(prob, prob.W[f_va]), R[f_va])
    predecir, usadas = ajustar(prob, params, entrada(prob, prob.W[f_tr]), R[f_tr], *val, epocas)
    W = prob.W[f_ev]
    if estrategia != "recursiva":
        return predecir(entrada(prob, W)), usadas
    pred = []
    for _ in range(prob.H):                   # cada predicción entra como rezago de la siguiente
        z = predecir(entrada(prob, W)).ravel()
        pred.append(z)
        nuevo = np.column_stack([z, (W[:, -1, 1] + 1) % prob.s])[:, None, :]
        W = np.concatenate([W[:, 1:], nuevo], axis=1)
    return np.column_stack(pred), usadas


def _entrenar_o_leer(prob, huella, *a):
    """Si CACHE_ML está definida, guarda cada entrenamiento terminado y lo reutiliza al reanudar."""
    if not CACHE:
        return _entrenar(prob, *a)
    ruta = os.path.join(CACHE, joblib.hash((huella, a)) + ".pkl")
    if os.path.exists(ruta):
        return joblib.load(ruta)
    r = _entrenar(prob, *a)
    temporal = f"{ruta}.{os.getpid()}.tmp"
    joblib.dump(r, temporal)
    os.replace(temporal, ruta)                         # así nunca queda un archivo a medias
    return r


class Corredor:
    """Ejecuta en paralelo los pronósticos pedidos y recuerda los ya hechos."""

    def __init__(self, prob, n_procesos=N_PROCESOS):
        self.prob, self.n, self.hechos = prob, n_procesos, {}
        self.huella = joblib.hash((prob.Y, prob.frecuencia, prob.lags, prob.media, prob.de, SEMILLA))
        if CACHE:
            os.makedirs(CACHE, exist_ok=True)

    def correr(self, pedidos):
        """pedidos: lista de (nombre, params, estrategia, corte_tr, (ini, fin), con_validacion, epocas)."""
        p = self.prob
        clave = lambda q: (q[0], tuple(q[1].items())) + tuple(q[2:])
        faltan = {clave(q): q for q in pedidos if clave(q) not in self.hechos}
        trabajos, duenio = [], []
        for k, (nombre, params, estr, corte, (ini, fin), con_val, epocas) in faltan.items():
            f_tr, f_ev = p.filas_entrenamiento(corte, estr), p.filas_evaluacion(ini, fin)
            if fin == p.N + p.H:                                     # producción: solo la última fila
                f_ev = np.array([len(p.t) - 1])
            columnas = p.respuestas(estr).shape[1]
            grupos = [[j] for j in range(columnas)] if estr == "directa_multi" else [list(range(columnas))]
            for g in grupos:
                trabajos.append(delayed(_entrenar_o_leer)(p, self.huella, nombre, params, estr, g, f_tr, f_ev, f_ev if con_val else None, epocas))
                duenio.append((k, estr, f_ev))
        partes = {}
        for (k, estr, f_ev), r in zip(duenio, Parallel(n_jobs=self.n)(trabajos) if trabajos else []):
            partes.setdefault(k, (estr, f_ev, []))[2].append(r)
        for k, (estr, f_ev, rs) in partes.items():
            ep = [e for _, e in rs]
            self.hechos[k] = (p.a_niveles(np.column_stack([q for q, _ in rs]), f_ev, estr), f_ev,
                              None if None in ep else int(round(np.mean(ep))))
        return [self.hechos[clave(q)] for q in pedidos]


def recm_cv(recm):
    return float(np.sqrt(np.mean(np.square(recm))))


def combinaciones(espacio):
    return [dict(zip(espacio, v)) for v in itertools.product(*espacio.values())]


def sortear(espacio, n):
    todas = combinaciones(espacio)
    return random.Random(SEMILLA).sample(todas, min(n, len(todas)))


def validar(corredor, nombre, lista_params, estrategia, esquema, epocas=None):
    """RECM de validación cruzada (h = H) de cada combinación y épocas usadas."""
    pl = corredor.prob.esquemas[esquema]
    r = corredor.correr([(nombre, pa, estrategia, i, (i, f), nombre != "Árbol", epocas) for pa in lista_params for i, f in pl])
    salida = []
    for j in range(len(lista_params)):
        b = r[j * len(pl):(j + 1) * len(pl)]
        ep = [e for *_, e in b]
        salida.append((recm_cv([corredor.prob.recm(P, f) for P, f, _ in b]), None if None in ep else int(round(np.mean(ep)))))
    return salida


def correr_experimentos(corredor, nombre, busquedas):
    """Todas las estrategias x validaciones x búsquedas. busquedas: {método: (candidatos, rondas)}.

    Cada ronda conserva el mejor tercio de los candidatos (Hyperband); con una sola ronda es
    la búsqueda exhaustiva (grid) o aleatoria (random).
    """
    prob, inicio = corredor.prob, time.time()
    estado = {(e, v, m): {"cand": c, "rondas": ro} for e in ESTRATEGIAS for v in prob.esquemas
              for m, (c, ro) in busquedas.items()}
    for r in range(max(len(x["rondas"]) for x in estado.values())):
        activos = {k: x for k, x in estado.items() if r < len(x["rondas"])}
        # se piden juntos todos los entrenamientos de la ronda para llenar los procesos
        corredor.correr([(nombre, pa, e, i, (i, f), nombre != "Árbol", x["rondas"][r])
                         for (e, v, m), x in activos.items() for pa in x["cand"] for i, f in prob.esquemas[v]])
        for (e, v, m), x in activos.items():
            res = sorted(zip(validar(corredor, nombre, x["cand"], e, v, x["rondas"][r]), x["cand"]), key=lambda q: q[0][0])
            x["cand"] = [pa for _, pa in res[:max(1, len(res) // 3)]]
            (x["val"], x["ep"]), x["params"] = res[0]
    prueba = corredor.correr([(nombre, x["params"], e, prob.corte_test, (prob.corte_test, prob.N), False, x["ep"])
                              for (e, v, m), x in estado.items()])
    filas, pred = [], {}
    for ((e, v, m), x), (P, f, _) in zip(estado.items(), prueba):
        pred[(nombre, e, v, m)] = P
        filas.append({"Modelo": nombre, "Estrategia": e, "Validación": v, "Búsqueda": m, "Hiperparámetros": x["params"],
                      "Épocas": x["ep"], "RECM val": x["val"], "RECM test": prob.recm(P, f)})
    print(f"{nombre}: {len(filas)} búsquedas en {time.time() - inicio:.0f} s")
    return pd.DataFrame(filas), pred


def elegir_por_validacion(tabla, grupos):
    return tabla.loc[tabla.groupby(grupos, sort=False)["RECM val"].idxmin()]
