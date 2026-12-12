"""App en Dash del proyecto final: PM10 de Bogotá en tres frecuencias.

Uso:  python app.py   ->  http://127.0.0.1:8050
Lee los datos originales y los archivos de resultados/ que guardan los cuadernos 01, 02 y 03;
no reentrena ningún modelo.
"""
import json
from functools import lru_cache

import numpy as np # type: ignore
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html
from plotly.subplots import make_subplots
from statsmodels.tsa.stattools import acf, pacf

from pm10_arima import CONFIG, RESULTADOS, boxcox, cargar

AZUL, NARANJA, ROJO, TINTA, GRIS, REJILLA = "#257de0", "#f47230", "#dc3c3d", "#191919", "#666666", "#e7e7e7"
MESES_INICIALES = {"mensual": 216, "diaria": 36, "horaria": 2}      # ventana visible al abrir cada frecuencia
NOMBRE = {"mensual": "Mensual", "diaria": "Diaria", "horaria": "Por hora"}


@lru_cache
def datos(frec):
    """Serie imputada, STL, pronósticos, prueba, errores y Diebold-Mariano de una frecuencia."""
    r = lambda n: RESULTADOS / f"{frec}_{n}"
    return {
        "y": cargar(frec, verboso=False),
        "stl": pd.read_csv(r("stl.csv.gz"), index_col="fecha", parse_dates=True),
        "futuro": pd.read_csv(r("futuro.csv"), parse_dates=["fecha"]),
        "prueba": pd.read_csv(r("prueba.csv.gz"), index_col="fecha", parse_dates=True),
        "metricas": pd.read_csv(r("metricas.csv"), index_col="Modelo").fillna({"Especificación": ""}),
        "dm": pd.read_csv(r("dm.csv")),
        "info": json.loads(r("info.json").read_text(encoding="utf-8")),
    }


def estilo(fig, alto, titulo_y="PM10 (µg/m³)"):
    fig.update_layout(height=alto, margin=dict(l=60, r=20, t=40, b=40), paper_bgcolor="white", plot_bgcolor="white",
                      font=dict(family="system-ui, sans-serif", color=GRIS, size=12), hovermode="x unified",
                      legend=dict(orientation="h", y=1.12, x=0))
    fig.update_xaxes(gridcolor=REJILLA, linecolor="#c2c2c2")
    fig.update_yaxes(gridcolor=REJILLA, zerolinecolor="#c2c2c2")
    if titulo_y:
        fig.update_yaxes(title_text=titulo_y)
    return fig


def linea(x, y, nombre, color, ancho=2, **k):
    return go.Scattergl(x=x, y=y, name=nombre, mode="lines", line=dict(color=color, width=ancho), **k)


def fig_serie(frec, ini, fin):
    d = datos(frec)
    y = d["y"].loc[ini:fin]
    fig = go.Figure(linea(y.index, y, "PM10", AZUL, 2 if len(y) < 2000 else 1))
    corte = pd.Timestamp(d["info"]["corte"])
    if len(y) and y.index[0] < corte < y.index[-1]:
        fig.add_vline(x=corte, line=dict(color=GRIS, dash="dash", width=1))
        fig.add_annotation(x=corte, y=1, yref="paper", text="inicio de la prueba", showarrow=False, xanchor="left", font_size=11)
    return estilo(fig, 320)


def fig_stl(frec, ini, fin):
    d = datos(frec)
    s = d["stl"].loc[ini:fin]
    partes = [("Observada", d["y"].loc[ini:fin]), ("Tendencia", s.tendencia), ("Estacional", s.estacional), ("Residuo", s.residuo)]
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=.03)
    for i, (n, v) in enumerate(partes, 1):
        fig.add_trace(linea(v.index, v, n, AZUL, 1.5 if len(v) < 2000 else 1), row=i, col=1)
    estilo(fig, 560, None).update_layout(showlegend=False)
    for i, (n, _) in enumerate(partes, 1):
        fig.update_yaxes(title_text=n, row=i, col=1)
    return fig


@lru_cache
def correlogramas(frec, tipo):
    d = datos(frec)
    x = boxcox(d["y"].to_numpy(), d["info"]["lambda"])
    s = d["info"]["s"]
    if tipo == "dif":
        x = np.diff(x)
    elif tipo == "est":
        x = x[s:] - x[:-s]
    return acf(x, nlags=4 * s, fft=True)[1:], pacf(x, nlags=4 * s, method="ywm")[1:], 1.96 / np.sqrt(len(x)), s


def fig_acf(frec, tipo):
    a, p, banda, s = correlogramas(frec, tipo)
    k = np.arange(1, len(a) + 1)
    fig = make_subplots(rows=1, cols=2, subplot_titles=("ACF", "PACF"), horizontal_spacing=.07)
    for col, v in ((1, a), (2, p)):
        fig.add_trace(go.Bar(x=k, y=v, width=.5, marker_color=np.where(k % s == 0, ROJO, AZUL), showlegend=False,
                             hovertemplate="rezago %{x}: %{y:.3f}<extra></extra>"), row=1, col=col)
        for b in (-banda, banda):
            fig.add_hline(y=b, line=dict(color=GRIS, dash="dash", width=1), row=1, col=col)
    estilo(fig, 320, None).update_layout(hovermode="closest")
    return fig.update_xaxes(title_text=f"Rezago (rojo: múltiplos de {s})")


def fig_futuro(frec, modelo):
    d = datos(frec)
    f, y, s = d["futuro"].query("Modelo == @modelo"), d["y"], d["info"]["s"]
    h = y.iloc[-5 * s:]
    fig = go.Figure(linea(h.index, h, "Observado", TINTA))
    if len(f) > 1:                       # banda; con un solo horizonte (directa a h) se usan barras de error
        for nivel, alfa in (("95", .15), ("80", .28)):
            fig.add_trace(go.Scatter(x=[*f.fecha, *f.fecha[::-1]], y=[*f["sup" + nivel], *f["inf" + nivel][::-1]], fill="toself",
                                     fillcolor=f"rgba(37,125,224,{alfa})", line_width=0, name=f"Intervalo {nivel} %", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=f.fecha, y=f["pronóstico"], name=modelo, mode="lines+markers", line=dict(color=AZUL, width=2),
                                 customdata=f[["inf95", "sup95"]], hovertemplate="%{y:.1f} (IC 95 %: %{customdata[0]:.1f} a %{customdata[1]:.1f})"))
    else:
        for nivel, ancho in (("95", 1.5), ("80", 4)):
            fig.add_trace(go.Scatter(x=f.fecha, y=f["pronóstico"], mode="markers", marker=dict(color=AZUL, size=9), name=f"{modelo}, intervalo {nivel} %",
                                     error_y=dict(type="data", array=f["sup" + nivel] - f["pronóstico"], arrayminus=f["pronóstico"] - f["inf" + nivel],
                                                  color=AZUL, thickness=ancho, width=5)))
    return estilo(fig, 380)


def fig_prueba(frec, modelo):
    d = datos(frec)
    p = d["prueba"].iloc[-{"mensual": 60, "diaria": 120, "horaria": 336}[frec]:]
    fig = go.Figure([linea(p.index, p["real"], "Real", TINTA), linea(p.index, p[modelo], f"{modelo} (h = {d['info']['H']})", NARANJA)])
    return estilo(fig, 320)


def tabla_errores(frec, modelo):
    d = datos(frec)
    m = d["metricas"]
    dm = d["dm"].pivot(index="Modelo", columns="Rival", values="p")
    p = lambda a, b: "–" if a == b or pd.isna(dm.loc[a, b]) else "< 0.001" if dm.loc[a, b] < .001 else f"{dm.loc[a, b]:.3f}"
    cab = ["Modelo", "RMSE", "MAE", "MAPE (%)", "RMSE / ingenuo est.", "p DM vs persistencia", "p DM vs ingenuo est.", "Especificación"]
    filas = [html.Tr([html.Td(n), html.Td(f"{r.RMSE:.2f}"), html.Td(f"{r.MAE:.2f}"), html.Td(f"{r.MAPE:.1f}"), html.Td(f"{r['RMSE / ingenuo est.']:.2f}"),
                      html.Td(p(n, "Persistencia")), html.Td(p(n, "Ingenuo estacional")), html.Td(r["Especificación"], className="espec")],
                     className="activo" if n == modelo else "") for n, r in m.iterrows()]
    return html.Table([html.Thead(html.Tr([html.Th(c) for c in cab])), html.Tbody(filas)])


app = Dash(__name__, title="PM10 de Bogotá")
server = app.server
grafica = lambda i: dcc.Loading(dcc.Graph(id=i, config={"displaylogo": False}), type="dot")
tarjeta = lambda titulo, nota, *hijos: html.Section([html.H2(titulo), html.P(nota, className="nota"), *hijos])

app.layout = html.Main([
    html.H1("PM10 promedio de Bogotá, 2007-2024"),
    html.P("Red de Monitoreo de Calidad del Aire de Bogotá (RMCAB). Series de Tiempo, proyecto final. Carlos Araújo y Julián Mesa.", className="nota"),
    html.Div([
        html.Label(["Frecuencia", dcc.RadioItems([{"label": NOMBRE[f], "value": f} for f in CONFIG], "mensual", id="frec", inline=True)]),
        html.Label(["Modelo", dcc.Dropdown(id="modelo", clearable=False)], className="modelo"),
        html.Label(["Fechas visibles (serie y descomposición)", dcc.DatePickerRange(id="fechas", display_format="YYYY-MM-DD")]),
    ], className="filtros"),
    tarjeta("Serie", "Concentración de PM10 con los datos faltantes imputados por interpolación lineal.", grafica("g-serie")),
    tarjeta("Descomposición STL", "STL robusta con estacionalidad periódica, estimada con toda la serie.", grafica("g-stl")),
    tarjeta("ACF y PACF", "Serie con la transformación de Box-Cox usada en los modelos. Las líneas punteadas son ±1.96/√n.",
            dcc.RadioItems([{"label": "Sin diferenciar", "value": "niv"}, {"label": "Primera diferencia", "value": "dif"},
                            {"label": "Diferencia estacional", "value": "est"}], "dif", id="tipo", inline=True), grafica("g-acf")),
    tarjeta("Pronóstico fuera de muestra", html.Span(id="nota-pron"), grafica("g-futuro")),
    tarjeta("Desempeño en la prueba", html.Span(id="nota-prueba"), grafica("g-prueba")),
    tarjeta("Errores en la prueba", "Ordenada por RMSE, en µg/m³. p DM: p-valor de Diebold-Mariano (H0: igual precisión). La fila resaltada es el modelo elegido arriba.",
            html.Div(id="tabla", className="desliza")),
])


@app.callback(Output("modelo", "options"), Output("modelo", "value"), Output("fechas", "min_date_allowed"), Output("fechas", "max_date_allowed"),
              Output("fechas", "start_date"), Output("fechas", "end_date"), Input("frec", "value"))
def cambiar_frecuencia(frec):
    d = datos(frec)
    y = d["y"]
    ini = max(y.index[0], y.index[-1] - pd.DateOffset(months=MESES_INICIALES[frec]))
    return list(d["metricas"].index), "SARIMA", y.index[0].date(), y.index[-1].date(), ini.date(), y.index[-1].date()


@app.callback(Output("g-serie", "figure"), Output("g-stl", "figure"), Input("frec", "value"), Input("fechas", "start_date"), Input("fechas", "end_date"))
def dibujar_serie(frec, ini, fin):
    return fig_serie(frec, ini, fin), fig_stl(frec, ini, fin)


@app.callback(Output("g-acf", "figure"), Input("frec", "value"), Input("tipo", "value"))
def dibujar_acf(frec, tipo):
    return fig_acf(frec, tipo)


@app.callback(Output("g-futuro", "figure"), Output("g-prueba", "figure"), Output("tabla", "children"), Output("nota-pron", "children"),
              Output("nota-prueba", "children"), Input("frec", "value"), Input("modelo", "value"))
def dibujar_modelo(frec, modelo):
    i, u = datos(frec)["info"], CONFIG[frec]["unidad"]
    modelo = modelo if modelo in datos(frec)["metricas"].index else "SARIMA"
    origen = ("Intervalos del modelo, calculados con los pesos ψ." if modelo.startswith(("ARIMA", "SARIMA"))
              else "Intervalos aproximados: pronóstico ± z · RMSE de la prueba en cada horizonte.")
    n_f = len(datos(frec)["futuro"].query("Modelo == @modelo"))
    alcance = f"Solo el horizonte h = {i['H']} (estrategia directa)." if n_f == 1 else f"{'Próximas' if frec == 'horaria' else 'Próximos'} {n_f} {u}" + ("." if modelo in ("Persistencia", "Ingenuo estacional") else " con el modelo reestimado con toda la serie.")
    return (fig_futuro(frec, modelo), fig_prueba(frec, modelo), tabla_errores(frec, modelo), f"{alcance} {origen}",
            f"Pronóstico a {i['H']} {u} con origen móvil, parámetros estimados solo con el entrenamiento. Tramo final de la prueba ({i['origenes']} orígenes en total).")


if __name__ == "__main__":
    app.run(debug=False)
