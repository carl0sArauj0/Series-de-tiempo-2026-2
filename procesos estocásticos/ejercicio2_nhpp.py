from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

T = 5000.0
lam = lambda t: np.exp(-t / 5) + t / 5
lam_max = lam(T)
rng = np.random.default_rng(2026)
OUT = Path(__file__).resolve().parent


def simular(T, rng):
    n = rng.poisson(lam_max * T)
    t = np.cumsum(rng.exponential(1 / lam_max, n))
    u = rng.uniform(size=n)
    return t[(t <= T) & (u <= lam(t) / lam_max)]


ev = simular(T, rng)
esperado = 5 * (1 - np.exp(-T / 5)) + T**2 / 10
salida = [f"Eventos simulados: {len(ev)}",
          f"Eventos esperados: {esperado:.1f}",
          f"Error relativo: {100 * (len(ev) - esperado) / esperado:.4f} %",
          f"Primeros 5 tiempos: {np.round(ev[:5], 4)}"]

print("\n".join(salida))
with open(OUT / "resultados_nhpp.txt", "w") as f:
    f.write("\n".join(salida) + "\n")

tt = np.linspace(0, T, 2000)
emp = np.searchsorted(ev, tt)
teo = 5 * (1 - np.exp(-tt / 5)) + tt**2 / 10

fig, ax = plt.subplots(figsize=(9.2, 5.2))
ax.plot(tt, emp, color="#1f4e79", lw=1.8, label="Simulación")
ax.plot(tt, teo, "--", color="#c0392b", lw=2.2, label="Teórico $\\Lambda(t)$")
ax.set_xlim(0, T)
ax.set_ylim(0, None)
ax.set_xlabel("Tiempo t")
ax.set_ylabel("Eventos acumulados N(t)")
ax.set_title("Proceso de Poisson no homogéneo", loc="left",
             fontsize=15, fontweight="bold", pad=26)
ax.text(0, 1.02, r"$\lambda(t)=e^{-t/5}+t/5$ en $[0,\,5000]$ · thinning",
        transform=ax.transAxes, fontsize=10, color="#555555")
ax.yaxis.set_major_formatter(lambda x, _: f"{int(x):,}".replace(",", "."))
ax.grid(alpha=0.3)
ax.set_axisbelow(True)
for lado in ["top", "right"]:
    ax.spines[lado].set_visible(False)
ax.legend(frameon=False, loc="upper left")
ax.text(0.97, 0.07, f"{len(ev):,} eventos".replace(",", "."),
        transform=ax.transAxes, ha="right", va="bottom", fontsize=10,
        bbox=dict(boxstyle="round,pad=0.45", fc="white", ec="#cccccc"))
fig.tight_layout()
fig.savefig(OUT / "grafica_nhpp.png", dpi=160, bbox_inches="tight")
