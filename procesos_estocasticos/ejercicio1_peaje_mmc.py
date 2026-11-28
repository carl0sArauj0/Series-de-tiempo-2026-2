from math import factorial
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

lam, mu = 3.0, 1.0
OUT = Path(__file__).resolve().parent


def mmck(c, K):
    a = lam / mu
    w = [a**n / factorial(n) if n <= c else a**c / factorial(c) * (a / c)**(n - c)
         for n in range(K + 1)]
    p = np.array(w) / sum(w)
    Pb = p[K]
    L = (np.arange(K + 1) * p).sum()
    Lq = sum((n - c) * p[n] for n in range(c + 1, K + 1))
    le = lam * (1 - Pb)
    return Pb, L, Lq, L / le, Lq / le


casos = [("Base c=4, K=14", 4, 14), ("c) c=5, K=15", 5, 15),
         ("d) K=6", 4, 6), ("d) K=20", 4, 20)]
res = [mmck(c, K) for _, c, K in casos]

salida = ["M/M/c/K: lambda=3 veh/min, mu=1 veh/min"]
for (nombre, c, K), (Pb, L, Lq, W, Wq) in zip(casos, res):
    salida.append(f"{nombre}: P(lleno)={100*Pb:.4f}%  L={L:.4f}  Lq={Lq:.4f}  "
                  f"W={W:.4f} min  Wq={Wq:.4f} min")

print("\n".join(salida))
with open(OUT / "resultados_peaje.txt", "w") as f:
    f.write("\n".join(salida) + "\n")

nombres = [n for n, _, _ in casos]
vals = [100 * r[0] for r in res]
colores = ["#1f4e79", "#2e8b57", "#d97706", "#6b7280"]

fig, ax = plt.subplots(figsize=(8.8, 4.6))
barras = ax.barh(nombres[::-1], vals[::-1], color=colores[::-1], height=0.62)
ax.set_xscale("log")
ax.set_xlim(0.04, 20)
ax.set_xticks([0.1, 1, 10])
ax.set_xticklabels(["0,1 %", "1 %", "10 %"])
ax.minorticks_off()
for b, v in zip(barras, vals[::-1]):
    ax.text(v * 1.1, b.get_y() + b.get_height() / 2,
            f"{v:.4f} %".replace(".", ","), va="center", fontsize=10)
ax.set_xlabel("Probabilidad de que el sistema esté lleno (escala logarítmica)")
ax.set_title("Peaje M/M/c/K: probabilidad de bloqueo", loc="left",
             fontsize=14, fontweight="bold", pad=26)
ax.text(0, 1.02, "λ = 180 veh/h  ·  μ = 60 veh/h por caseta  ·  K = c + N",
        transform=ax.transAxes, fontsize=10, color="#555555")
ax.grid(axis="x", alpha=0.3)
ax.set_axisbelow(True)
for lado in ["top", "right"]:
    ax.spines[lado].set_visible(False)
ax.tick_params(axis="y", length=0)
fig.tight_layout()
fig.savefig(OUT / "grafica_peaje.png", dpi=160, bbox_inches="tight")
