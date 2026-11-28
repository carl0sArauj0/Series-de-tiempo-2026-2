# Agrupamiento de Series de Tiempo — presentación y código

Presentación académica en **Quarto / revealjs** para *Teoría de Series de Tiempo*.
19 diapositivas, 16 acciones, 4 sectores, 2022–2024.

El relato es deliberadamente corto: **representación → disimilitud → algoritmo →
validación**. Cada bloque teórico va seguido de su implementación en R y de una
figura o tabla real.

## Archivos principales

| Archivo | Contenido |
|---|---|
| `presentacion_clustering_series.html` | **Entrega final**: HTML único y autocontenido (~5,5 MB). |
| `presentacion_clustering_series.qmd` | Fuente Quarto: teoría, fragmentos de código, tablas y figuras. |
| `Agrupacion Series de Tiempo 16 Series.R` | Script único y comentado que genera todas las salidas. |
| `custom.css` | Tema visual y estilo de los bloques de código. |
| `generar_figuras_teoria.R` | Genera las 5 figuras teóricas de `figuras_teoria/`. |
| `inline_katex.py` | Incrusta KaTeX (JS + CSS + 20 fuentes) en el HTML. |
| `render_presentacion.sh` | Render + incrustación de KaTeX en un paso. |
| `resultados_finanzas/` | 10 figuras PNG y 9 tablas CSV reales. |

## Reproducir

```bash
# 1) Salidas empíricas (usa la caché local o Yahoo Finance vía quantmod)
Rscript "Agrupacion Series de Tiempo 16 Series.R"

# 2) Figuras teóricas
Rscript generar_figuras_teoria.R

# 3) Render + HTML autocontenido
./render_presentacion.sh
```

`render_presentacion.sh` equivale a:

```bash
quarto render presentacion_clustering_series.qmd
python3 inline_katex.py presentacion_clustering_series.html
```

> Sin el segundo comando, Pandoc deja KaTeX apuntando a un CDN. El HTML final ya
> está postprocesado y no contiene `script src`, `link href` ni `url(http)`
> externos.

## Decisiones que ordenan el análisis

1. **Retornos logarítmicos.** ADF: 14/16 precios no rechazan raíz unitaria;
   16/16 retornos son estacionarios. Se elimina tendencia y nivel.
2. **z-score.** Las escalas van de 16% a 55% de volatilidad anual; estandarizar
   hace comparables las distancias. Además, $\|z_i-z_j\|^2=2(T-1)(1-\rho)$.
3. **Mantegna (COR).** Convierte correlación en una métrica estricta y barata;
   Ward y PAM heredan la desigualdad triangular.
4. **Ward.D2.** Con Mantegna recupera los cuatro sectores (ARI 1,00).
5. **SBD + Ward / k-Shape.** ARI 1,00 y la mejor Silhouette (0,501); SBD captura
   desfases que el lock-step castiga.
6. **$p=0$, no $p=4$.** ACF/PACF y BIC agregado eligen $p=0$; solo 5/16 series
   tienen algún lag PACF significativo. Hay ARCH (10/16), pero afecta la
   varianza, no el orden AR de la media. Por eso **no** se usa AR($p$) + GMM.

El script ya no incluye análisis descriptivo de la base cruda, PCA, espectral,
difuso, DBA ni AR-GMM. La lógica central son tres distancias (Mantegna, DTW,
SBD) y tres algoritmos (Ward, PAM, k-Shape); el resto son diagnósticos, figuras
y tablas.

## Salidas

- **10 PNG**: `01_adf`, `02_matriz_correlacion`, `03_dendrograma`, `04_enlaces`,
  `05_acf_pacf_bic`, `06_comparacion`, `07_seleccion_k`, `08_mds`,
  `09_confusion`, `10_silhouette`.
- **9 CSV**: ADF, BIC, diagnóstico PACF/Ljung/ARCH, correlación intra/inter,
  resultados por método, selección de $k$, $k$ óptimo, tiempos y confusión.

## Verificación realizada

- 19 diapositivas, 82 expresiones matemáticas y 14 figuras.
- 0 errores de KaTeX; 0 desbordes verticales/horizontales a 1280×720.
- 0 desbordes internos en bloques de código y tablas.
- Prueba con Chrome en modo **offline**: 0 peticiones externas, 14/14 imágenes
  y 82/82 fórmulas renderizadas.
- Tablas construidas con `gt` desde los CSV de `resultados_finanzas/`.

## Estructura de la presentación

1. Portada.
2. Ruta: cuatro decisiones, una ruta reproducible.
3. Problema formal y media de Fréchet.
4. ADF: por qué retornos y no precios.
5. z-score: geometría de la correlación.
6. Mantegna: correlación como métrica.
7. Jerárquico: enlace, árbol y decisión.
8. Enlace × distancia: ARI y tabla de resultados.
9. DTW: alineamiento elástico con banda.
10. SBD y k-Shape: comparar formas.
11. PAM: medoides reales.
12. Comparación global y tiempos.
13. Validación: ARI, Silhouette, CH y estabilidad.
14. Selección de $k$: 8/8 combinaciones eligen 4.
15. ACF/PACF y BIC: por qué no $p=4$.
16. Cautela APT: el factor dominante.
17. Síntesis: MDS, confusión y Silhouette.
18. Registro de decisiones.
19. Conclusiones y referencias.
