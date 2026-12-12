# PM10 promedio de Bogotá (RMCAB): series horaria, diaria y mensual

**Fuente:** portal oficial de la RMCAB, Secretaría Distrital de Ambiente (rmcab.ambientebogota.gov.co), promedios horarios de PM10 (µg/m³), hora local (UTC-5). Descargado el 12-dic-2026. Nada simulado.

## Cómo se construyó
- 9 estaciones con registro largo: Usaquén, Carvajal-Sevillana, Tunal, Centro de Alto Rendimiento, Las Ferias, Guaymaral, Kennedy, Suba y Puente Aranda.
- Cada estación se divide por su factor de nivel (su media / media de las 9, en `factores_estacion.json`), se promedian las estaciones disponibles en esa hora y se multiplica por el nivel medio. Así, si una estación muy contaminada (p. ej. Carvajal) falta, el promedio no cae artificialmente. No se imputa nada: es un promedio de lo medido.
- Hora con NA si reportan menos de 3 estaciones. Diaria: media si hay ≥18 horas. Mensual: media de los días válidos.
- Valores ≤ 0 se tratan como NA. La RMCAB etiqueta la hora al final; aquí `fecha_hora` es el inicio.

## Periodo: 2007-01-01 a 2024-12-31 (18 años)
Se corta en 2024 porque toda la red tuvo apagones en ene-2025 (12 días) y ene-2026 (16 días). `bogota_pm10_horaria_por_estacion.csv` trae las 9 estaciones crudas en 2007–2024; con `scripts/` se puede extender.

## Calidad
- Horaria: 157.800 horas, **78 NA (0,05 %)**; el hueco más largo es 6–8 abr 2007 (50 h).
- Diaria: 6.575 días, **3 NA** (6–8 abr 2007). Mensual: 216 meses, **0 NA** (todos con ≥27 días válidos).

## Patrones
- Tendencia: media anual 70 (2007) → 36 (2024), ≈ −4 % por año; R² log-lineal anual 0,91. Se aplana desde 2020 (≈32–36).
- Anual: bimodal, máximo feb-mar (≈60), mínimo jul (≈34), segundo máximo nov-dic.
- Diaria: pico 7–8 a. m. (hora pico vehicular), mínimo 3 a. m.
- Semanal: domingo (≈36) y lunes (≈43) bajos frente a mar-vie (≈50).
