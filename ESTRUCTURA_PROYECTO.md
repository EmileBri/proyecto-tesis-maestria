# Estructura del proyecto

El repositorio organiza código, cuadernos, datos, resultados, pruebas y documentación académica en seis directorios principales.

## Carpetas activas

| Ruta | Contenido |
|---|---|
| `codigo/` | Demo web y CLI v5.0, scripts analíticos, prompts de etiquetado, experimentos de modelado y réplicas multidominio |
| `notebooks/` | Cuadernos numerados desde `01_etiquetado` hasta `09_comparativa_pasto_v2` |
| `datos/` | Fuentes curadas, muestras del estándar de oro y particiones de `pasto_v2` |
| `resultados/` | Tablas CSV/JSON de métricas, Sweet Spot 10-CV, pruebas estadísticas, ablaciones y figuras clave |
| `documentos/` | Manuscrito académico LaTeX (`articulo_springer/`), protocolo de anotación y notas metodológicas |
| `tests/` | Pruebas offline de inferencia, CLI, integridad del estándar de oro e invariantes espectrales |

## Rutas principales

| Propósito | Ruta |
|---|---|
| Demo web (Gradio) y CLI de inferencia | `codigo/demo_sentimientos_agricolas/` |
| Prompts y utilidades de etiquetado | `codigo/etiquetado/` |
| Experimentos (bloques 1-6, Sweet Spot, OOD, Word2Vec) | `codigo/experimentos/` |
| Pipeline con contexto y ablaciones (`Pasto v2`) | `codigo/pasto_v2/` |
| Réplica multidominio (`Semillas de Vegetales 125k`) | `codigo/vegetales/` |
| Scripts analíticos y validación estadística | `codigo/analisis/` |
| Evaluación clásica y estándar de oro | `notebooks/02_evaluacion/` |
| Análisis estadístico formal (ANOVA, Tukey, Friedman) | `notebooks/03_analisis/` |
| Transformers y LLMs en GPU (7B-9B y 27B-32B) | `notebooks/04_transformers/` |
| Operadores espectrales 1D (Fourier, Haar, DCT-II, STFT, FFT+IFFT) | `notebooks/07_investigacion_espectral/` |
| Réplica de vegetales y comparativa `Pasto v2` | `notebooks/08_replica_vegetales/`, `notebooks/09_comparativa_pasto_v2/` |
| Manuscrito académico Springer (LaTeX) | `documentos/articulo_springer/` |
| Resultados canónicos Sweet Spot 10-CV | `resultados/sweetspot_hiperparametros/` |
| Resultados de investigación espectral 1D | `resultados/investigacion_espectral/` |
| Resultados y pruebas estadísticas de `Pasto v2` | `resultados/pasto_v2/` |
| Resultados oficiales del estándar de oro | `resultados/estandar_oro/` |
| Figuras seleccionadas para documentación | `resultados/figuras/` |

## Convenciones técnicas

1. Los datos originales no se editan; los derivados se almacenan por experimento (`datos/pasto_v2/`, `datos/etiquetados/`).
2. El estándar de oro oficial (`n = 927`, muestra balanceada `n = 492`) se usa exclusivamente como prueba externa, sin participar en entrenamiento ni en ajuste de hiperparámetros.
3. El código, la CLI y las pruebas usan rutas relativas desde la raíz del proyecto.
4. Las credenciales externas (`HF_TOKEN`) se leen únicamente desde variables de entorno (ver `.env.example`).

## Archivos de referencia clave

- Estándar de oro oficial (927): `resultados/estandar_oro/estandar_oro_927.csv`
- Muestra balanceada oficial (492): `resultados/estandar_oro/muestra_balanceada.csv`
- Comparativa con modelos comerciales: `resultados/estandar_oro/reporte_vanguardia.json`
- Resumen Sweet Spot 10-CV: `resultados/sweetspot_hiperparametros/resumen_sweetspot_optimos.csv`
- Fase B espectral 10-CV: `resultados/investigacion_espectral/nb2_faseB_10folds_resumen.csv`
- Gate A/B de contexto (`Pasto v2`): `resultados/pasto_v2/02_gate_oro927_492_comparativa_ab.csv`
- Tabla maestra `v1` vs. `v2a` vs. `v2b`: `resultados/pasto_v2/06_tabla_maestra_v1_vs_v2a_vs_v2b.csv`
- Transferencia OOD (4 familias, `n = 4,000`): `resultados/pasto_v2/06_ood_4000_v1_vs_v2a_vs_v2b.csv`
- Reporte de réplica en vegetales: `resultados/vegetales/00_REPORTE_VEGETALES_FASE1_Y_FASE2.md`
- Criterio de consolidación (`n = 927`): `documentos/notas/criterio_consolidacion_n927.md`
