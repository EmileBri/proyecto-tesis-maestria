# Estructura del proyecto

El repositorio rastreado se organiza en seis carpetas principales con un máximo de dos niveles de navegación para llegar rápido a cada cuaderno, tabla o herramienta.

## Carpetas activas

| Ruta | Contenido |
|---|---|
| `notebooks/` | Pipeline experimental completo en `24` cuadernos Jupyter auto-contenidos ordenados en siete etapas |
| `demo/` | Aplicación web Gradio v5.0, motor de inferencia `motor_v5.py`, CLI, ejemplos HTML y clasificador lineal incluido |
| `datos/` | Fuentes curadas, muestras del estándar de oro, metadatos y particiones |
| `resultados/` | Tablas CSV y JSON de métricas, validación `10-CV`, pruebas estadísticas, ablaciones y figuras |
| `documentos/` | Manuscrito académico LaTeX (`02_articulo_springer/`), protocolo de anotación, prompts y scripts de Google Forms |
| `tests/` | Pruebas offline de inferencia, CLI, integridad del estándar de oro, operadores espectrales y cuadernos |

## Etapas dentro de `notebooks/`

| Ruta | Cuadernos incluidos |
|---|---|
| `notebooks/00_inicio_y_demo.ipynb` | Entrada principal, revisión de integridad y prueba rápida del motor `demo/` |
| `notebooks/01_datos_y_estandar_oro/` | Exploración del corpus, muestreo de formularios y consolidación de `Oro 927` y `Oro 492` |
| `notebooks/02_etiquetado_llm/` | Comparativa de modelos anotadores y pseudoetiquetado masivo (`57,181` reseñas) |
| `notebooks/03_modelos_clasicos/` | `BoW`, `TF-IDF`, `Word2Vec 300D` y red secuencial `LSTM` |
| `notebooks/04_transformers_y_sweetspot/` | Ajuste fino de Transformers, híbridos `H1` a `H4`, `Sweet Spot` y exportación a `demo/modelo_v5/` |
| `notebooks/05_operadores_espectrales/` | Fundamentos de `[PAD]`, doce variantes espectrales y guías de `Fourier 1D`, `Wavelet Haar`, `DCT-II`, `STFT` y `FFT+IFFT` |
| `notebooks/06_pasto_v2_y_ood/` | Transferencia fuera de dominio (`4,000` reseñas) y experimento `Pasto v2` (`v2a` frente a `v2b`) |
| `notebooks/07_estadistica_errores_y_replicas/` | Análisis de errores en `Oro 927`, pruebas estadísticas formales y réplica en semillas de vegetales (`125k`) |

## Convenciones técnicas

1. Los datos originales no se editan; los derivados se guardan por experimento (`datos/05_pasto_v2/`, `datos/04_pseudoetiquetas_llm/`).
2. El estándar de oro oficial (`n = 927`, muestra balanceada `n = 492`) se usa solo como prueba externa y no participa en entrenamiento ni en búsqueda de hiperparámetros.
3. Los cuadernos, la demo, la CLI y las pruebas usan rutas relativas desde la raíz del proyecto.
4. Las credenciales externas (`HF_TOKEN`) se leen desde variables de entorno (ver `.env.example`).

## Archivos de referencia

- Estándar de oro oficial (`927`): `resultados/01_estandar_oro/estandar_oro_927.csv`
- Muestra balanceada oficial (`492`): `resultados/01_estandar_oro/muestra_balanceada.csv`
- Comparativa con modelos comerciales: `resultados/01_estandar_oro/reporte_vanguardia.json`
- Resumen Sweet Spot `10-CV`: `resultados/03_sweetspot/resumen_sweetspot_optimos.csv`
- Fase B espectral `10-CV`: `resultados/04_espectrales/nb2_faseB_10folds_resumen.csv`
- Gate A/B de contexto (`Pasto v2`): `resultados/05_pasto_v2/02_gate_oro927_492_comparativa_ab.csv`
- Tabla maestra `v1` frente a `v2a` y `v2b`: `resultados/05_pasto_v2/06_tabla_maestra_v1_vs_v2a_vs_v2b.csv`
- Transferencia OOD (`4` familias, `n = 4,000`): `resultados/05_pasto_v2/06_ood_4000_v1_vs_v2a_vs_v2b.csv`
- Reporte de réplica en vegetales: `resultados/08_vegetales_pausado/00_REPORTE_VEGETALES_FASE1_Y_FASE2.md`
- Criterio de consolidación (`n = 927`): `documentos/05_notas/criterio_consolidacion_n927.md`
- Prompts y formularios: `documentos/04_protocolo/prompts/`, `documentos/04_protocolo/formularios_pasto_gs/`, `documentos/04_protocolo/formularios_vegetales_apps_script.gs`
