# Notebooks del proyecto

Los cuadernos están numerados por etapa del flujo experimental.

## 01. Etiquetado y muestreo (`01_etiquetado/`)

- `muestrear_estandar_oro.ipynb`: reproduce el muestreo estratificado inicial de 999 reseñas sin sobrescribir la base oficial.
- `explorar_configuracion_deepseek_v4_flash.ipynb`: pruebas exploratorias zero-shot con DeepSeek sobre una muestra disjunta del estándar de oro.
- `etiquetar_deepseek_v4_flash_3clases.ipynb`: corrida reanudable con checkpoints para contraste inicial de etiquetado.

## 02. Evaluación clásica y estándar de oro (`02_evaluacion/`)

1. `evaluar_llms_locales.ipynb`: contraste del ensamble docente local contra anotación humana.
2. `evaluar_balanceado.ipynb`: evaluación sobre la muestra balanceada (`n = 492`, 164 por clase).
3. `comparar_llms_vanguardia.ipynb`: comparación contra modelos comerciales de frontera.
4. `analizar_estandar_oro.ipynb`: acuerdo entre anotadores y distribución por clases.
5. `linea_base_tfidf.ipynb` y `linea_base_bow_embeddings.ipynb`: comparativa de `BoW`, `TF-IDF`, `CBOW` y `Skip-gram` con clasificadores clásicos excluyendo las `927` reseñas del estándar de oro.
6. `protocolo_80_20_ajuste_parametros.ipynb` y `evaluar_lstm_80_20.ipynb`: partición 80/20 (`45,744` desarrollo / `11,437` prueba interna) con ajuste de hiperparámetros por 10-CV y comparación con `LSTM`.
7. `validacion_cruzada_10_folds.ipynb`: referencia histórica de pliegues agrupados por producto.

## 03. Análisis estadístico (`03_analisis/`)

- `01_analisis_estadistico_corpus_y_estandar_oro.ipynb`: diagnóstico del corpus, acuerdo humano y divergencia léxica.
- `02_analisis_estadistico_modelos_y_generalizacion.ipynb`: pruebas estadísticas de comparación entre modelos (ANOVA, Tukey HSD, Friedman-Nemenyi, Wilcoxon, McNemar e intervalos Bootstrap).
- `eda_agronomia.ipynb`: análisis exploratorio del dominio de semillas de pasto y césped.

## 04. Transformers y LLMs en GPU (`04_transformers/`)

- `metodologia_transformer.ipynb`: prototipo de ablación léxica frente a representaciones densas.
- `entrenamiento_transformers_colab.ipynb`: ajuste fino de Transformers (`MiniLM`, `DistilBERT`) en Colab GPU.
- `cuaderno_experimento_colab_transformers_espectral.ipynb` y versión ejecutada: integración de mezcla espectral `Fourier 1D` con control de regularización.
- `linea_base_estudiantes_7b_9b_colab.ipynb` y `reanudar_linea_base_estudiantes_gemma_9b.ipynb`: inferencia y validación del ensamble docente 7B-9B (`Qwen2.5-7B`, `Llama-3.1-8B`, `Gemma-2-9B`).
- `evaluar_llms_pesados_32b_colab.ipynb` y `reanudar_evaluar_llms_pesados_gemma27b.ipynb`: contraste contra modelos cuantizados de 27B-32B.
- `etiquetado_masivo_vllm_colab.ipynb`: corrida masiva de pseudoetiquetado con aceleración GPU.

## 05. Ajuste de hiperparámetros e híbridos (`05_ajuste_e_hibridos/`)

- `experimento_colab_reunion_2026_10_14.ipynb` (y salida ejecutada): exploración de sobreajuste, dropout y regularización espectral.
- `experimento_integral_octubre_26_a100.ipynb`: barrido integral de arquitecturas en A100.

## 06. Entorno y diagnóstico de hardware (`06_entorno_y_hardware/`)

- `diagnostico_hardware_colab.ipynb` (y salida ejecutada): perfilado de VRAM, precisión mixta y latencia en Colab GPU (`reporte_hardware_colab.md`).

## 07. Investigación de operadores espectrales 1D (`07_investigacion_espectral/`)

- `01_fundamentos_y_variantes_transformaciones_espectrales.ipynb`: diagnóstico de energía en `[PAD]` (`74.24%`), fenómeno de Gibbs y comparación `FFT` vs. `DCT-II` vs. `Wavelet Haar`.
- `02_experimentos_variantes_espectrales_colab.ipynb`: cribado de 12 variantes espectrales (`V0`-`V11`) y validación completa a 10 folds de los finalistas (`V0`, `V2`, `V6`, `V9`).
- `03_fourier_1d_paso_a_paso.ipynb`: recorrido paso a paso del bloque `Fourier 1D (Kc=64)` sobre una reseña real.
- `04_wavelet_haar_1d.ipynb`: descomposición multiescala Haar 1D con fuga nula en relleno (`MSE = 0.00000`).
- `05_dct_ii_1d.ipynb`: compactación energética real mediante `DCT-II 1D`.
- `06_stft_ventana_corta_1d.ipynb`: análisis tiempo-frecuencia por ventanas locales (`STFT 1D`).
- `07_fft_ifft_aprendible_1d.ipynb`: filtrado espectral aprendible en el dominio de la frecuencia (`FFT+IFFT`).

## 08 y 09. Réplicas multidominio y contexto (`08_replica_vegetales/`, `09_comparativa_pasto_v2/`)

- `08_replica_vegetales/01_piloto_ab_contexto_y_preparacion_vegetales.ipynb`: preparación de `125,907` reseñas de semillas de vegetales, piloto A/B de contexto (`n = 5,000`) y traducción `NLLB-200-1.3B`.
- `09_comparativa_pasto_v2/01_comparativa_pasto_v1_vs_v2a_vs_v2b.ipynb`: contraste completo de `Pasto v1` frente a `v2a` (desbalanceado) y `v2b` (balanceado 1:1:1) en `Oro 927`, `Oro 492` y `OOD 4 familias`.
