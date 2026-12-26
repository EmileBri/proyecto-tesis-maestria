# Cuadernos Jupyter del proyecto

Todo el pipeline experimental está organizado en `24` cuadernos auto-contenidos divididos en siete etapas numeradas más un punto de entrada en la raíz. Ningún cuaderno depende de scripts externos del pipeline.

## Entrada principal

- `00_inicio_y_demo.ipynb`: revisa el entorno, valida la presencia de las tablas maestras, prueba el motor local de `demo/` y permite abrir la interfaz web Gradio.

## 01. Datos y estándar de oro (`01_datos_y_estandar_oro/`)

1. `01_exploracion_corpus_agricola.ipynb`: embudo de filtrado de Amazon Reviews 2023 hasta las `58,108` reseñas de semillas de césped y revisión agronómica de `36` casos.
2. `02_muestreo_y_formularios_oro.ipynb`: muestreo estratificado de `999` reseñas, selección de `30` anotadores válidos entre `34` envíos y arbitraje ciego de empates.
3. `03_consolidacion_estandar_oro_927_y_492.ipynb`: auditoría de `Oro 927`, `72` exclusiones, acuerdo humano y construcción dinámica de `Oro 492`.

## 02. Etiquetado con LLMs (`02_etiquetado_llm/`)

1. `01_comparativa_llms_anotadores.ipynb`: contraste de estrellas, modelos locales `1.5B-4B`, pesados `27B-32B`, modelos comerciales cerrados y el ensamble ganador `7B-9B`.
2. `02_pseudoetiquetado_masivo_57k_colab.ipynb`: auditoría del pseudoetiquetado masivo de `57,181` reseñas, tratamiento de nulos y partición canónica `45,744 / 11,437`.

## 03. Modelos clásicos y secuenciales (`03_modelos_clasicos/`)

1. `01_representaciones_y_clasificadores_clasicos.ipynb`: `16` combinaciones iniciales (`BoW`, `TF-IDF`, `Word2Vec 100D`) y segunda ronda de `TF-IDF` sobre `7B-9B`.
2. `02_word2vec_300d_y_lstm_secuencial.ipynb`: `Word2Vec` CBOW y Skip-Gram (`300D`) con clasificadores lineales y `MLP`, junto con la red secuencial `LSTM`.

## 04. Transformers y control de sobreajuste (`04_transformers_y_sweetspot/`)

1. `01_transformers_e_hibridos_h1_h4_colab.ipynb`: codificadores congelados, ajuste fino de `MiniLM-L6`, `MiniLM-L12` y `DistilBERT`, y los cuatro bloques híbridos `H1` a `H4`.
2. `02_control_sobreajuste_sweetspot.ipynb`: barrido `Sweet Spot`, ablación de componentes de Fourier (`Re`, `Im`, magnitud y concatenación), pertinencia de pseudoetiquetas y frontera de velocidad en CPU.
3. `03_exportacion_modelos_demo_v5_colab.ipynb`: verificación de los tres motores guardados en `demo/modelo_v5/` y medición de latencia local.

## 05. Operadores espectrales 1D (`05_operadores_espectrales/`)

1. `01_fundamentos_y_diagnostico_espectral.ipynb`: energía en `[PAD]`, retención de energía en `Kc = 64`, fuga de borde y valor predictivo por banda.
2. `02_experimentos_12_variantes_y_fase_b_colab.ipynb`: cribado de `12` variantes (`V0` a `V11`) y validación a `10` pliegues de los cuatro finalistas.
3. `03_fourier_1d_paso_a_paso.ipynb`: recorrido paso a paso de `Fourier FNet 1D (Kc = 64)` sobre la reseña real `idx = 40991`.
4. `04_wavelet_haar_1d.ipynb`: suavizado por pares `Wavelet Haar 1D` con fuga exacta igual a cero en `[PAD]`.
5. `05_dct_ii_1d.ipynb`: representación real con cosenos `DCT-II 1D`.
6. `06_stft_ventana_corta_1d.ipynb`: espectrograma local mediante ventanas cortas `STFT 1D`.
7. `07_fft_ifft_aprendible_1d.ipynb`: perfil aprendido del filtro espectral `FFT + IFFT (V6)`.

## 06. Pasto v2 y transferencia fuera de dominio (`06_pasto_v2_y_ood/`)

1. `01_transferencia_ood_4familias.ipynb`: evaluación sin reentrenar en `4,000` reseñas de cuatro familias agrícolas.
2. `02_pasto_v2_limpieza_contexto_y_piloto_ab.ipynb`: depuración de `57,181` a `52,683` reseñas, ficha de producto y piloto A/B en `Oro 927`.
3. `03_pasto_v2_entrenamiento_v2a_v2b_y_ablacion.ipynb`: contraste de nueve modelos entre `v2a` (desbalanceado) y `v2b` (balanceado `1:1:1`) más la ablación clásica con contexto.

## 07. Estadística, errores y réplicas (`07_estadistica_errores_y_replicas/`)

1. `01_analisis_errores_oro927.ipynb`: origen de los `283` fallos de `Fourier 1D`, acuerdo humano (`3-0` frente a `2-1`) y predicción selectiva.
2. `02_analisis_estadistico_corpus_y_modelos.ipynb`: pruebas KS, Friedman, Nemenyi, ANOVA con Tukey HSD (`alpha = 0.05`) e intervalos Bootstrap al `95%`.
3. `03_replica_semillas_vegetales_125k.ipynb`: avance documentado de la réplica en semillas de vegetales (rama pausada).
