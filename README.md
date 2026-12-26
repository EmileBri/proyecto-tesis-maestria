# Análisis de sentimiento en reseñas agrícolas con LLMs y mezcla espectral 1D

Proyecto de tesis de la Maestría en Ciencias e Ingeniería de Datos (MCID, Facultad de Ingeniería y Ciencias, Universidad Autónoma de Tamaulipas). El sistema clasifica reseñas agrícolas de Amazon en `Positivo`, `Neutral` y `Negativo`. Combina pseudoetiquetado masivo con un ensamble de modelos de lenguaje grandes (LLMs), anclaje con metadatos del producto, destilación hacia modelos compactos con mezcla espectral 1D (`Fourier 1D`, `Wavelet Haar 1D` y `FFT+IFFT Aprendible`), evaluación contra un estándar de oro humano, pruebas fuera de dominio (OOD) y ejecución local con Gradio y CLI. Todo el flujo experimental vive en `24` cuadernos Jupyter auto-contenidos dentro de `notebooks/`.

Licencia: [MIT](LICENSE).

## Resultados principales

El ensamble docente abierto 7B-9B (`Qwen2.5-7B`, `Llama-3.1-8B` y `Gemma-2-9B`) obtiene `69.70%` de F1 macro en el Estándar de Oro oficial (`n = 927`) y `73.63%` en la muestra balanceada (`n = 492`). Supera por `+9.98 pp` a la regla directa de estrellas (`59.72%`) y empata al mejor modelo comercial evaluado (`73.60%` en `Oro 492`).

Al comparar `v1` original sin contexto frente a `v2` depurado con título y ficha técnica del producto (`02_gate_oro927_492_comparativa_ab.csv`), la exactitud del ensamble docente en `Oro 927` sube de `69.69%` a `72.17%` (`kappa` de `0.525` a `0.554`; unanimidad 3/3 de `74.97%` a `77.35%`; `McNemar p = 0.0469`). Aislado dentro de `v2` depurado (`sin contexto` frente a `con contexto`), la exactitud pasa de `70.44%` a `72.17%` (`McNemar p = 0.1949`), mientras el F1 macro varía de `70.79%` a `70.30%`. En la réplica de semillas de vegetales (`n = 5,000`), añadir el contexto eleva la unanimidad de `81.68%` a `84.78%` (`McNemar p = 2.13e-8`).

En destilación, `Fourier FNet 1D (Kc=64)` alcanza `68.18%` de F1 macro en `Oro 927` (`-0.10 pp` frente a `MiniLM-L12`, con `68.28%`), pero infiere `2.17x` más rápido en CPU (`6.85 ms` frente a `14.85 ms` por reseña). En la extensión de operadores espectrales, `Wavelet Haar 1D` (`0` parámetros adicionales en el operador) logra fuga exacta de `0.00000` en posiciones de relleno (`[PAD]`) y `69.45%` en ensamble de 10 pliegues sobre `Oro 927`.

En transferencia fuera de dominio (`n = 3,000`, sobre fertilizantes, sustratos y plagas), `Fourier 1D` alcanza `79.15%` de F1 macro, `+8.38 pp` arriba de `TF-IDF + LinearSVC` (`70.77%`, `McNemar p < 1e-22`).

## Arquitectura del pipeline

![Flujo metodológico del proyecto](resultados/00_figuras/metodologia_pipeline.png)

```mermaid
flowchart LR
    A["Amazon Reviews 2023<br/>(Pasto 58k + Vegetales 125k + OOD 4k)"] --> B["Limpieza HTML y<br/>metadatos de producto"]
    B --> C["Aislamiento<br/>Estándar de Oro humano<br/>(927 oficial / 492 bal.)"]
    B --> D["Ensamble docente 7B-9B<br/>Qwen2.5 + Llama 3.1 + Gemma 2<br/>(logits restringidos + contexto)"]
    D --> E["Pseudoetiquetas<br/>57k (v1) / 52k (v2) / 108k (veg)"]
    E --> F["Destilación 10-CV<br/>Clásicos, MiniLM, DistilBERT<br/>y Espectrales 1D"]
    F --> G["Evaluación externa<br/>Oro 927/492 + OOD 4 familias<br/>+ McNemar / Tukey / Friedman"]
    C -. "Solo prueba externa<br/>(cero fuga de datos)" .-> G
    F --> H["Inferencia local<br/>Gradio v5.0 + CLI (demo/)"]
```

## Diseño técnico de LLMs y operadores espectrales

### Decodificación restringida por logits del primer token

Los cuadernos `notebooks/02_etiquetado_llm/01_comparativa_llms_anotadores.ipynb` y `notebooks/02_etiquetado_llm/02_pseudoetiquetado_masivo_57k_colab.ipynb` leen los logits del primer token correspondientes a `Positivo`, `Neutral` y `Negativo`, normalizan con `softmax` y guardan la entropía junto con el voto 3/3. Así se evitan respuestas fuera de formato y cada etiqueta conserva una medida explícita de incertidumbre.

### Anclaje con metadatos del producto

Muchas quejas en reseñas agrícolas dependen de las especificaciones del producto, como tolerancia a sombra, mezcla de especies o días de germinación. Los cuadernos de `notebooks/06_pasto_v2_y_ood/` y `notebooks/07_estadistica_errores_y_replicas/03_replica_semillas_vegetales_125k.ipynb` consultan el título y la descripción del catálogo y los añaden como contexto antes de clasificar la reseña.

### Enmascaramiento previo a la transformada espectral

En secuencias cortas rellenadas a `max_len = 128`, una muestra de `200` reseñas reales de desarrollo con `all-MiniLM-L6-v2` congelado concentra `63.29%` de su energía en posiciones `[PAD]` cuando no se aplica máscara previa ([nb1_energia_pad_sin_mascara.csv](resultados/04_espectrales/nb1_energia_pad_sin_mascara.csv)). Multiplicar las representaciones ocultas por la máscara de atención antes de calcular `FFT 1D` o `Wavelet Haar 1D` reduce esa energía espuria a `0.00%` y estabiliza el entrenamiento.

![Arquitectura del bloque espectral Fourier 1D](resultados/00_figuras/arquitectura_fourier_1d.png)

## Resultados experimentales verificados

### 1. Ensamble docente multi-LLM frente a referencias (`Seeds - Grasses`)

| Sistema evaluado | F1 Macro Oro 927 | Exactitud Oro 927 | Kappa Oro 927 | F1 Macro Oro 492 | Fuente |
|---|---:|---:|---:|---:|---|
| Heurística directa de estrellas | 59.72% | 67.85% | 0.4193 | 58.42% | `resultados/06_estadistica/nb2_ic95_bootstrap_oro927_492.csv` |
| Ensamble local ligero (1.5B-4B) | 62.34% | 62.89% | 0.4453 | 68.93% | `resultados/01_estandar_oro/` y `resultados/06_estadistica/` |
| Qwen2.5-7B-Instruct (solo texto) | 67.17% | 68.39% | 0.5023 | 72.55% | `resultados/05_pasto_v2/02_gate_oro927_492_comparativa_ab.csv` |
| Meta-Llama-3.1-8B-Instruct (solo texto) | 67.48% | 66.56% | 0.4844 | 70.45% | `resultados/05_pasto_v2/02_gate_oro927_492_comparativa_ab.csv` |
| Gemma-2-9B-It (solo texto) | 69.45% | 69.80% | 0.5227 | 72.50% | `resultados/05_pasto_v2/02_gate_oro927_492_comparativa_ab.csv` |
| Ensamble 7B-9B v1 (sin contexto) | 69.70% | 69.69% | 0.5252 | 73.63% | `resultados/05_pasto_v2/02_gate_oro927_492_comparativa_ab.csv` |
| Ensamble 7B-9B v2 (limpio, sin contexto) | 70.79% | 70.44% | 0.5379 | 74.74% | `resultados/05_pasto_v2/02_gate_oro927_492_comparativa_ab.csv` |
| Ensamble 7B-9B v2 (limpio, con contexto) | 70.30% | 72.17% | 0.5541 | 73.23% | `resultados/05_pasto_v2/02_gate_oro927_492_comparativa_ab.csv` |

### 2. Modelos destilados: validación 10-CV, estándar de oro humano, OOD y latencia

| Modelo (configuración Sweet Spot 10-CV) | Val 10-CV | Test interno (11,437) | Brecha Tr-Te | Oro 927 F1 | Oro 492 F1 | OOD 3 familias (3,000) | Latencia CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| `TF-IDF + Reg. Logística (25k, C=0.5)` | 78.11% | 78.00% | +7.08 pp | 62.96% | 66.50% | - | - |
| `TF-IDF + LinearSVC (10k, C=0.1)` | 78.73% | 78.95% | +6.96 pp | 63.60% | 66.40% | 70.77% | 1.15 ms |
| `DistilBERT (p=0.30)` | 84.63% | 84.57% | +4.93 pp | 67.02% | 70.79% | - | 19.30 ms |
| `MiniLM-L6 (p=0.20)` | 83.39% | 83.93% | +3.49 pp | 67.59% | 71.61% | - | 8.42 ms |
| `Fourier FNet 1D (Kc=64, p=0.15)` | 83.78% | 84.20% | +4.41 pp | 68.18% | 71.86% | 79.15% | 6.85 ms |
| `MiniLM-L12 (p=0.25)` | 85.03% | 85.16% | +3.50 pp | 68.28% | 72.27% | 80.74% | 14.85 ms |

Nota de hardware: las latencias de CPU (`6.85 ms` y `14.85 ms`) corresponden al equipo local de benchmark, mientras que la Fase B espectral en CPU de Colab registró `18.28 ms` para `MiniLM-L6`.

![Frontera de Pareto: acuerdo humano frente a latencia en CPU](resultados/00_figuras/pareto_latencia_cpu.png)

### 3. Investigación de variantes espectrales 1D (Fase B, 10 pliegues sobre MiniLM-L6)

| Variante espectral | Params extra operador | Val 10-CV | Test interno | Oro 927 media | Oro 927 ensamble 10F | Oro 492 media | Fuga en `[PAD]` (MSE) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `V0: MiniLM-L6 Base` | 0 | 84.14% | 84.46% | 67.81% | 68.64% | 71.69% | Sin dato |
| `V2: Fourier 1D Re(FFT), Kc=64` | 0 | 83.77% | 84.21% | 68.13% | 68.44% | 71.81% | 0.05685 (ref. FFT k<32) |
| `V9: Wavelet Haar 1D (sin d1)` | 0 | 84.15% | 84.61% | 68.19% | 69.45% | 71.83% | 0.00000 |
| `V6: FFT+IFFT Aprendible (Kc=64)` | 49,152 | 84.10% | 84.54% | 68.47% | 69.47% | 72.17% | Sin dato (ref. DCT-II Kc=64: 0.03316) |

![Comparativa visual de variantes espectrales 1D](resultados/00_figuras/comparativa_variantes_espectrales.png)

### 4. Réplicas controladas (`Pasto v2` y `Semillas de Vegetales 125k`)

En `Pasto v2` (`52,683` reseñas depuradas con metadatos de producto) se contrastaron el régimen natural desbalanceado (`v2a`, `37,931 a 37,932` train/pliegue) y el régimen balanceado 1:1:1 (`v2b`, `8,655 a 8,658` train/pliegue, según el pliegue). El balanceo `v2b` recupera la clase `Neutral` y la transferencia OOD: `MiniLM-L12` llega a `78.48%` en OOD 3k, `Wavelet Haar 1D` a `72.87%` en `Oro 492` (ensamble) y `FFT+IFFT Aprendible` a `73.06%`.

En semillas de vegetales (`125,907` reseñas brutas depuradas a `113,867`, con `14,986` productos) se apartaron `5,000` reseñas estratificadas, traducidas al español con `facebook/nllb-200-distilled-1.3B` y preparadas para 100 formularios ciegos automatizados (`documentos/04_protocolo/formularios_vegetales_apps_script.gs`). Las `108,867` reseñas restantes avanzaron con el ensamble 7B-9B, con `93.40%` de acuerdo directo entre Qwen y Llama y `7,181` desacuerdos resueltos por Gemma-2-9B.

![Comparativa Pasto v1 frente a Pasto v2a y v2b](resultados/00_figuras/comparativa_pasto_v1_vs_v2.png)

## Decisiones técnicas y limitaciones conocidas

Combinar tres modelos abiertos de 7B a 9B (`Qwen2.5`, `Llama 3.1` y `Gemma 2`) por voto mayoritario sobre logits redujo la varianza respecto al bloque cuantizado de 27B-32B (`64.69%`) y permitió correr las pruebas en Colab GPU sin costo por token.

Añadir la ficha del producto ayuda al docente LLM, pero perjudica al estudiante léxico. En la ablación controlada de `resultados/05_pasto_v2/07_ablation_ctx_clasico_resumen.csv`, concatenar metadatos a la entrada de `TF-IDF + LinearSVC` bajó el F1 de ensamble en `Oro 927` de `59.72%` a `58.27%` (`-1.45 pp` en `v2a`), ya que el vocabulario técnico del catálogo diluye los términos de polaridad. En `06_tabla_maestra_v1_vs_v2a_vs_v2b.csv`, la corrida independiente sin ficha (`v2a_desbalanceada`) alcanza `61.75%`.

El acuerdo promedio entre anotadores humanos en el estándar de oro es `76.09%`, con la mayoría de los desacuerdos en reseñas mixtas o breves de la clase `Neutral`. Al aplicar predicción selectiva por margen de confianza sobre el `70%` de casos con mayor certeza, la exactitud de `Fourier 1D` sube de `69.47%` a `77.66%`. Los formularios humanos mostraron inglés y español mientras los modelos evalúan solo inglés, y las exclusiones por `[texto original no disponible]` no fueron aleatorias.

Los modelos están entrenados para reseñas agrícolas en inglés. Los pesos binarios `.pt` de PyTorch (`44 MB` y `64 MB`) quedan fuera de Git; la demo y la CLI operan de inmediato con el clasificador `TF-IDF + LinearSVC` incluido y activan `Fourier FNet 1D` y `MiniLM-L12` cuando los archivos `.pt` están en `demo/modelo_v5/`.

## Inicio rápido

### 1. Instalación

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Para ejecutar cuadernos que descarguen modelos restringidos de Hugging Face (`Llama-3.1-8B` o `Gemma-2-9B`), copia `.env.example` a `.env` y define `HF_TOKEN`.

### 2. Abrir el flujo completo en Jupyter

```bash
jupyter lab notebooks/00_inicio_y_demo.ipynb
```

### 3. Prueba rápida por línea de comandos (CLI)

```bash
python demo/predecir_cli.py --listar-modelos
python demo/predecir_cli.py \
  --texto "The grass seed sprouted in five days and covered every bare patch."
python demo/predecir_cli.py \
  --html demo/ejemplos/producto_semillas_a.html --json
```

### 4. Interfaz web interactiva (Gradio)

```bash
python demo/app.py
```

### 5. Verificación automatizada (pruebas offline)

```bash
python -m unittest discover -s tests -v
python demo/prueba_demo.py
```

## Estructura del repositorio

| Carpeta | Contenido |
|---|---|
| `notebooks/` | `24` cuadernos Jupyter auto-contenidos organizados en siete etapas, más `00_inicio_y_demo.ipynb` |
| `demo/` | Aplicación web Gradio, motor `motor_v5.py`, herramienta CLI, ejemplos HTML y modelo lineal incluido |
| `datos/` | Fuentes curadas del estándar de oro, metadatos de productos y particiones |
| `resultados/` | Métricas consolidadas en CSV y JSON, pruebas estadísticas y figuras |
| `documentos/` | Manuscrito académico LaTeX (`02_articulo_springer/`), protocolo de anotación, prompts y plantillas Apps Script |
| `tests/` | Pruebas offline de inferencia, CLI, integridad del estándar de oro, operadores espectrales y cuadernos |

Consulta [ESTRUCTURA_PROYECTO.md](ESTRUCTURA_PROYECTO.md) y [notebooks/README.md](notebooks/README.md) para el mapa completo de rutas.

## Autor

Hugo Emiliano Vargas Briones, Maestría en Ciencias e Ingeniería de Datos, Facultad de Ingeniería y Ciencias, Universidad Autónoma de Tamaulipas (FIC-UAT).
