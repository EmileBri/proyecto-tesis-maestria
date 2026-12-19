# Análisis de sentimiento en reseñas agrícolas con LLMs y mezcla espectral 1D

Proyecto de tesis de la Maestría en Ciencias e Ingeniería de Datos (MCID, Facultad de Ingeniería y Ciencias, Universidad Autónoma de Tamaulipas). El repositorio implementa un pipeline completo de procesamiento de lenguaje natural para clasificar reseñas agrícolas de Amazon en tres clases (`Positivo`, `Neutral` y `Negativo`): pseudoetiquetado masivo mediante un ensamble de modelos de lenguaje grandes (LLMs), anclaje con contexto del producto, destilación hacia arquitecturas compactas con mezcla espectral 1D (`Fourier 1D`, `Wavelet Haar 1D` y `FFT+IFFT Aprendible`), evaluación estricta contra un estándar de oro humano, pruebas fuera de dominio (OOD) y despliegue local por web (Gradio) y CLI.

## Resumen de resultados principales

- **Ensamble docente abierto 7B-9B (`Qwen2.5-7B`, `Llama-3.1-8B`, `Gemma-2-9B`):** alcanza `69.70%` de F1 macro en el Estándar de Oro oficial (`n = 927`) y `73.63%` en la muestra balanceada (`n = 492`), superando por `+9.98 pp` a la heurística de estrellas (`59.72%`) y empatando al mejor modelo comercial evaluado (`73.60%` en `Oro 492`).
- **Anclaje con contexto agronómico del producto:** incorporar título y ficha técnica del producto en el prompt eleva la exactitud del ensamble docente en `Oro 927` de `69.69%` a `72.17%` (`kappa` de `0.525` a `0.554`; unanimidad 3/3 de `74.97%` a `77.35%`) y en la réplica de semillas de vegetales (`n = 5,000`) aumenta la unanimidad de `81.68%` a `84.78%` (`McNemar p = 2.13e-8`).
- **Destilación hacia modelos espectrales 1D:** `Fourier FNet 1D (Kc=64)` logra `68.18%` de F1 macro en `Oro 927` (`-0.10 pp` frente a `MiniLM-L12` con `68.28%`) corriendo `2.17x` más rápido en CPU (`6.85 ms` vs. `14.85 ms` por reseña). En la extensión espectral, `Wavelet Haar 1D` (`0` parámetros extra en el operador) logra fuga exacta de `0.00000` en posiciones de relleno (`[PAD]`) y `69.45%` en ensamble de 10 folds sobre `Oro 927`.
- **Transferencia fuera de dominio (`n = 3,000`, fertilizantes, sustratos y plagas):** `Fourier 1D` obtiene `79.15%` de F1 macro (`+8.38 pp` sobre `TF-IDF + LinearSVC` con `70.77%`, `McNemar p < 1e-22`).

## Arquitectura del pipeline

![Flujo metodológico del proyecto](resultados/figuras/metodologia_pipeline.png)

```mermaid
flowchart LR
    A["Amazon Reviews 2023\n(Pasto 58k + Vegetales 125k + OOD 4k)"] --> B["Limpieza HTML y\nmetadatos de producto"]
    B --> C["Aislamiento estricto\nEstándar de Oro humano\n(927 oficial / 492 bal.)"]
    B --> D["Ensamble docente 7B-9B\nQwen2.5 + Llama 3.1 + Gemma 2\n(logits restringidos + contexto)"]
    D --> E["Pseudoetiquetas\n57k (v1) / 52k (v2) / 108k (veg)"]
    E --> F["Destilación 10-CV\nClásicos, MiniLM, DistilBERT\ny Espectrales 1D"]
    F --> G["Evaluación externa\nOro 927/492 + OOD 4 familias\n+ McNemar / Tukey / Friedman"]
    C -. "Solo prueba externa\n(cero fuga de datos)" .-> G
    F --> H["Inferencia local\nGradio v5.0 + CLI"]
```

## Ingeniería de pipelines con LLMs y control operativo

El proyecto implementa controles concretos para operar LLMs abiertos a escala sin perder trazabilidad ni agotar memoria GPU:

1. **Decodificación restringida por logits del primer token:** en lugar de parsear texto libre propenso a desviaciones de formato, los scripts de inferencia (`codigo/pasto_v2/02_piloto_ab_oro927_colab.py`, `codigo/pasto_v2/03_pseudoetiquetar_52k_con_contexto_colab.py` y `codigo/experimentos/etiquetar_ood_ensamble_7b9b_colab.py`) extraen directamente los logits de los tokens correspondientes a `Positivo`, `Neutral` y `Negativo`, normalizan con `softmax` y registran entropía de Shannon y unanimidad de voto 3/3.
2. **Anclaje contextual (grounding agronómico) para reducir ambigüedad:** en reseñas agrícolas muchas quejas dependen de expectativas del producto (por ejemplo, tolerancia a sombra, mezcla de especies o días de germinación). Los pipelines de `codigo/pasto_v2/` y `codigo/vegetales/` recuperan título y descripción del catálogo (`meta_productos_pasto.csv` y metadatos de `Patio, Lawn and Garden`) y los inyectan como contexto estructurado antes de clasificar.
3. **Mitigación de errores de memoria (OOM) en GPU y ejecución reanudable:** los scripts de etiquetado y ajuste fino (`codigo/pasto_v2/03_pseudoetiquetar_52k_con_contexto_colab.py`, `05_entrenar_transformers_y_espectrales_v2a_v2b_colab.py`, `11b_entrenar_ablation_contexto_colab.py` y `codigo/vegetales/03_pseudoetiquetar_108k_con_contexto_colab.py`) detectan automáticamente la GPU disponible (`A100`, `L4` o `T4`), ajustan el tamaño de lote (`batch size`) y la precisión mixta (`BF16`, `FP16` o cuantización `NF4` de 4 bits con `bitsandbytes`), liberan caché CUDA entre modelos y guardan checkpoints atómicos por bloques para reanudar ante desconexiones.
4. **Enmascaramiento espectral previo a la transformada:** en secuencias cortas rellenadas a `max_len = 128`, los tokens `[PAD]` sin máscara concentran `74.24%` de la energía espectral. Multiplicar las representaciones ocultas por la máscara de atención antes de aplicar `FFT 1D` o `Wavelet Haar 1D` evita contaminación del espectro y estabiliza la convergencia.

![Arquitectura del bloque espectral Fourier 1D](resultados/figuras/arquitectura_fourier_1d.png)

## Resultados experimentales verificados

### 1. Ensamble docente multi-LLM frente a referencias (`Seeds - Grasses`)

| Sistema evaluado | F1 Macro Oro 927 | Exactitud Oro 927 | Kappa Oro 927 | F1 Macro Oro 492 | Fuente |
|---|---:|---:|---:|---:|---|
| Heurística directa de estrellas | 59.72% | - | - | - | `resultados/bloques/` |
| Ensamble local ligero (1.5B-4B) | 62.34% | - | - | 68.90% | `resultados/estandar_oro/` |
| Qwen2.5-7B-Instruct (solo texto) | 67.17% | 68.39% | 0.5023 | 72.55% | `resultados/pasto_v2/02_gate_oro927_492_comparativa_ab.csv` |
| Meta-Llama-3.1-8B-Instruct (solo texto) | 67.48% | 66.56% | 0.4844 | 70.45% | `resultados/pasto_v2/02_gate_oro927_492_comparativa_ab.csv` |
| Gemma-2-9B-It (solo texto) | 69.45% | 69.80% | 0.5227 | 72.50% | `resultados/pasto_v2/02_gate_oro927_492_comparativa_ab.csv` |
| Ensamble 7B-9B v1 (sin contexto) | 69.70% | 69.69% | 0.5252 | 73.63% | `resultados/pasto_v2/02_gate_oro927_492_comparativa_ab.csv` |
| Ensamble 7B-9B v2 (limpio, sin contexto) | 70.79% | 70.44% | 0.5379 | 74.74% | `resultados/pasto_v2/02_gate_oro927_492_comparativa_ab.csv` |
| Ensamble 7B-9B v2 (limpio, con contexto) | 70.30% | 72.17% | 0.5541 | 73.23% | `resultados/pasto_v2/02_gate_oro927_492_comparativa_ab.csv` |

### 2. Modelos destilados: validación 10-CV, estándar de oro humano, OOD y latencia

| Modelo (configuración Sweet Spot 10-CV) | Val 10-CV | Test interno (11,437) | Brecha Tr-Te | Oro 927 F1 | Oro 492 F1 | OOD 3 familias (3,000) | Latencia CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| `TF-IDF + Reg. Logística (25k, C=0.5)` | 78.11% | 78.00% | +7.08 pp | 62.96% | 66.50% | - | - |
| `TF-IDF + LinearSVC (10k, C=0.1)` | 78.73% | 78.95% | +6.96 pp | 63.60% | 66.40% | 70.77% | 1.15 ms |
| `DistilBERT (p=0.30)` | 84.63% | 84.57% | +4.93 pp | 67.02% | 70.79% | - | 19.30 ms |
| `MiniLM-L6 (p=0.20)` | 83.39% | 83.93% | +3.49 pp | 67.59% | 71.61% | - | 8.42 ms |
| `Fourier FNet 1D (Kc=64, p=0.15)` | 83.78% | 84.20% | +4.41 pp | 68.18% | 71.86% | 79.15% | 6.85 ms |
| `MiniLM-L12 (p=0.25)` | 85.03% | 85.16% | +3.50 pp | 68.28% | 72.27% | 80.74% | 14.85 ms |

![Frontera de Pareto: acuerdo humano frente a latencia en CPU](resultados/figuras/pareto_latencia_cpu.png)

### 3. Investigación de variantes espectrales 1D (Fase B, 10 folds sobre MiniLM-L6)

| Variante espectral | Params extra operador | Val 10-CV | Test interno | Oro 927 media | Oro 927 ensamble 10F | Oro 492 media | Fuga en `[PAD]` (MSE) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `V0: MiniLM-L6 Base` | 0 | 84.14% | 84.46% | 67.81% | 68.64% | 71.69% | N/A |
| `V2: Fourier 1D Re(FFT), Kc=64` | 0 | 83.77% | 84.21% | 68.13% | 68.44% | 71.81% | 0.05685 |
| `V9: Wavelet Haar 1D (sin d1)` | 0 | 84.15% | 84.61% | 68.19% | 69.45% | 71.83% | 0.00000 |
| `V6: FFT+IFFT Aprendible (Kc=64)` | 49,152 | 84.10% | 84.54% | 68.47% | 69.47% | 72.17% | 0.03316 (ref. DCT-II) |

![Comparativa visual de variantes espectrales 1D](resultados/figuras/comparativa_variantes_espectrales.png)

### 4. Réplicas controladas (`Pasto v2` y `Semillas de Vegetales 125k`)

- **Pasto v2 (`52,683` reseñas limpias tras depuración y contexto):** se compararon el régimen natural desbalanceado (`v2a`, `37,931` train/fold) y el régimen balanceado 1:1:1 (`v2b`, `8,656` train/fold). El balanceo `v2b` recupera la clase `Neutral` y la transferencia OOD: `MiniLM-L12` (`78.48%` OOD 3k), `Wavelet Haar 1D` (`72.87%` Oro 492 ensamble) y `FFT+IFFT Aprendible` (`73.06%` Oro 492 ensamble).
- **Semillas de vegetales (`125,907` brutas -> `113,867` limpias, `14,986` productos):** se reservaron `5,000` reseñas estratificadas traducidas al español con `facebook/nllb-200-distilled-1.3B` para validación humana en 100 formularios ciegos automatizados (`codigo/vegetales/crear_formularios_google_apps_script.gs`), y se pseudoetiquetaron `108,867` reseñas con el ensamble 7B-9B (`93.40%` acuerdo directo Qwen/Llama y `100%` de los `7,181` desacuerdos resueltos por Gemma-2-9B).

![Comparativa Pasto v1 frente a Pasto v2a y v2b](resultados/figuras/comparativa_pasto_v1_vs_v2.png)

## Decisiones técnicas y limitaciones conocidas

- **Por qué un ensamble abierto 7B-9B con logits restringidos:** frente a APIs propietarias o modelos de 32B cuantizados, combinar tres arquitecturas distintas (`Qwen2.5`, `Llama 3.1`, `Gemma 2`) mediante votación mayoritaria sobre logits exactos redujo la varianza, eliminó errores de formato y permitió auditar la incertidumbre de cada predicción a costo marginal cero en Colab GPU.
- **El contexto ayuda al docente LLM, pero degrada al estudiante léxico:** en la ablación de entrada (`codigo/pasto_v2/11a_preparar_bundle_contexto_y_svc.py`), concatenar la ficha del producto al texto de `TF-IDF + LinearSVC` bajó el F1 en `Oro 927` de `61.75%` a `58.27%` (`v2a`) porque el vocabulario técnico del producto diluye los términos de polaridad.
- **Techo de acuerdo humano en `Neutral`:** el acuerdo medio entre anotadores humanos en el estándar de oro es `76.09%`, concentrándose los desacuerdos en reseñas mixtas o breves; la predicción selectiva por margen de confianza eleva la exactitud de `Fourier 1D` de `69.47%` a `77.66%` al retener el `70%` de casos con mayor certeza.
- **Alcance y pesos binarios:** los modelos están calibrados para reseñas agrícolas en inglés. Los checkpoints `.pt` de PyTorch (`44 MB` y `64 MB`) no se almacenan en Git; la demo y la CLI funcionan de inmediato con el modelo `TF-IDF + LinearSVC` incluido y habilitan automáticamente `Fourier FNet 1D` y `MiniLM-L12` cuando los pesos `.pt` están presentes en `codigo/demo_sentimientos_agricolas/modelo_v5/`.

## Inicio rápido

### 1. Instalación

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Para ejecutar notebooks o scripts que descarguen modelos restringidos de Hugging Face (`Llama-3.1-8B` o `Gemma-2-9B`), copia `.env.example` a `.env` y define `HF_TOKEN`.

### 2. Prueba rápida por línea de comandos (CLI)

```bash
# Listar modelos disponibles localmente
python codigo/demo_sentimientos_agricolas/predecir_cli.py --listar-modelos

# Clasificar una reseña individual
python codigo/demo_sentimientos_agricolas/predecir_cli.py \
  --texto "The grass seed sprouted in five days and covered every bare patch."

# Clasificar un archivo HTML de ejemplo en formato JSON
python codigo/demo_sentimientos_agricolas/predecir_cli.py \
  --html codigo/demo_sentimientos_agricolas/ejemplos/producto_semillas_a.html --json
```

### 3. Interfaz web interactiva (Gradio)

```bash
python codigo/demo_sentimientos_agricolas/app.py
```

### 4. Verificación automatizada (pruebas offline)

```bash
python -m unittest discover -s tests -v
python codigo/demo_sentimientos_agricolas/prueba_demo.py
```

## Estructura del repositorio

| Carpeta | Contenido |
|---|---|
| `codigo/` | Pipelines multi-LLM, experimentos (`Sweet Spot`, OOD, bloques 1-6, `pasto_v2`, `vegetales`), análisis estadístico y demo web/CLI |
| `notebooks/` | Cuadernos reproducibles (`01_etiquetado` a `09_comparativa_pasto_v2`), incluyendo notebooks paso a paso de operadores espectrales 1D |
| `datos/` | Fuentes curadas del estándar de oro, metadatos de productos y particiones de `pasto_v2` |
| `resultados/` | Métricas consolidadas en CSV/JSON, pruebas estadísticas (McNemar, Wilcoxon, Tukey HSD, Friedman) y figuras principales |
| `documentos/` | Manuscrito académico LaTeX (`articulo_springer/`), protocolo de anotación humana y notas metodológicas |
| `tests/` | Pruebas unitarias y de integridad offline (motor de inferencia, CLI, estándar de oro 927/492 e invariantes espectrales) |

Consulta [`ESTRUCTURA_PROYECTO.md`](ESTRUCTURA_PROYECTO.md) para el mapa detallado de rutas y scripts.

## Autor

**Hugo Emiliano Vargas Briones**  
Maestría en Ciencias e Ingeniería de Datos  
Facultad de Ingeniería y Ciencias, Universidad Autónoma de Tamaulipas (FIC-UAT)
