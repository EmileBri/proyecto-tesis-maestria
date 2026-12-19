# Análisis de sentimiento en reseñas agrícolas con LLMs y mezcla espectral 1D

Proyecto de tesis de la Maestría en Ciencias e Ingeniería de Datos (MCID, Facultad de Ingeniería y Ciencias, Universidad Autónoma de Tamaulipas). El sistema clasifica reseñas agrícolas de Amazon en `Positivo`, `Neutral` y `Negativo`. Combina pseudoetiquetado masivo con un ensamble de modelos de lenguaje grandes (LLMs), anclaje con metadatos del producto, destilación hacia arquitecturas compactas con mezcla espectral 1D (`Fourier 1D`, `Wavelet Haar 1D` y `FFT+IFFT Aprendible`), validación contra un estándar de oro humano, pruebas fuera de dominio (OOD) y ejecución local mediante Gradio y CLI.

## Resultados principales

El ensamble docente abierto 7B-9B (`Qwen2.5-7B`, `Llama-3.1-8B` y `Gemma-2-9B`) obtiene `69.70%` de F1 macro en el Estándar de Oro oficial (`n = 927`) y `73.63%` en la muestra balanceada (`n = 492`). Supera por `+9.98 pp` a la heurística directa de estrellas (`59.72%`) y empata al mejor modelo comercial evaluado (`73.60%` en `Oro 492`).

Al añadir el título y la ficha técnica del producto al prompt, la exactitud del ensamble docente en `Oro 927` sube de `69.69%` a `72.17%` (`kappa` de `0.525` a `0.554`; unanimidad 3/3 de `74.97%` a `77.35%`). En la réplica de semillas de vegetales (`n = 5,000`), el mismo contexto eleva la unanimidad de `81.68%` a `84.78%` (`McNemar p = 2.13e-8`).

En destilación, `Fourier FNet 1D (Kc=64)` alcanza `68.18%` de F1 macro en `Oro 927` (`-0.10 pp` respecto a `MiniLM-L12`, con `68.28%`), pero infiere `2.17x` más rápido en CPU (`6.85 ms` frente a `14.85 ms` por reseña). En la extensión de operadores espectrales, `Wavelet Haar 1D` (`0` parámetros adicionales en el operador) logra fuga exacta de `0.00000` en posiciones de relleno (`[PAD]`) y `69.45%` en ensamble de 10 folds sobre `Oro 927`.

En transferencia fuera de dominio (`n = 3,000`, sobre fertilizantes, sustratos y plagas), `Fourier 1D` alcanza `79.15%` de F1 macro, `+8.38 pp` arriba de `TF-IDF + LinearSVC` (`70.77%`, `McNemar p < 1e-22`).

## Arquitectura del pipeline

![Flujo metodológico del proyecto](resultados/figuras/metodologia_pipeline.png)

```mermaid
flowchart LR
    A["Amazon Reviews 2023<br/>(Pasto 58k + Vegetales 125k + OOD 4k)"] --> B["Limpieza HTML y<br/>metadatos de producto"]
    B --> C["Aislamiento<br/>Estándar de Oro humano<br/>(927 oficial / 492 bal.)"]
    B --> D["Ensamble docente 7B-9B<br/>Qwen2.5 + Llama 3.1 + Gemma 2<br/>(logits restringidos + contexto)"]
    D --> E["Pseudoetiquetas<br/>57k (v1) / 52k (v2) / 108k (veg)"]
    E --> F["Destilación 10-CV<br/>Clásicos, MiniLM, DistilBERT<br/>y Espectrales 1D"]
    F --> G["Evaluación externa<br/>Oro 927/492 + OOD 4 familias<br/>+ McNemar / Tukey / Friedman"]
    C -. "Solo prueba externa<br/>(cero fuga de datos)" .-> G
    F --> H["Inferencia local<br/>Gradio v5.0 + CLI"]
```

## Control operativo de LLMs y operadores espectrales

### Decodificación restringida por logits del primer token

Los scripts de inferencia (`codigo/pasto_v2/02_piloto_ab_oro927_colab.py`, `codigo/pasto_v2/03_pseudoetiquetar_52k_con_contexto_colab.py` y `codigo/experimentos/etiquetar_ood_ensamble_7b9b_colab.py`) leen directamente los logits del primer token correspondientes a `Positivo`, `Neutral` y `Negativo`, normalizan con `softmax` y guardan la entropía de Shannon junto con la unanimidad de voto 3/3. Así se evitan respuestas fuera de formato y cada etiqueta conserva una medida explícita de incertidumbre.

### Anclaje con metadatos del producto

Muchas quejas en reseñas agrícolas dependen de las especificaciones del producto, como tolerancia a sombra, mezcla de especies o días de germinación. Los pipelines de `codigo/pasto_v2/` y `codigo/vegetales/` consultan el título y la descripción del catálogo (`meta_productos_pasto.csv` y metadatos de `Patio, Lawn and Garden`) y los inyectan como contexto estructurado antes de clasificar la reseña.

### Prevención de errores de memoria GPU (OOM) y ejecución reanudable

Los scripts de pseudoetiquetado y ajuste fino (`codigo/pasto_v2/03_pseudoetiquetar_52k_con_contexto_colab.py`, `05_entrenar_transformers_y_espectrales_v2a_v2b_colab.py`, `11b_entrenar_ablation_contexto_colab.py` y `codigo/vegetales/03_pseudoetiquetar_108k_con_contexto_colab.py`) detectan la GPU asignada (`A100`, `L4` o `T4`), ajustan el tamaño de lote (`batch size`) y el tipo numérico (`BF16`, `FP16` o cuantización `NF4` de 4 bits con `bitsandbytes`), liberan caché CUDA entre modelos y guardan checkpoints atómicos por bloques para retomar corridas tras desconexiones.

### Enmascaramiento previo a la transformada espectral

En secuencias cortas rellenadas a `max_len = 128`, los tokens `[PAD]` sin máscara concentran `74.24%` de la energía espectral. Multiplicar las representaciones ocultas por la máscara de atención antes de calcular `FFT 1D` o `Wavelet Haar 1D` elimina ese ruido y estabiliza el entrenamiento.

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

En `Pasto v2` (`52,683` reseñas depuradas con metadatos de producto) se contrastaron el régimen natural desbalanceado (`v2a`, `37,931` train/fold) y el régimen balanceado 1:1:1 (`v2b`, `8,656` train/fold). El balanceo `v2b` recupera la clase `Neutral` y la transferencia OOD: `MiniLM-L12` llega a `78.48%` en OOD 3k, `Wavelet Haar 1D` a `72.87%` en `Oro 492` (ensamble) y `FFT+IFFT Aprendible` a `73.06%`.

En semillas de vegetales (`125,907` reseñas brutas depuradas a `113,867`, con `14,986` productos) se apartaron `5,000` reseñas estratificadas, traducidas al español con `facebook/nllb-200-distilled-1.3B` y distribuidas en 100 formularios ciegos automatizados (`codigo/vegetales/crear_formularios_google_apps_script.gs`). Las `108,867` reseñas restantes fueron pseudoetiquetadas por el ensamble 7B-9B, con `93.40%` de acuerdo directo entre Qwen y Llama y `100%` de los `7,181` desacuerdos resueltos por Gemma-2-9B.

![Comparativa Pasto v1 frente a Pasto v2a y v2b](resultados/figuras/comparativa_pasto_v1_vs_v2.png)

## Decisiones técnicas y limitaciones conocidas

Combinar tres modelos abiertos de 7B a 9B (`Qwen2.5`, `Llama 3.1` y `Gemma 2`) mediante votación mayoritaria sobre logits redujo la varianza respecto a modelos individuales de 27B-32B cuantizados (`64.69%`) y permitió correr las corridas completas en Colab GPU sin costo por token.

Inyectar la ficha del producto mejora al docente LLM, pero perjudica al estudiante léxico. En la ablación `codigo/pasto_v2/11a_preparar_bundle_contexto_y_svc.py`, concatenar metadatos a la entrada de `TF-IDF + LinearSVC` bajó el F1 en `Oro 927` de `61.75%` a `58.27%` (`v2a`), ya que el vocabulario técnico del producto diluye los términos de polaridad.

El acuerdo promedio entre anotadores humanos en el estándar de oro es `76.09%`, con la mayoría de los desacuerdos en reseñas mixtas o breves de la clase `Neutral`. Al aplicar predicción selectiva por margen de confianza sobre el `70%` de casos con mayor certeza, la exactitud de `Fourier 1D` sube de `69.47%` a `77.66%`.

Los modelos están entrenados para reseñas agrícolas en inglés. Los pesos binarios `.pt` de PyTorch (`44 MB` y `64 MB`) quedan fuera de Git; la demo y la CLI operan de inmediato con el clasificador `TF-IDF + LinearSVC` incluido y activan `Fourier FNet 1D` y `MiniLM-L12` en cuanto los archivos `.pt` están en `codigo/demo_sentimientos_agricolas/modelo_v5/`.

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
| `notebooks/` | Cuadernos reproducibles (`01_etiquetado` a `09_comparativa_pasto_v2`), incluidos los notebooks paso a paso de operadores espectrales 1D |
| `datos/` | Fuentes curadas del estándar de oro, metadatos de productos y particiones de `pasto_v2` |
| `resultados/` | Métricas consolidadas en CSV/JSON, pruebas estadísticas (McNemar, Wilcoxon, Tukey HSD, Friedman) y figuras |
| `documentos/` | Manuscrito académico LaTeX (`articulo_springer/`), protocolo de anotación humana y notas metodológicas |
| `tests/` | Pruebas unitarias y de integridad offline (motor de inferencia, CLI, estándar de oro 927/492 e invariantes espectrales) |

Consulta [`ESTRUCTURA_PROYECTO.md`](ESTRUCTURA_PROYECTO.md) para el mapa detallado de rutas y scripts.

## Autor

**Hugo Emiliano Vargas Briones**  
Maestría en Ciencias e Ingeniería de Datos  
Facultad de Ingeniería y Ciencias, Universidad Autónoma de Tamaulipas (FIC-UAT)
