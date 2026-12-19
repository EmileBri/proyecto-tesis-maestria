# Demo local de sentimientos agrícolas (v5.0)

Aplicación local en Gradio y utilidad CLI para clasificar reseñas agrícolas en inglés en tres clases (`Positivo`, `Neutral` y `Negativo`). Permite analizar una reseña individual, procesar una página HTML guardada de un producto o comparar entre dos y cinco productos generando ranking y exportación en CSV (`utf-8-sig`).

La aplicación trabaja completamente en local: no realiza peticiones a Amazon, no ejecuta JavaScript del HTML y no utiliza las estrellas del producto como característica de entrada.

## Modelos soportados

El motor `motor_v5.py` soporta los tres modelos vigentes del barrido Sweet Spot (entrenados con `57,181` pseudoetiquetas del ensamble docente 7B-9B, sin fuga del estándar de oro humano):

| Clave | Modelo | Oro 927 F1 (reajuste) | Oro 492 F1 (reajuste) | Disponibilidad |
|---|---|---:|---:|---|
| `h2_fourier_kc64` | Fourier FNet 1D (`Kc=64, p=0.15`) | 68.18% | 71.82% | Automática si existe `modelo_v5/h2_fourier_kc64_p015.pt` y PyTorch |
| `minilm_l12` | Transformer `MiniLM-L12` (`p=0.25`) | 68.67% | 72.67% | Automática si existe `modelo_v5/minilm_l12_p025.pt` y PyTorch |
| `tfidf_linearsvc` | `TF-IDF + LinearSVC` (`10k, C=0.1`) | 64.21% | 66.57% | Incluido en el repositorio (ejecución inmediata en CPU) |

Si se clona el repositorio sin descargar los checkpoints `.pt` de PyTorch (`44 MB` y `64 MB`), el motor selecciona automáticamente `tfidf_linearsvc` sin fallos ni dependencias de GPU.

## Instalación y ejecución

Desde la raíz del proyecto:

```bash
pip install -r codigo/demo_sentimientos_agricolas/requirements.txt
```

### Interfaz web (Gradio)

```bash
python codigo/demo_sentimientos_agricolas/app.py
```

Abre `http://127.0.0.1:7860` en el navegador. En macOS también puedes usar `iniciar_demo.command`.

### Línea de comandos (CLI)

```bash
# Ver modelos detectados en el entorno actual
python codigo/demo_sentimientos_agricolas/predecir_cli.py --listar-modelos

# Clasificar una reseña directamente
python codigo/demo_sentimientos_agricolas/predecir_cli.py \
  --texto "Seeds germinated within a week and filled every bare spot."

# Analizar un HTML de ejemplo con salida JSON
python codigo/demo_sentimientos_agricolas/predecir_cli.py \
  --html codigo/demo_sentimientos_agricolas/ejemplos/producto_semillas_a.html --json
```

### Verificación rápida

```bash
python codigo/demo_sentimientos_agricolas/prueba_demo.py
```

## Reglas de interpretación y alcance

- El modelo evalúa únicamente el texto de reseñas agrícolas en inglés.
- Cuando la diferencia entre las dos puntuaciones principales es menor a `0.15`, la predicción se marca para revisión manual (`requiere_revision = True`).
- En la vista de comparación, cada reseña `Positivo` aporta `100` puntos, `Neutral` aporta `50` y `Negativo` aporta `0`. El promedio resume solo las reseñas visibles en el HTML cargado.

## Archivos de la carpeta

- `motor_v5.py`: motor multimodelo con carga perezosa de PyTorch y respaldo automático al clasificador lineal.
- `app.py`: extractor HTML de reseñas, cálculo de ranking, exportación CSV e interfaz Gradio.
- `predecir_cli.py`: herramienta CLI para clasificar texto o archivos HTML desde terminal.
- `entrenar_modelo.py`: script para reconstruir el clasificador base desde el corpus de tesis.
- `prueba_demo.py`: prueba integral del extractor, los modelos activos y las exportaciones.
- `ejemplos/`: tres páginas HTML compactas en formato Amazon para probar clasificación y ranking en cualquier sistema operativo.
- `modelo_v5/`: metadatos y clasificador `tfidf_linearsvc_10k_c01.joblib`.
