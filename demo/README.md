# Demo local de sentimientos agrícolas (v5.0)

Aplicación local en Gradio y herramienta CLI para clasificar reseñas agrícolas en inglés en `Positivo`, `Neutral` y `Negativo`. Procesa reseñas individuales, archivos HTML guardados de un producto o comparativas de dos a cinco productos con ranking y descarga en CSV (`utf-8-sig`).

La inferencia ocurre en local. La aplicación no consulta a Amazon, ignora el JavaScript del HTML y descarta las estrellas del producto. Si usas los checkpoints neuronales `.pt`, Transformers necesita tener en caché (o descargar la primera vez) la configuración y el tokenizador base de Hugging Face.

## Modelos soportados

El motor `motor_v5.py` carga los modelos del barrido Sweet Spot, entrenados sobre `57,181` pseudoetiquetas del ensamble docente 7B-9B sin incluir el estándar de oro humano:

| Identificador | Modelo | Oro 927 F1 (reajuste) | Oro 492 F1 (reajuste) | Disponibilidad |
|---|---|---:|---:|---|
| `h2_fourier_kc64` | Fourier FNet 1D (`Kc=64, p=0.15`) | 68.18% | 71.82% | Automática si existe `modelo_v5/h2_fourier_kc64_p015.pt` y PyTorch |
| `minilm_l12` | Transformer `MiniLM-L12` (`p=0.25`) | 68.78% | 72.67% | Automática si existe `modelo_v5/minilm_l12_p025.pt` y PyTorch |
| `tfidf_linearsvc` | `TF-IDF + LinearSVC` (`10k, C=0.1`) | 64.21% | 66.57% | Incluido en el repositorio (ejecución inmediata en CPU) |

Si el repositorio se clona sin los checkpoints `.pt` de PyTorch (`44 MB` y `64 MB`), el motor selecciona `tfidf_linearsvc` automáticamente y funciona sin GPU.

## Instalación y ejecución

Desde la raíz del proyecto:

```bash
pip install -r demo/requirements.txt
```

### Interfaz web (Gradio)

```bash
python demo/app.py
```

Abre `http://127.0.0.1:7860` en el navegador. En macOS también puedes ejecutar `./demo/iniciar_demo.command` (o darle doble clic en Finder).

### Línea de comandos (CLI)

```bash
python demo/predecir_cli.py --listar-modelos
python demo/predecir_cli.py \
  --texto "Seeds germinated within a week and filled every bare spot."
python demo/predecir_cli.py \
  --html demo/ejemplos/producto_semillas_a.html --json
```

### Verificación rápida

```bash
python demo/prueba_demo.py
```

## Reglas de interpretación y alcance

El modelo evalúa únicamente el texto de reseñas agrícolas en inglés. Cuando la diferencia entre las dos puntuaciones principales es menor a `0.15`, la predicción se marca para revisión manual (`requiere_revision = True`). En la vista de comparación, cada reseña `Positivo` suma `100` puntos, `Neutral` suma `50` y `Negativo` suma `0`.

## Archivos de la carpeta

| Archivo | Función |
|---|---|
| `motor_v5.py` | Motor multimodelo con carga perezosa de PyTorch y respaldo automático al clasificador lineal |
| `html_amazon.py` | Extractor offline de reseñas desde páginas HTML guardadas de Amazon |
| `app.py` | Cálculo de ranking, exportación CSV e interfaz Gradio |
| `predecir_cli.py` | Herramienta CLI para clasificar texto o archivos HTML desde terminal |
| `entrenar_modelo.py` | Script para reconstruir el respaldo clásico histórico v4.0 (`demo/modelo/tfidf_regresion_logistica.joblib`) |
| `prueba_demo.py` | Verificación del extractor, los modelos activos y las exportaciones |
| `ejemplos/` | Tres páginas HTML compactas en formato Amazon para pruebas locales |
| `modelo_v5/` | Metadatos y clasificador `tfidf_linearsvc_10k_c01.joblib` |
