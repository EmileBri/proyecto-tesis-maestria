# Etiquetas de LLMs de vanguardia

Esta carpeta conserva las predicciones de LLMs comerciales de frontera para las 999 reseñas seleccionadas. La ejecución usa `datos/estandar_oro/entradas_formularios/resenas_en_999.csv` y el prompt de `codigo/etiquetado/prompt_etiquetado_vanguardia.md`.

Sirven como **techo de referencia**: qué tan lejos está el ensamble local (Qwen2.5-1.5b + Gemma2-2b + Phi4-mini, corriendo en Ollama) de un modelo de frontera en la misma tarea, medido contra el mismo gold standard humano.

Los archivos comerciales cubren las 999 reseñas. La comparación oficial usa los 927 casos con voto humano final, voto local y texto utilizable. El análisis balanceado usa 492 reseñas, 164 por clase, con semilla 42.

## Archivos

| Archivo | Fecha | Versión del modelo | Positivo | Neutral | Negativo |
|---|---|---|---|---|---|
| `claude_999.csv` | 2026-07-15 | Claude Sonnet 5; esfuerzo Medium; pensamiento para tareas complejas activo | 520 | 227 | 252 |
| `chatgpt_999.csv` | 2026-08-03 | GPT-5.6 Sol, razonamiento Medium | 536 | 229 | 234 |

Las dos corridas de vanguardia ya tienen modelo y configuración registrados. En Claude,
la opción de pensamiento para tareas complejas estaba activa; en GPT-5.6 Sol se utilizó
razonamiento Medium.

## Formato

Columnas tal como las devolvió el LLM, sin tocar: `idx`, `text`, `etiqueta_humano`, `notas_humano`.

`etiqueta_humano` **no contiene etiquetas humanas**. Es el nombre que traía la plantilla de anotación y se conservó para no alterar el archivo original. El notebook la renombra al cargarla. `notas_humano` va vacía.

Verificado contra `resultados/estandar_oro/comparacion_estandar_oro.csv`: los 999 `idx` empatan
exactamente y el `text` es idéntico. Esto demuestra cobertura de los archivos de
vanguardia, pero no cambia la base oficial de métricas fijada en n = 927.

La corrida inicial de ChatGPT del 15 de julio se conserva en `historico/`. Fue
reemplazada porque el prompt podía inducir un atajo programático y produjo etiquetas
incoherentes. El archivo activo fue validado contra los 999 identificadores y textos
fuente antes de incorporarse.

SHA-256 de la corrida activa de GPT-5.6 Sol Medium:
`ed2b82263979bedc415bd4581763c5c708be39f70cde71b3d6463bdcae2bd8f6`.

## Agregar otro modelo

Deja el CSV aquí con el nombre técnico del modelo (por ejemplo, `gemini.csv`) y las mismas columnas. `notebooks/02_evaluacion/comparar_llms_vanguardia.ipynb` lee la carpeta con glob; si el nombre necesita una etiqueta especial, agrégala al mapa de nombres del notebook.
