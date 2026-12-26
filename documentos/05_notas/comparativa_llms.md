# Comparativa de LLMs: modelos evaluados y reemplazos (julio 2026)

Nota: este registro corresponde a la evaluación inicial del ensamble local 1.5B-4B (v4.0), sustituido posteriormente por el ensamble abierto 7B-9B (`Qwen2.5-7B`, `Llama-3.1-8B` y `Gemma-2-9B`) documentado en `README.md`.

El desempeño frente al humano proviene de la base consolidada humano-LLM con texto utilizable (`n = 927`). La muestra inicial fue de 999 reseñas y 998 recibieron anotación humana, pero las métricas principales usan los 927 casos que cumplen los criterios de inclusión. Las cifras de modelos nuevos corresponden a benchmarks generales (MMLU, HumanEval), que no predicen el rendimiento en reseñas agrícolas en inglés; cualquier reemplazo requiere validación directa contra el estándar de oro.

## Modelos iniciales evaluados en local

Los tres modelos corrieron en local con Ollama y formaron un ensamble por votación mayoritaria:

| Modelo | Tamaño | Acuerdo vs. humano | F1-macro | Rol |
|---|---:|---:|---:|---|
| Gemma2-2b | 2B | 65.8 % | 0.661 | Mejor acuerdo en la base oficial |
| Phi4-mini | 3.8B | 61.8 % | 0.615 | Intermedio |
| Qwen2.5-1.5b | 1.5B | 46.1 % | 0.443 | Más débil |
| Ensamble (los 3) | - | 62.9 % | 0.623 | Por debajo de Gemma2 en la base oficial |

El ensamble inicial no superó al mejor modelo individual porque `Qwen2.5-1.5b` arrastró el promedio hacia abajo.

## Sucesores directos disponibles (julio 2026)

| Modelo inicial | Sucesor 2026 | Tamaños | Notas |
|---|---|---|---|
| Qwen2.5-1.5b | Qwen3 | 0.6B, 1.7B, 4B | Cambio de generación; la variante 4B supera ampliamente al 1.5B inicial con soporte multilingüe |
| Gemma2-2b | Gemma 4 (abr 2026) | E2B, E4B, 12B, 26B MoE, 31B | Sucesor directo de la familia Gemma; E2B y E4B son viables en hardware local bajo Apache 2.0 |
| Phi4-mini | Phi-4-mini | 3.8B | Sigue vigente (~12-20 tok/s en CPU Apple Silicon, 68 % MMLU) |

Gemma 3 (1B, 4B, 12B, 27B) permanece disponible, aunque Gemma 4 ya ocupa la generación actual. El cambio con mayor impacto esperado es sustituir `Qwen2.5-1.5b`.

## Otros candidatos compactos (2026)

| Modelo | Tamaños | Nota |
|---|---|---|
| Llama 3.2 | 1B, 3B | Ligeros; sin variante intermedia entre 3B y 70B |
| Ministral / Mistral small | 3B-8B | Buena alternativa con licencia flexible |
| SmolLM | <2B | Pensado para hardware muy limitado |

## Decisiones para la siguiente etapa

1. No asumir que un ensamble pequeño supera automáticamente a un modelo individual: en `n = 927`, `Gemma2-2b` (`0.661`) quedó arriba del ensamble (`0.623`), y una línea base TF-IDF quedó cerca (`0.614`).
2. Evaluar modelos de mayor capacidad (7B-9B en GPU) y sucesores recientes contra el mismo estándar de oro `n = 927` antes de fijar el docente definitivo.
3. Sustituir `Qwen2.5-1.5b` si se conserva un esquema de votación mayoritaria.
4. Medir cualquier cambio directamente en el estándar de oro, ya que un mejor MMLU no garantiza menos errores en reseñas agrícolas breves de clase `Neutral`.

## Fuentes

- [Best Small Language Models 2026 (Local AI Master)](https://localaimaster.com/blog/small-language-models-guide-2026)
- [Best Local LLM Models 2026 (SitePoint)](https://www.sitepoint.com/best-local-llm-models-2026/)
- [Ollama June 2026 Update: Top 10 Models Ranked (PromptQuorum)](https://www.promptquorum.com/local-llms/top-open-source-models-ollama)
- [Gemma 4: Google DeepMind](https://deepmind.google/models/gemma/gemma-4/)
- [Gemma 4: Byte for byte, the most capable open models (Google Blog)](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/)
- [Biblioteca de modelos de Ollama](https://ollama.com/library)
