# Comparativa de LLMs: los usados y posibles reemplazos (julio 2026)

Nota rápida sobre las cifras: el desempeño contra el humano sale de la base consolidada
humano–LLM con texto utilizable (**n = 927**). La muestra inicial fue de 999 reseñas y
998 recibieron anotación humana, pero las métricas principales usan únicamente los 927
casos que cumplen todos los criterios de inclusión.
Las cifras de los modelos nuevos son de benchmarks generales
(MMLU, HumanEval), que no predicen directamente qué tan bien clasifican sentimiento
en reseñas agrícolas en inglés. Cualquier cambio hay que volver a medirlo con nuestro
gold standard antes de darlo por bueno.

## Los tres modelos que usamos

Todos corren en local con Ollama. Formaron el ensamble por votación mayoritaria.

| Modelo | Tamaño | Acuerdo vs. humano | F1-macro | Rol |
|---|---|---|---|---|
| Gemma2-2b | 2B | 65.8 % | 0.661 | Mejor acuerdo en la base oficial |
| Phi4-mini | 3.8B | 61.8 % | 0.615 | Intermedio |
| Qwen2.5-1.5b | 1.5B | 46.1 % | 0.443 | El más débil |
| Ensamble (los 3) |: | 62.9 % | 0.623 | No supera a Gemma2 en la base oficial |

El punto de fondo: el ensamble no supera al mejor modelo individual, y Qwen2.5-1.5b
es el que más lo hunde. Esto define hacia dónde conviene reemplazar.

## Reemplazos directos (sucesores de cada modelo)

Cada modelo que usamos ya tiene una versión más nueva a julio de 2026.

| Actual | Reemplazo 2026 | Tamaños | Por qué |
|---|---|---|---|
| Qwen2.5-1.5b | **Qwen3** | 0.6B, 1.7B, 4B | Salto grande de generación. El 4B rinde muy por encima del 1.5B viejo, con soporte multilingüe de 100+ idiomas |
| Gemma2-2b | **Gemma 4** (abr 2026) | E2B, E4B, 12B, 26B MoE, 31B | El sucesor más reciente, ya no Gemma 3. Para local sirven E2B (efectivo 2B) y E4B (efectivo 4B). Apache 2.0 |
| Phi4-mini | **Phi-4-mini** (ya es el actual) | 3.8B | Sigue siendo competitivo. Buen rendimiento en CPU (~12-20 tok/s en Apple Silicon), 68 % MMLU |

Gemma 3 (1B, 4B, 12B, 27B) sigue disponible y es válida, pero Gemma 4 ya la reemplaza
como versión actual.

El reemplazo con más impacto es cambiar Qwen2.5-1.5b, que es el eslabón débil. Subir a
Qwen3-4B o quitarlo del ensamble es lo más rentable.

## Otros candidatos pequeños (2026)

| Modelo | Tamaños | Nota |
|---|---|---|
| Llama 3.2 | 1B, 3B | Ligeros, buena base; sin variante intermedia entre 3B y 70B |
| Ministral / Mistral small | ~3B-8B | Opción sólida, licencia flexible |
| SmolLM | <2B | Muy chico, para hardware muy limitado |

## Qué recomiendo para la tesis

1. **Dejar de asumir que el ensamble es mejor.** Los datos dicen que un solo modelo
   fuerte (Gemma2) ya lo supera, y un TF-IDF clásico queda prácticamente empatado
   con el ensamble (F1 0.614 frente a 0.623; n = 927).
2. **Probar un solo modelo actualizado** en vez de tres: Gemma 4 E4B o Qwen3 4B, medidos
   contra el mismo gold standard. Es la comparación que cierra el argumento.
3. **Si se mantiene el ensamble**, cambiar Qwen2.5-1.5b por Qwen3, que es el que baja el
   promedio.
4. **Re-evaluar siempre con el gold standard.** Un modelo con mejor MMLU no garantiza
   menos errores de Neutral en nuestras reseñas cortas. Eso solo lo dice nuestra prueba.

## Fuentes

- [Best Small Language Models 2026 (Local AI Master)](https://localaimaster.com/blog/small-language-models-guide-2026)
- [Best Local LLM Models 2026 (SitePoint)](https://www.sitepoint.com/best-local-llm-models-2026/)
- [Ollama June 2026 Update: Top 10 Models Ranked (PromptQuorum)](https://www.promptquorum.com/local-llms/top-open-source-models-ollama)
- [Gemma 4: Google DeepMind](https://deepmind.google/models/gemma/gemma-4/)
- [Gemma 4: Byte for byte, the most capable open models (Google Blog)](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/)
- [Biblioteca de modelos de Ollama](https://ollama.com/library)
