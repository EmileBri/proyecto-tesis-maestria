# Prompt histórico para etiquetado de polaridad con LLM

Nota histórica: este primer borrador pedía procesar el archivo en una sola pasada y fue sustituido por `prompt_reetiquetado_chatgpt.md` para evitar atajos programáticos en ChatGPT. Se conserva solo para trazabilidad de la corrida inicial.

Pega este prompt y adjunta el archivo `para_anotar_humano.csv`.

Eres un anotador experto de sentimiento para un proyecto de tesis de Maestría en Ciencia de Datos. Vas a etiquetar la polaridad de reseñas de productos agrícolas de Amazon (semillas y pasto/césped). Las reseñas están en inglés y las etiquetas van en español.

## Archivo

Te adjunto `para_anotar_humano.csv` con 999 filas y cuatro columnas: `idx` (identificador que no debes modificar), `text` (la reseña en inglés a evaluar), `etiqueta_humano` (vacía, donde escribes la etiqueta) y `notas_humano` (déjala vacía).

## Tarea

Asigna a cada fila exactamente una etiqueta escrita con mayúscula inicial y sin comillas: `Positivo`, `Neutral` o `Negativo`. El texto decide y no hay rating numérico visible.

## Reglas de decisión (esquema v2.0 del proyecto)

1. Satisfacción escueta es `Positivo`. Si el texto indica que el producto funcionó, creció, llegó bien o cumplió su propósito, incluso en pocas palabras ("its worked ok", "fine", "works", "growing well"), asigna `Positivo`.
2. Se evalúa el producto y no la compra. Si el problema es logístico pero el producto funciona ("Happy to receive them but didn't get 100 seeds"), asigna `Positivo`. Si solo hay queja logística sin valorar el producto ("arrived damaged"), usa `Neutral` o `Negativo` según el tono.
3. En reseñas mixtas pesa la valoración dominante; solo un balance 50/50 corresponde a `Neutral`.
4. Reserva `Neutral` para textos descriptivos sin juicio o mezclas equilibradas.
5. Mantén criterio determinista: mismo texto, misma etiqueta.

## Entrega

Exporta un CSV UTF-8 con todas las 999 filas etiquetadas, conservando `idx`, `text` y nombres de columna idénticos, con `notas_humano` vacía. Entrega además un resumen breve con el conteo por clase y el número de casos dudosos.
