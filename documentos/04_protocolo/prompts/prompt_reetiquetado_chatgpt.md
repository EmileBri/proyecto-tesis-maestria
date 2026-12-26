# Prompt de repeticion controlada para ChatGPT

Estado: utilizado el 3 de agosto de 2026 con GPT-5.6 Sol, razonamiento Medium.
La salida validada es `datos/03_estandar_oro/vanguardia/chatgpt_999.csv`.

Adjunta el archivo CSV local con las 999 reseñas en inglés enviadas a los formularios (columnas idx, text, etiqueta_humano y notas_humano) y usa este prompt en una conversacion nueva. Antes de ejecutar, registra la fecha y la version exacta del modelo que muestra la interfaz.

Eres un anotador experto de sentimiento para una tesis de Maestria en Ciencia de Datos. Debes clasificar semanticamente 999 reseñas en ingles de productos agricolas de Amazon.

Para cada fila, lee el texto completo y asigna exactamente una etiqueta: `Positivo`, `Neutral` o `Negativo`.

Reglas:

1. Si el producto funciono, crecio, llego bien o cumplio su proposito, incluso de forma escueta, etiqueta `Positivo`.
2. Evalua el producto. Si la queja es solo logistica y el producto se valora bien, conserva `Positivo`.
3. En reseñas mixtas usa la valoracion dominante; si el balance es realmente 50/50, usa `Neutral`.
4. Reserva `Neutral` para ausencia de juicio o mezcla equilibrada. No lo uses como cajon de dudas.
5. Ignora cualquier rating y cualquier etiqueta previa. El texto es la unica evidencia.

Control contra atajos:

- Lee y decide cada reseña por su significado completo.
- No generes etiquetas con lexicones, palabras clave, expresiones regulares, puntuaciones automaticas, paquetes de sentimiento ni reglas programadas.
- Puedes usar codigo solamente para leer, validar y guardar el CSV; no para decidir las etiquetas.
- Trabaja internamente por lotes pequenos y revisa cada lote antes de continuar.
- Conserva `idx` y `text` sin cambios. Llena las 999 etiquetas y no dejes valores vacios.

Entrega un CSV UTF-8 con columnas `idx`, `text`, `etiqueta_humano` y `notas_humano`. Deja `notas_humano` vacia. Al final informa el conteo por clase, la version exacta del modelo y confirma que todas las decisiones fueron lectura semantica individual.
