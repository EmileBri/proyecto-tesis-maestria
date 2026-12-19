# Esquema de etiquetado v2.0
**Proyecto:** Análisis de sentimiento en reseñas agrícolas Amazon  
**Alumno:** Hugo Emiliano Vargas Briones  
**Fecha:** Junio 2026  

> **Nota de consolidación (2026-08-10):** las cifras de diagnóstico que dieron origen
> a este esquema son históricas. La evaluación final se reporta sobre 927 reseñas con
> voto humano, voto LLM y texto utilizable; la muestra inicial fue de 999 reseñas y 998
> recibieron anotación humana.

---

## Contexto

El esquema original (v1.0) definía tres clases: Positivo, Neutral y Negativo, con la
regla de que el texto manda sobre el rating numérico. Después de recolectar 699 anotaciones
humanas con 2 o más anotadores y compararlas contra el ensamble LLM, surgieron patrones
de error recurrentes que indican dónde el esquema original era ambiguo.

---

## Problemas encontrados en v1.0

### 1. Reseñas cortas con satisfacción implícita

Reseñas de pocas palabras que expresan conformidad sin entusiasmo explícito generaron
desacuerdo sistemático. El LLM las etiquetaba Neutral; los humanos, Positivo.

Ejemplos:
- *"its worked ok"* → LLM: Neutral | Humano: Positivo
- *"Seem to work ok"* → LLM: Neutral | Humano: Positivo
- *"They're doing fine."* → LLM: Neutral | Humano: Positivo
- *"bueno"* → LLM: Neutral | Humano: Positivo

El criterio original no especificaba qué hacer con satisfacción expresada de forma escueta.

### 2. Reseñas con problema externo al producto

Algunas reseñas de 1 estrella describen un problema de envío, cantidad o logística, pero
el texto habla positivamente del producto en sí. El LLM interpretaba el tono negativo
general; los humanos leían la valoración del producto.

Ejemplo:
- *"Happy to receive them but didn't get 100 seeds."* → LLM: Negativo | Humano: Positivo

### 3. Reseñas mixtas con evaluación dominante

Reseñas que mencionan tanto aspectos positivos como negativos, donde una parte es
claramente dominante. Sin criterio explícito, dos anotadores podían llegar a clases
distintas dependiendo de qué parte del texto pesaban más.

---

## Cambios en v2.0

### Regla 1: Satisfacción escueta es Positivo

Si el texto expresa que el producto funcionó, creció, llegó bien o cumplió su propósito,
aunque sea con pocas palabras o sin entusiasmo, se etiqueta **Positivo**. La ausencia
de efusividad no es Neutral.

> "ok", "fine", "works", "growing well", "bueno" → **Positivo**

Neutral se reserva para textos que genuinamente no expresan valoración (descriptivos,
informativos, sin juicio).

### Regla 2: El objeto de evaluación es el producto, no la compra

Si el problema que describe el autor es externo al producto (envío, cantidad incorrecta,
precio, tiempo de entrega) pero el texto indica que el producto en sí funciona o es de
calidad, la etiqueta refleja la valoración del producto.

> "Didn't get 100 seeds" con texto que dice que las semillas son buenas → **Positivo**  
> "Arrived damaged" sin mencionar el producto → **Neutral** o **Negativo** según el tono

### Regla 3: Reseña mixta: pesa la parte dominante

Cuando una reseña menciona aspectos positivos y negativos, se etiqueta según la
valoración que ocupa más espacio o con la que el autor concluye. Si el balance es
genuinamente 50/50, se etiqueta **Neutral**.

---

## Lo que no cambia

- Las tres clases se mantienen: Positivo, Neutral, Negativo.
- El rating numérico es contexto, no criterio. El texto decide.
- Cuando los tres LLMs discrepan totalmente (concordancia = 0.33), el ensamble asigna
  Neutral por diseño. Esto no cambia en v2.0, pero esos casos son los de mayor error
  y deben tratarse con cautela en la evaluación final.

---

## Impacto esperado

Los errores más frecuentes del ensamble LLM fueron:
- Neutral → Positivo (135 casos en corte 2+)
- Negativo → Positivo (88 casos)

Las reglas 1 y 2 de v2.0 atacan directamente esos dos patrones. No se espera que el
LLM actual mejore sin reentrenamiento, pero el esquema v2.0 sí mejora la consistencia
entre anotadores humanos, que tenía kappa = -0.015 con 2 anotadores.

---

## Notas para el reporte final

El esquema v2.0 no invalida las métricas calculadas con v1.0. Los resultados del
notebook (`notebooks/02_evaluacion/evaluar_llms_locales.ipynb`) siguen siendo válidos como evaluación
del pipeline con el esquema original. v2.0 es el punto de partida para una segunda
ronda de anotación si se quisiera replicar el estudio con criterios más precisos.
