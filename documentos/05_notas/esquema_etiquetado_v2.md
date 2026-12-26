# Esquema de etiquetado v2.0

Proyecto: Análisis de sentimiento en reseñas agrícolas de Amazon  
Autor: Hugo Emiliano Vargas Briones  
Fecha: Junio 2026

> Nota de consolidación (2026-08-10): las cifras de diagnóstico que dieron origen a este esquema son históricas. La evaluación final se reporta sobre 927 reseñas con voto humano, voto LLM y texto utilizable; la muestra inicial fue de 999 reseñas y 998 recibieron anotación humana.

## Contexto

El esquema original (v1.0) definía tres clases (`Positivo`, `Neutral` y `Negativo`) bajo la regla de que el texto decide por encima de la calificación en estrellas. Tras recolectar 699 anotaciones humanas con dos o más evaluadores y compararlas contra el ensamble LLM, aparecieron tres patrones repetidos de ambigüedad.

## Problemas encontrados en v1.0

### 1. Reseñas cortas con satisfacción implícita

Comentarios breves que expresan conformidad sin entusiasmo generaron desacuerdo sistemático: el LLM los asignaba a `Neutral` y los humanos a `Positivo`.

- *"its worked ok"* (LLM: `Neutral`, humano: `Positivo`)
- *"Seem to work ok"* (LLM: `Neutral`, humano: `Positivo`)
- *"They're doing fine."* (LLM: `Neutral`, humano: `Positivo`)
- *"bueno"* (LLM: `Neutral`, humano: `Positivo`)

### 2. Reseñas con problema externo al producto

Algunas reseñas de 1 estrella describen fallas de envío, cantidad o logística mientras valoran bien el producto. El LLM seguía el tono general negativo y los humanos separaban la evaluación del producto.

- *"Happy to receive them but didn't get 100 seeds."* (LLM: `Negativo`, humano: `Positivo`)

### 3. Reseñas mixtas con valoración dominante

En textos con aspectos positivos y negativos, dos anotadores llegaban a clases distintas si no había un criterio explícito sobre qué parte pesaba más.

## Cambios en v2.0

### Regla 1: satisfacción escueta es Positivo

Si el texto indica que el producto funcionó, creció, llegó bien o cumplió su propósito, incluso en pocas palabras y sin entusiasmo, se etiqueta `Positivo`. Ejemplos como `"ok"`, `"fine"`, `"works"`, `"growing well"` o `"bueno"` pertenecen a `Positivo`. La etiqueta `Neutral` queda reservada para textos descriptivos o informativos sin valoración.

### Regla 2: se evalúa el producto, no la compra

Cuando el problema descrito es ajeno al producto (envío, empaque, cantidad recibida o demora) pero el texto indica que el producto funciona, la etiqueta refleja la valoración del producto. Una queja logística como `"Didn't get 100 seeds"` acompañada de buena valoración de la semilla corresponde a `Positivo`; un comentario exclusivamente logístico como `"Arrived damaged"` sin mencionar desempeño se clasifica como `Neutral` o `Negativo` según el tono.

### Regla 3: en reseñas mixtas pesa la parte dominante

Cuando coexisten comentarios positivos y negativos, la etiqueta sigue la valoración que ocupa más espacio o con la que concluye el comprador. Solo un balance equilibrado 50/50 corresponde a `Neutral`.

## Criterios que permanecen sin cambio

- Se mantienen las tres clases (`Positivo`, `Neutral`, `Negativo`).
- La calificación numérica en estrellas no se usa como criterio de etiquetado.
- Cuando los tres LLMs discrepan por completo (concordancia `0.33`), el ensamble asigna `Neutral` por diseño; estos casos concentran mayor error y se analizan por separado.

## Impacto esperado

En el diagnóstico preliminar los errores más frecuentes del ensamble fueron `Neutral` frente a `Positivo` (135 casos) y `Negativo` frente a `Positivo` (88 casos). Las reglas 1 y 2 acotan directamente esos dos casos y mejoran la consistencia entre evaluadores humanos (en el corte preliminar con dos anotadores el acuerdo `kappa` era `-0.015`).

## Alcance respecto al reporte principal

El esquema v2.0 no invalida las métricas previas calculadas con v1.0 en `notebooks/01_datos_y_estandar_oro/03_consolidacion_estandar_oro_927_y_492.ipynb`. Sirve como protocolo formal para las rondas posteriores de anotación y para la adjudicación de empates.
