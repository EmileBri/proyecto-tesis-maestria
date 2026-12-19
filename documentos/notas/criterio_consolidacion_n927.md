# Criterio de consolidacion de la evaluacion (n = 927)

**Decision vigente:** 10 de agosto de 2026  
**Alcance:** evaluacion humano-LLM, comparacion balanceada, modelos de vanguardia y linea base TF-IDF.

## Conteos oficiales

| Concepto | n | Uso |
|---|---:|---|
| Muestra seleccionada | 999 | Universo de trazabilidad |
| Reseñas con anotacion humana | 998 | Cobertura de recoleccion |
| Anotaciones por reseña analizada | 3 | Condicion uniforme de confiabilidad |
| Votos LLM locales en el CSV intermedio | 931 | Fuente historica de predicciones |
| Pares humano-LLM antes del control de texto | 930 | Conteo intermedio, no base publicable |
| Base oficial con texto utilizable | **927** | Metricas principales y TF-IDF |
| Muestra balanceada | 492 | 164 por clase, semilla 42 |

La base oficial exige simultaneamente `voto_humano_final`, `voto_ensamble` y
`texto_utilizable`. Su distribucion es 521 Positivo, 242 Neutral y 164 Negativo.
La muestra balanceada usa dinamicamente el menor conteo de clase; en esta corrida el
minimo es 164, por lo que contiene 492 reseñas.

## Reglas de anotacion y adjudicacion

- Cada reseña analizada se representa con tres votos humanos.
- La confiabilidad se calcula sobre 998 reseñas: acuerdo observado de Fleiss 0.5885 y
  kappa de Fleiss 0.3003.
- Se observaron 416 unanimidades, 514 mayorias 2-1 y 68 empates 1-1-1.
- La adjudicacion solo resuelve empates; nunca sustituye una mayoria.
- De los 68 empates, 63 tienen adjudicacion y cinco quedan fuera de la base oficial.
  Dentro de n=927 hay 62 adjudicaciones y cero empates pendientes.
- La limitacion que debe declararse en el reporte principal es disponer de solo tres
  anotaciones por reseña. La auditoria tecnica de respuestas se conserva por separado
  en `resultados/estandar_oro/auditoria_seleccion_anotadores.csv` y
  `resultados/estandar_oro/manifiesto_seleccion_anotadores.json`.

## Exclusiones y trazabilidad

Las 999 filas permanecen en `resultados/estandar_oro/comparacion_estandar_oro.csv`.
La cifra 927 se obtiene sin borrar fuentes:

- 68 filas no tienen voto en el CSV local intermedio. Coinciden con formularios donde
  el ingles aparecia como `[texto original no disponible]`; esta exclusion no es
  aleatoria respecto a la disponibilidad del ingles.
- Tres pares humano-LLM adicionales carecen de texto utilizable y se excluyen de todas
  las metricas oficiales.
- Una reseña no recibio respuestas humanas.

No recuperar filas ausentes para ampliar esta version experimental y no presentar 930
como resultado final.

## Resultados consolidados

| Muestra | n | Acuerdo | Kappa | F1 macro |
|---|---:|---:|---:|---:|
| Ensamble, base oficial | 927 | 0.629 | 0.445 | 0.623 |
| Ensamble, balanceada | 492 | 0.697 | 0.546 | 0.689 |

La base de 927 es el resultado primario. La muestra balanceada es un analisis secundario
para separar el efecto de la distribucion de clases; no se elige por producir una cifra
mas alta.
