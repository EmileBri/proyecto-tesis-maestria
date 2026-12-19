# Cierre de consolidacion y exploracion adicional

**Actualizacion:** 10 de agosto de 2026  
**Base oficial:** 927 reseñas  
**Muestra balanceada:** 492 reseñas, 164 por clase, semilla 42

## Estado

La cadena oficial quedo ejecutada y validada. El archivo maestro conserva 999 filas,
pero las metricas usan solo los 927 casos con voto humano final, voto del ensamble
local y texto utilizable. El script `codigo/analisis/cerrar_consolidacion.py` comprobo
los conteos, la pertenencia de la muestra balanceada, los hashes de artefactos y genero
5,000 remuestreos para la exploracion estadistica.

## Confiabilidad humana

La evaluacion utiliza tres anotaciones por reseña. Sobre las 998 reseñas anotadas se
obtuvo acuerdo observado de Fleiss de 0.5885 y kappa de Fleiss de 0.3003. Los patrones
fueron 416 unanimidades, 514 mayorias 2-1 y 68 empates 1-1-1. Hay 62 casos adjudicados
dentro de la base oficial y ningun empate oficial pendiente.

La cantidad de tres anotaciones limita la estabilidad del voto humano y debe declararse
en la tesis. La adjudicacion se aplico solo a empates y permanecio separada de las
predicciones LLM y del rating.

## Resultados principales

| Muestra | n | Acuerdo del ensamble | Kappa |
|---|---:|---:|---:|
| Base oficial | 927 | 0.629 | 0.445 |
| Balanceada | 492 | 0.697 | 0.546 |

La base oficial es el resultado primario. La balanceada es un analisis secundario para
examinar el efecto de la clase mayoritaria, no una sustitucion elegida porque mejore las
metricas.

## Intervalos de confianza en la muestra balanceada

Intervalos del 95% mediante bootstrap estratificado, 5,000 iteraciones y semilla 42.

| Modelo | Kappa | IC 95% |
|---|---:|---:|
| Claude | 0.616 | 0.561-0.668 |
| Phi4-mini | 0.546 | 0.491-0.601 |
| Ensamble local | 0.546 | 0.488-0.601 |
| Gemma2-2b | 0.527 | 0.466-0.585 |
| GPT-5.6 Sol (Medium) | 0.518 | 0.460-0.576 |
| Qwen2.5-1.5b | 0.308 | 0.256-0.360 |

En n=927, el ensamble obtuvo kappa 0.445 (IC 95% 0.401-0.488) y Gemma2-2b
0.472 (IC 95% 0.427-0.516).

## Comparaciones pareadas

- Claude supero a Gemma2-2b por delta kappa 0.088, IC 95% 0.024-0.152;
  McNemar exacto p=0.023.
- Gemma2-2b y el ensamble no mostraron diferencia concluyente: delta kappa -0.018,
  IC 95% -0.070-0.037; p=0.617.
- Ensamble y Phi4-mini empataron puntualmente: delta kappa 0.000,
  IC 95% -0.030-0.030; p=1.000.
- Ensamble y GPT-5.6 Sol Medium no mostraron diferencia concluyente: delta 0.027,
  IC 95% -0.043-0.098; p=0.531.
- El ensamble supero claramente a Qwen2.5-1.5b: delta 0.238,
  IC 95% 0.183-0.293; p<0.001.
- Claude supero a GPT-5.6 Sol Medium: delta 0.098,
  IC 95% 0.040-0.155; p=0.001.

Estas pruebas son exploratorias. No prueban equivalencia cuando un intervalo contiene
cero, ni justifican por si solas cambiar la arquitectura del sistema.

## Ambiguedad y seleccion

En los 386 casos oficiales con unanimidad, Gemma alcanzo 0.764 de acuerdo y el ensamble
0.728. En los 541 no unanimes, los acuerdos bajaron a 0.582 y 0.558. Esto confirma que
parte del error medido proviene de ambiguedad del lenguaje y no solo del modelo.

Las 68 filas sin voto LLM local coinciden con formularios sin ingles visible. Ninguna
de las 70 filas sin ingles visible pertenece a n=927. Ademas, tres pares humano-LLM
carecen de texto utilizable. La seleccion no es aleatoria respecto a la disponibilidad
del ingles y limita el alcance de las conclusiones.

## Artefactos vigentes

- `resultados/estandar_oro/estandar_oro_927.csv`
- `resultados/estandar_oro/muestra_balanceada.csv`
- `resultados/consolidacion/manifiesto_consolidacion.json`
- `resultados/exploracion/metricas_intervalos_ic95.csv`
- `resultados/exploracion/comparaciones_pareadas.csv`
- `resultados/exploracion/desempeno_subgrupos.csv`
- `resultados/exploracion/solapamiento_errores.csv`
- `resultados/exploracion/auditoria_seleccion_999.csv`
- `resultados/exploracion/resumen_exploracion.json`
- `resultados/figuras/exploracion/acuerdo_modelos_estandar_oro_kappa_ic95.png`

Pendientes externos: recuperar, si existe, el digest exacto de los modelos locales y
crear un respaldo Git verificable. Ninguno altera las metricas ya recalculadas.
