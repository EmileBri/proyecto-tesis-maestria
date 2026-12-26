# Reporte de preparación, piloto A/B de contexto y pseudoetiquetado: Semillas de Vegetales (`Seeds - Vegetables`)

Fecha: 7 de diciembre de 2026.  
Directorio de datos aislado: `datos/06_vegetales_pausado/` (sin modificar el corpus canónico `Seeds - Grasses`).  
Traducción al español: `facebook/nllb-200-distilled-1.3B`. Precisión en piloto A/B: `T4 NF4-4bit FP16`.

## 1. Extracción de metadatos y limpieza

Se partió de `125,907` reseñas brutas correspondientes a `14,986` productos únicos, emparejados al `100%` con `meta_Patio_Lawn_and_Garden.jsonl`. La cobertura de metadatos alcanzó `83.46%` en `features`, `59.75%` en `description` larga y `87.73%` con al menos una descripción útil.

Tras sanear HTML en `10,594` reseñas (`8.41%`) y retirar textos vacíos (`258`), duplicados exactos (`1,338`), mensajes solo con símbolos o emojis (`198`) y comentarios de menos de 3 palabras o 12 letras (`10,246`), el corpus depurado quedó en `113,867` reseñas (`90.44%`).

## 2. Estándar de Oro estratificado (`n = 5,000`)

Con semilla `42` se apartaron `5,000` reseñas de `2,738` productos únicos (`1,500` de 1-2 estrellas, `2,000` de 3 estrellas y `1,500` de 4-5 estrellas), completamente aisladas del entrenamiento. Las reseñas se organizaron en 100 lotes ciegos de 50 casos (`15` de 1-2 estrellas, `20` de 3 estrellas y `15` de 4-5 estrellas mezclados) con título y descripción en español, comentario original en inglés, traducción y opciones `Positivo`, `Neutral` y `Negativo`. La generación de formularios se automatizó con `documentos/04_protocolo/formularios_vegetales_apps_script.gs`.

## 3. Piloto A/B de contexto sobre las 5,000 reseñas del Oro

| Métrica (Ensamble 7B-9B, `n = 5,000`) | Sin contexto | Con contexto | Observación |
|---|---:|---:|---|
| Unanimidad 3/3 | 81.68% | 84.78% | McNemar exacto: `458` vs. `303` (`p = 2.129e-08`) |
| Empates 3 vías | 11 | 31 | - |
| Entropía media (bits) | 0.2608 | 0.2496 | Wilcoxon pareada `p = 0.5256` |
| Referencia exploratoria vs. proxy de estrellas (F1 Macro) | 71.42% | 66.30% | Pendiente de contraste contra anotación humana final |

Al incorporar el contexto del producto, `457` de `5,000` reseñas (`9.14%`) cambiaron de polaridad (`Cohen's kappa = 0.8511` entre ambas condiciones).

## 4. Pseudoetiquetado masivo con contexto (`n = 108,867`, Ensamble 7B-9B)

El voto mayoritario `voto_ensamble_7b9b` cubre las `108,867` reseñas restantes sin traslape con el Oro de `5,000`:

- `Qwen2.5-7B` (`108,867/108,867`) y `Llama-3.1-8B` (`108,867/108,867`) en `BF16` nativo coincidieron en `93.40%` (`101,686` casos).
- `Gemma-2-9B` (`BF16`) resolvió `7,181 / 7,181` (`100%`) de los desacuerdos `Qwen != Llama` y evaluó `36,000` filas adicionales de acuerdo (`97.77%` de coincidencia, proyectando `~91.32%` de unanimidad 3/3 global).
- Empates exactos de 3 vías: `281` (`0.26%`).

| Clase asignada | Reseñas | Proporción | Acuerdo directo `Qwen == Llama` |
|---|---:|---:|---:|
| Positivo | 60,301 | 55.39% | 96.29% |
| Negativo | 38,775 | 35.62% | 97.11% |
| Neutral | 9,791 | 8.99% | 60.94% |
