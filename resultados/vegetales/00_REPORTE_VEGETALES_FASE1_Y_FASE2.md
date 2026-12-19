# Reporte de Preparación, Piloto A/B de Contexto y Pseudoetiquetado: Semillas de Vegetales (`Seeds - Vegetables`)

**Fecha:** 7 de diciembre de 2026  
**Directorio aislado de datos:** `datos/vegetales/` (sin modificar el corpus canónico `Seeds - Grasses`)  
**Motor de traducción ES:** `facebook/nllb-200-distilled-1.3B` | **Precisión inferencia Piloto A/B:** `T4 NF4-4bit FP16`

## 1. Extracción de metadatos y limpieza estricta
- **Registros brutos:** `125,907` reseñas (`14,986` productos únicos).
- **Metadatos extraídos desde `meta_Patio_Lawn_and_Garden.jsonl`:** `14,986 / 14,986` (100% emparejados); cobertura real de `features` = `83.46%`, `description` larga = `59.75%`, alguna descripción real = `87.73%`.
- **HTML saneado:** `10,594` reseñas (`8.41%`).
- **Corpus limpio retenido:** **`113,867`** reseñas (`90.44%`), tras eliminar vacíos (`258`), duplicados exactos (`1,338`), solo emojis/símbolos (`198`) y comentarios ultra cortos `< 3` palabras / `< 12` letras (`10,246`).

## 2. Estándar de Oro estratificado por estrellas y formularios listos (`n = 5,000`)
- **Composición estratificada (semilla 42):** `1,500` de 1-2 estrellas + `2,000` de 3 estrellas + `1,500` de 4-5 estrellas = **`5,000` reseñas** (`2,738` productos únicos), aisladas por completo del entrenamiento.
- **CSV maestro para automatizar Google Forms (ciego a estrellas y LLMs):** `archivo maestro de formularios (uso interno de anotación)`
- **100 lotes listos (`F001.csv` .. `F100.csv`):** `lotes de anotación interna (100 lotes de 50 reseñas)` (cada formulario contiene exactamente `15` de 1-2 estrellas, `20` de 3 estrellas y `15` de 4-5 estrellas en orden mezclado; incluye título en español, descripción breve en español, comentario original en inglés, traducción al español y opciones `Positivo | Neutral | Negativo`).
- **Script automatizador Google Apps Script:** `codigo/vegetales/crear_formularios_google_apps_script.gs`.

## 3. Piloto A/B científico sobre las 5,000 reseñas del Oro (`SIN contexto` vs. `CON contexto`)
- **Unanimidad 3/3 del Ensamble 7B-9B:** SIN contexto = **`81.68%`** (empates: `11`) vs. CON contexto = **`84.78%`** (empates: `31`); prueba exacta de McNemar sobre unanimidad: `CON gana 458` vs `SIN gana 303` (`p = 2.129e-08`).
- **Entropía media de incertidumbre (bits):** SIN contexto = `0.2608` vs. CON contexto = `0.2496` (Wilcoxon pareada `p = 5.256e-01`).
- **Reseñas que cambiaron de polaridad al añadir contexto:** **`9.14%`** (`457` de `5,000`, Cohen's κ = `0.8511`).
- **Referencia exploratoria contra proxy de estrellas:** F1-Macro SIN contexto = `71.42%` vs. CON contexto = `66.30%` (cuando se completen los formularios humanos, `piloto_ab_contexto_oro_5000_7b9b.csv` permitirá probar directamente contra el oro humano real si el contexto eleva el F1).

## 4. Pseudoetiquetado masivo CON contexto (`n = 108,867`, Ensamble 7B-9B)
- **Voto mayoritario `voto_ensamble_7b9b` 100% exacto sobre `108,867` reseñas (cero traslape con el Oro 5,000):**
  - `Qwen2.5-7B` (`108,867/108,867`) y `Llama-3.1-8B` (`108,867/108,867`) en `BF16` nativo coinciden en **`93.40%`** (`101,686` reseñas).
  - `Gemma-2-9B` (`BF16`) ya resolvió **`7,181 / 7,181` (`100%`)** de todos los desacuerdos `Qwen ≠ Llama` (y lleva `36,000/108,867` completando las filas de acuerdo para unanimidad 3/3 exacta; en las ya evaluadas coincide `97.77%`, proyectando **`~91.32%`** de unanimidad 3/3 global).
  - **Empates exactos 3 vías:** `281` (`0.26%`).
- **Distribución final exacta por clase:**
  - **Positivo:** `60,301` (`55.39%` del corpus) | Acuerdo `Qwen == Llama` = `96.29%`
  - **Negativo:** `38,775` (`35.62%` del corpus) | Acuerdo `Qwen == Llama` = `97.11%`
  - **Neutral:** `9,791` (`8.99%` del corpus) | Acuerdo `Qwen == Llama` = `60.94%`
