# Datos

Organización de los conjuntos de datos y metadatos utilizados en el proyecto:

- `01_originales/`: muestras originales sin modificar.
- `04_pseudoetiquetas_llm/`: corpus de reseñas pseudoetiquetadas por los ensambles de LLMs.
- `03_estandar_oro/fuentes/`: archivos autoritativos de anotación humana y adjudicación ciega.
- `03_estandar_oro/vanguardia/`: predicciones de modelos comerciales utilizadas como contraste externo.
- `05_pasto_v2/`: metadatos de productos (`meta_productos_pasto.csv`), corpus pseudoetiquetado con contexto (`pasto_v2_pseudoetiquetas_52k.csv.gz`), muestra OOD depurada (`ood_4000_limpio.csv`) y particiones de ablación contextual.
- `07_auxiliares/`: muestras complementarias fuera del estándar de oro oficial.

La base oficial del estándar de oro consolidado cuenta con `927` reseñas (`521` Positivo, `242` Neutral y `164` Negativo) y su subconjunto balanceado con `492` reseñas (`164` por clase). Ambos conjuntos se mantienen aislados como evaluación externa y nunca intervienen en entrenamiento ni en búsqueda de hiperparámetros.
