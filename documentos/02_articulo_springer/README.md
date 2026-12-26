# Manuscrito académico (formato Springer LNCS)

Este directorio contiene las fuentes LaTeX del artículo derivado de la tesis de maestría.

## Archivos principales

- `main.tex`: fuente principal del manuscrito.
- `referencias.bib`: base bibliográfica en formato BibTeX.
- `sn-jnl.cls` y `sn-mathphys-num.bst`: clase y estilo bibliográfico de Springer Nature.

Las figuras consolidadas del proyecto que acompañan la documentación se encuentran en `resultados/00_figuras/` y las tablas numéricas de soporte en `resultados/`.

## Protocolo experimental documentado

1. Las `927` reseñas del estándar de oro humano (`492` en la muestra balanceada) se mantienen aisladas como prueba externa y no intervienen en entrenamiento ni en búsqueda de hiperparámetros.
2. El desarrollo y la validación cruzada estratificada de 10 folds operan sobre las pseudoetiquetas del ensamble docente (`57,181` en v1 y `52,683` depuradas en v2).
3. Los hiperparámetros se seleccionan únicamente mediante F1 macro en validación cruzada.

## Compilación local

Desde esta carpeta (requiere `tectonic` o una distribución estándar de TeX Live):

```bash
tectonic main.tex
```
