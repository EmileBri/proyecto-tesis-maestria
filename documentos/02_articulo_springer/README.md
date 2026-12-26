# Manuscrito académico (plantilla Springer Nature `sn-jnl`)

Este directorio contiene las fuentes LaTeX del artículo derivado de la tesis de maestría, correspondiente a la etapa `Seeds - Grasses` (partición v1) con el modelo híbrido `Fourier FNet 1D`. Los experimentos posteriores de operadores espectrales (Fase B) y de contexto de producto (`Pasto v2`) residen en `resultados/04_espectrales/` y `resultados/05_pasto_v2/`.

## Archivos principales

`main.tex` contiene la fuente del manuscrito, `referencias.bib` la base bibliográfica en BibTeX, y `sn-jnl.cls` junto con `sn-mathphys-num.bst` forman la clase y el estilo bibliográfico de Springer Nature.

Las figuras consolidadas de documentación están en `resultados/00_figuras/` y las figuras propias del artículo en `figuras/`.

## Protocolo experimental documentado

1. Las 927 reseñas del estándar de oro humano (492 en la muestra balanceada) se mantienen aisladas como prueba externa y no intervienen en entrenamiento ni en búsqueda de hiperparámetros.
2. El desarrollo y la validación cruzada estratificada de 10 pliegues operan sobre las 57,181 pseudoetiquetas del ensamble docente 7B-9B.
3. Los hiperparámetros se seleccionan únicamente mediante F1 macro en validación cruzada.

## Compilación local

Desde esta carpeta, con una distribución estándar de TeX Live:

```bash
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```
