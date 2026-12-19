"""Valida 16 combinaciones con 10 folds estratificados por producto."""

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def encontrar_raiz(inicio=None):
    inicio = Path(inicio or Path.cwd()).resolve()
    for ruta in (inicio, *inicio.parents):
        if (ruta / "ESTRUCTURA_PROYECTO.md").exists():
            return ruta
    raise FileNotFoundError("Ejecuta el análisis desde el proyecto o una subcarpeta.")


RAIZ = encontrar_raiz()
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from codigo.analisis.evaluar_clasificadores_representaciones import (  # noqa: E402
    CLASIFICADORES,
    METRICAS,
    REPRESENTACIONES,
    SEMILLA,
    construir_representaciones,
    evaluar_combinaciones,
)


N_FOLDS = 10
N_ENTRENAMIENTO = 57_181


def cargar_entrenamiento(raiz):
    dataset = raiz / "datos/etiquetados/resenas_llm_local_3clases.json"
    gold_path = raiz / "resultados/estandar_oro/estandar_oro_927.csv"

    corpus = pd.DataFrame(json.loads(dataset.read_text(encoding="utf-8")))
    gold = pd.read_csv(gold_path)
    corpus["voto_ensamble"] = corpus["voto_ensamble"].str.strip().str.capitalize()
    entrenamiento = corpus.loc[
        ~corpus["idx"].isin(gold["idx"])
        & corpus["text"].notna()
        & corpus["parent_asin"].notna(),
        ["idx", "parent_asin", "text", "voto_ensamble"],
    ].copy()

    assert len(corpus) == 58_108
    assert len(gold) == 927
    assert len(entrenamiento) == N_ENTRENAMIENTO
    assert set(entrenamiento["idx"]).isdisjoint(gold["idx"])
    return entrenamiento


def resumir_folds(detalle):
    agrupado = detalle.groupby(["Clasificador", "Representación"], sort=False)
    resumen = agrupado[METRICAS].agg(["mean", "std"]).reset_index()
    resumen.columns = [
        columna if isinstance(columna, str) else "_".join(parte for parte in columna if parte)
        for columna in resumen.columns
    ]
    resumen.columns = [
        columna.replace("_mean", " media").replace("_std", " DE")
        for columna in resumen.columns
    ]
    resumen.insert(2, "Folds", agrupado.size().to_numpy())
    return resumen.sort_values(
        ["F1 macro media", "Kappa media"], ascending=False
    ).reset_index(drop=True)


def comprobar_resultados(detalle, resumen, predicciones, entrenamiento, fold_por_idx):
    assert len(detalle) == N_FOLDS * len(CLASIFICADORES) * len(REPRESENTACIONES)
    assert detalle["Fold"].nunique() == N_FOLDS
    assert detalle.groupby(["Clasificador", "Representación"]).size().eq(N_FOLDS).all()
    assert detalle[METRICAS].notna().all().all()
    assert resumen["Folds"].eq(N_FOLDS).all()
    assert len(predicciones) == len(entrenamiento)
    assert predicciones["idx"].is_unique
    assert set(predicciones["idx"]) == set(entrenamiento["idx"])
    assert fold_por_idx.groupby("parent_asin")["Fold"].nunique().eq(1).all()


def guardar_resultados(
    raiz,
    detalle,
    resumen,
    predicciones,
    folds,
    detalles_representaciones,
    diagnostico,
    segundos,
):
    salida = raiz / "resultados/clasificadores"
    salida.mkdir(parents=True, exist_ok=True)
    rutas = {
        "detalle": salida / "validacion_cruzada_10_folds_detalle.csv",
        "resumen": salida / "validacion_cruzada_10_folds_resumen.csv",
        "predicciones": salida / "predicciones_oof_10_folds.csv",
        "reporte": salida / "reporte_validacion_cruzada_10_folds.json",
    }
    detalle.to_csv(rutas["detalle"], index=False, encoding="utf-8-sig")
    resumen.to_csv(rutas["resumen"], index=False, encoding="utf-8-sig")
    predicciones.to_csv(rutas["predicciones"], index=False, encoding="utf-8-sig")

    huellas = {
        nombre: hashlib.sha256(ruta.read_bytes()).hexdigest()
        for nombre, ruta in rutas.items()
        if nombre != "reporte"
    }
    reporte = {
        "generado_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "objetivo": "Estabilidad interna frente a las pseudoetiquetas del ensamble local",
        "metodo": "StratifiedGroupKFold",
        "n_splits": N_FOLDS,
        "shuffle": True,
        "semilla": SEMILLA,
        "grupo": "parent_asin",
        "entrenamiento": N_ENTRENAMIENTO,
        "productos": int(predicciones["parent_asin"].nunique()),
        "representaciones_ajustadas_dentro_de_cada_fold": True,
        "estandar_oro_usado_en_folds": False,
        "segundos_totales": segundos,
        "folds": folds,
        "representaciones": detalles_representaciones,
        "diagnostico": diagnostico,
        "seleccion": resumen.iloc[0].to_dict(),
        "sha256": huellas,
    }
    rutas["reporte"].write_text(
        json.dumps(
            reporte,
            ensure_ascii=False,
            indent=2,
            default=lambda valor: valor.item()
            if isinstance(valor, np.generic)
            else str(valor),
        ),
        encoding="utf-8",
    )
    return rutas


def ejecutar(raiz=None):
    raiz = Path(raiz).resolve() if raiz else RAIZ
    entrenamiento = cargar_entrenamiento(raiz)
    divisor = StratifiedGroupKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=SEMILLA,
    )
    objetivo = entrenamiento["voto_ensamble"]
    grupos = entrenamiento["parent_asin"]

    detalle_folds = []
    predicciones_folds = []
    folds = []
    detalles_representaciones = []
    diagnostico = []
    inicio_total = time.perf_counter()

    for fold, (indices_entrenamiento, indices_validacion) in enumerate(
        divisor.split(entrenamiento, objetivo, grupos), start=1
    ):
        datos_entrenamiento = entrenamiento.iloc[indices_entrenamiento].copy()
        datos_validacion = entrenamiento.iloc[indices_validacion].copy()
        datos_validacion["voto_humano_final"] = datos_validacion["voto_ensamble"]
        grupos_entrenamiento = set(datos_entrenamiento["parent_asin"])
        grupos_validacion = set(datos_validacion["parent_asin"])
        assert grupos_entrenamiento.isdisjoint(grupos_validacion)

        print(
            f"\nFold {fold}/{N_FOLDS}: "
            f"entrenamiento={len(datos_entrenamiento):,}, "
            f"validación={len(datos_validacion):,}, "
            f"productos={len(grupos_validacion):,}"
        )
        matrices, detalles = construir_representaciones(
            datos_entrenamiento, datos_validacion
        )
        comparacion, predicciones, avisos = evaluar_combinaciones(
            matrices, datos_entrenamiento, datos_validacion
        )
        comparacion.insert(0, "Fold", fold)
        predicciones.insert(0, "Fold", fold)
        predicciones.insert(2, "parent_asin", datos_validacion["parent_asin"].to_numpy())
        predicciones = predicciones.rename(
            columns={"voto_humano_final": "voto_ensamble"}
        )
        detalle_folds.append(comparacion)
        predicciones_folds.append(predicciones)

        distribucion = datos_validacion["voto_ensamble"].value_counts().to_dict()
        folds.append(
            {
                "fold": fold,
                "entrenamiento": len(datos_entrenamiento),
                "validacion": len(datos_validacion),
                "productos_validacion": len(grupos_validacion),
                "distribucion_validacion": distribucion,
            }
        )
        detalles_representaciones.append({"fold": fold, **detalles})
        diagnostico.extend({"fold": fold, **fila} for fila in avisos)

    detalle = pd.concat(detalle_folds, ignore_index=True)
    predicciones = pd.concat(predicciones_folds, ignore_index=True).sort_values("idx")
    resumen = resumir_folds(detalle)
    fold_por_idx = predicciones[["idx", "parent_asin", "Fold"]]
    comprobar_resultados(
        detalle, resumen, predicciones, entrenamiento, fold_por_idx
    )
    segundos = time.perf_counter() - inicio_total
    rutas = guardar_resultados(
        raiz,
        detalle,
        resumen,
        predicciones,
        folds,
        detalles_representaciones,
        diagnostico,
        segundos,
    )
    print("\nMejores combinaciones por F1 macro media:")
    print(
        resumen[
            [
                "Clasificador",
                "Representación",
                "F1 macro media",
                "F1 macro DE",
                "Kappa media",
                "Kappa DE",
            ]
        ].head(8).to_string(index=False)
    )
    print(f"\nTiempo total: {segundos / 60:.1f} min")
    for nombre, ruta in rutas.items():
        print(f"{nombre}: {ruta}")
    return detalle, resumen, predicciones


def main():
    parser = argparse.ArgumentParser(
        description="Valida 16 combinaciones con 10 folds agrupados por producto."
    )
    parser.add_argument("--proyecto", type=Path, default=RAIZ)
    argumentos = parser.parse_args()
    ejecutar(argumentos.proyecto)


if __name__ == "__main__":
    main()
