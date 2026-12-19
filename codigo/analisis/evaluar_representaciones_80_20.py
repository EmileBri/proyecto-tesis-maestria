"""Compara cuatro representaciones en la misma división estratificada 80/20."""

import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight

from evaluar_clasificadores_representaciones import (
    CLASES,
    CLASIFICADORES,
    REPRESENTACIONES,
    ajustar,
    cargar_datos,
    construir_representaciones,
    crear_clasificador,
    encontrar_raiz,
    medir,
)


SEMILLA = 42


def ejecutar(raiz=None):
    raiz = Path(raiz).resolve() if raiz else encontrar_raiz()
    _, datos, _ = cargar_datos(raiz)
    desarrollo, prueba = train_test_split(
        datos,
        test_size=0.20,
        stratify=datos["voto_ensamble"],
        random_state=SEMILLA,
    )
    assert len(desarrollo) == 45_744
    assert len(prueba) == 11_437
    assert set(desarrollo["idx"]).isdisjoint(prueba["idx"])

    matrices, detalles = construir_representaciones(desarrollo, prueba)
    y_desarrollo = desarrollo["voto_ensamble"]
    y_prueba = prueba["voto_ensamble"]
    pesos = compute_sample_weight("balanced", y_desarrollo)
    predicciones = prueba[["idx", "voto_ensamble"]].copy()
    filas = []
    diagnostico = []

    for clasificador in CLASIFICADORES:
        for representacion in REPRESENTACIONES:
            X_desarrollo, X_prueba, tipo = matrices[representacion]
            modelo, usar_pesos = crear_clasificador(clasificador, tipo)
            y_ajuste = y_desarrollo
            id_a_clase = None
            if clasificador == "MLP":
                clase_a_id = {clase: numero for numero, clase in enumerate(CLASES)}
                id_a_clase = np.asarray(CLASES)
                y_ajuste = y_desarrollo.map(clase_a_id)

            inicio = time.perf_counter()
            with warnings.catch_warnings(record=True) as avisos:
                warnings.simplefilter("always", ConvergenceWarning)
                ajustar(modelo, X_desarrollo, y_ajuste, usar_pesos, pesos)

            for conjunto, X, y_real in [
                ("Entrenamiento 80 %", X_desarrollo, y_desarrollo),
                ("Prueba pseudoetiquetada 20 %", X_prueba, y_prueba),
            ]:
                predicha = modelo.predict(X)
                if id_a_clase is not None:
                    predicha = id_a_clase[predicha.astype(int)]
                filas.append(
                    {
                        "Clasificador": clasificador,
                        "Representación": representacion,
                        "Conjunto": conjunto,
                        "n": len(y_real),
                        **medir(y_real, predicha),
                    }
                )
                if conjunto.startswith("Prueba"):
                    predicciones[f"{clasificador} | {representacion}"] = predicha

            segundos = time.perf_counter() - inicio
            diagnostico.append(
                {
                    "clasificador": clasificador,
                    "representacion": representacion,
                    "segundos": segundos,
                    "advertencia_convergencia": any(
                        issubclass(aviso.category, ConvergenceWarning)
                        for aviso in avisos
                    ),
                }
            )
            prueba_actual = filas[-1]
            print(
                f"{clasificador:20s} | {representacion:9s} | "
                f"F1 prueba={prueba_actual['F1 macro']:.3f} | {segundos:.1f} s"
            )

    metricas = pd.DataFrame(filas)
    assert len(metricas) == 32
    assert metricas.groupby("Conjunto")["n"].first().to_dict() == {
        "Entrenamiento 80 %": 45_744,
        "Prueba pseudoetiquetada 20 %": 11_437,
    }
    assert metricas.drop(columns=["Clasificador", "Representación", "Conjunto"]).notna().all().all()

    salida = raiz / "resultados/clasificadores"
    metricas.to_csv(
        salida / "metricas_representaciones_80_20.csv",
        index=False,
        encoding="utf-8-sig",
    )
    predicciones.to_csv(
        salida / "predicciones_representaciones_prueba_20.csv",
        index=False,
        encoding="utf-8-sig",
    )
    reporte = {
        "generado_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "semilla": SEMILLA,
        "pseudoetiquetas": len(datos),
        "desarrollo": len(desarrollo),
        "prueba": len(prueba),
        "estratificacion": "por reseña y voto del ensamble",
        "estandar_oro_usado": False,
        "representaciones": detalles,
        "diagnostico": diagnostico,
    }
    (salida / "reporte_representaciones_80_20.json").write_text(
        json.dumps(reporte, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return metricas


if __name__ == "__main__":
    resultado = ejecutar()
    print("\nResultados de prueba")
    print(
        resultado[resultado["Conjunto"].str.startswith("Prueba")]
        .round(3)
        .to_string(index=False)
    )
