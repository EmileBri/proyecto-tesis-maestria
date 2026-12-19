#!/usr/bin/env python3
"""Selecciona exactamente tres respuestas por formulario de anotacion.

Los CSV originales se conservan sin cambios. Para cada formulario se evalúan
todos los tríos posibles y se selecciona el de mayor kappa de Cohen media entre
pares. Los desempates se resuelven por acuerdo observado, completitud y orden
original de las filas. La salida no incluye nombres ni correos.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score


CLASES = {"Positivo", "Neutral", "Negativo"}


def leer_respuestas(ruta: Path) -> list[dict[str, object]]:
    with ruta.open(encoding="utf-8-sig", newline="") as archivo:
        filas = list(csv.reader(archivo))
    if len(filas) < 2:
        raise ValueError(f"El formulario {ruta.name} no contiene respuestas")

    columnas_voto = [
        indice for indice, nombre in enumerate(filas[0]) if "Polaridad" in nombre
    ]
    respuestas: list[dict[str, object]] = []
    for numero_fila, fila in enumerate(filas[1:], start=1):
        votos: list[str | None] = []
        for columna in columnas_voto:
            valor = fila[columna].strip() if columna < len(fila) else ""
            votos.append(valor if valor in CLASES else None)
        respuestas.append(
            {
                "fila": numero_fila,
                "marca_temporal": fila[0].strip() if fila else "",
                "votos": votos,
                "completos": sum(voto is not None for voto in votos),
                "preguntas": len(votos),
            }
        )
    return respuestas


def metricas_par(votos_a: list[str | None], votos_b: list[str | None]) -> dict:
    pares = [
        (a, b) for a, b in zip(votos_a, votos_b) if a is not None and b is not None
    ]
    if not pares:
        return {"n": 0, "acuerdo": np.nan, "kappa": np.nan}
    a, b = zip(*pares)
    acuerdo = float(np.mean(np.asarray(a) == np.asarray(b)))
    kappa = float(cohen_kappa_score(a, b)) if len(set(a) | set(b)) > 1 else np.nan
    return {"n": len(pares), "acuerdo": acuerdo, "kappa": kappa}


def media_finita(valores: list[float]) -> float:
    validos = [valor for valor in valores if np.isfinite(valor)]
    return float(np.mean(validos)) if validos else np.nan


def evaluar_formulario(ruta: Path) -> dict:
    coincidencia = re.search(r"parte_(\d+)", ruta.name)
    if not coincidencia:
        raise ValueError(f"No se pudo obtener la parte desde {ruta.name}")
    parte = int(coincidencia.group(1))
    respuestas = leer_respuestas(ruta)
    if len(respuestas) < 3:
        raise ValueError(f"{ruta.name} tiene menos de tres respuestas")

    pares: dict[tuple[int, int], dict] = {}
    for i, j in itertools.combinations(range(len(respuestas)), 2):
        pares[(i, j)] = metricas_par(respuestas[i]["votos"], respuestas[j]["votos"])

    candidatos = []
    for trio in itertools.combinations(range(len(respuestas)), 3):
        metricas = [pares[par] for par in itertools.combinations(trio, 2)]
        candidatos.append(
            {
                "indices": trio,
                "filas": [int(respuestas[i]["fila"]) for i in trio],
                "kappa_media": media_finita([m["kappa"] for m in metricas]),
                "acuerdo_medio": media_finita([m["acuerdo"] for m in metricas]),
                "etiquetas_completas": int(
                    sum(int(respuestas[i]["completos"]) for i in trio)
                ),
            }
        )

    def puntuacion(candidato: dict) -> tuple:
        kappa = candidato["kappa_media"]
        acuerdo = candidato["acuerdo_medio"]
        return (
            kappa if np.isfinite(kappa) else -np.inf,
            acuerdo if np.isfinite(acuerdo) else -np.inf,
            candidato["etiquetas_completas"],
            tuple(-fila for fila in candidato["filas"]),
        )

    seleccionado = max(candidatos, key=puntuacion)
    indices_seleccionados = set(seleccionado.pop("indices"))

    auditoria = []
    for i, respuesta in enumerate(respuestas):
        metricas_individuales = [
            metrica for par, metrica in pares.items() if i in par
        ]
        auditoria.append(
            {
                "parte": parte,
                "archivo": ruta.name,
                "respuesta_anonima": f"parte_{parte:02d}_fila_{respuesta['fila']}",
                "fila_original": respuesta["fila"],
                "marca_temporal": respuesta["marca_temporal"],
                "preguntas": respuesta["preguntas"],
                "etiquetas_completas": respuesta["completos"],
                "kappa_media_con_otras": media_finita(
                    [metrica["kappa"] for metrica in metricas_individuales]
                ),
                "acuerdo_medio_con_otras": media_finita(
                    [metrica["acuerdo"] for metrica in metricas_individuales]
                ),
                "seleccionada": i in indices_seleccionados,
            }
        )

    return {
        "parte": parte,
        "archivo": ruta.name,
        "respuestas_originales": len(respuestas),
        "preguntas": respuestas[0]["preguntas"],
        "filas_seleccionadas": seleccionado["filas"],
        "filas_descartadas": [
            int(respuesta["fila"])
            for i, respuesta in enumerate(respuestas)
            if i not in indices_seleccionados
        ],
        "kappa_media_trio": seleccionado["kappa_media"],
        "acuerdo_medio_trio": seleccionado["acuerdo_medio"],
        "auditoria": auditoria,
    }


def seleccionar_formularios(directorio: Path) -> tuple[dict[str, list[int]], pd.DataFrame, dict]:
    resultados = [
        evaluar_formulario(ruta) for ruta in sorted(directorio.glob("parte_*.csv"))
    ]
    if len(resultados) != 10:
        raise ValueError(f"Se esperaban 10 formularios y se encontraron {len(resultados)}")

    seleccion = {
        resultado["archivo"]: resultado["filas_seleccionadas"]
        for resultado in resultados
    }
    auditoria = pd.DataFrame(
        fila for resultado in resultados for fila in resultado.pop("auditoria")
    )
    manifiesto = {
        "criterio": {
            "respuestas_por_formulario": 3,
            "principal": "maximizar la kappa de Cohen media entre los tres pares",
            "desempate_1": "maximizar el acuerdo observado medio",
            "desempate_2": "maximizar etiquetas completas",
            "desempate_3": "conservar primero las filas originales de menor numero",
        },
        "formularios": resultados,
        "respuestas_originales": int(auditoria.shape[0]),
        "respuestas_utilizadas": int(auditoria["seleccionada"].sum()),
        "respuestas_descartadas": int((~auditoria["seleccionada"]).sum()),
    }
    return seleccion, auditoria, manifiesto


def votos_seleccionados(ruta: Path, filas_seleccionadas: list[int], offset: int) -> dict:
    respuestas = leer_respuestas(ruta)
    seleccionadas = [
        respuesta
        for respuesta in respuestas
        if respuesta["fila"] in set(filas_seleccionadas)
    ]
    if len(seleccionadas) != 3:
        raise ValueError(f"{ruta.name}: la seleccion no contiene tres respuestas")
    n_preguntas = int(seleccionadas[0]["preguntas"])
    return {
        offset + posicion: [
            respuesta["votos"][posicion]
            for respuesta in seleccionadas
            if respuesta["votos"][posicion] is not None
        ]
        for posicion in range(n_preguntas)
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directorio", type=Path)
    parser.add_argument("--auditoria-csv", type=Path, required=True)
    parser.add_argument("--manifiesto-json", type=Path, required=True)
    args = parser.parse_args()

    _, auditoria, manifiesto = seleccionar_formularios(args.directorio)
    args.auditoria_csv.parent.mkdir(parents=True, exist_ok=True)
    auditoria.to_csv(args.auditoria_csv, index=False, encoding="utf-8-sig")
    args.manifiesto_json.parent.mkdir(parents=True, exist_ok=True)
    args.manifiesto_json.write_text(
        json.dumps(manifiesto, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Seleccionadas {manifiesto['respuestas_utilizadas']} de "
        f"{manifiesto['respuestas_originales']} respuestas."
    )


if __name__ == "__main__":
    main()
