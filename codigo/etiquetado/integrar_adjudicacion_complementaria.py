#!/usr/bin/env python3
"""Valida e integra adjudicaciones complementarias en la fuente activa."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


CLASES = {"Positivo", "Neutral", "Negativo"}


def normalizar_etiqueta(valor: str) -> str:
    return valor.strip().lower().capitalize()


def leer_csv(ruta: Path) -> list[dict[str, str]]:
    with ruta.open(encoding="utf-8-sig", newline="") as archivo:
        return list(csv.DictReader(archivo))


def escribir_csv(ruta: Path, filas: list[dict[str, str]], columnas: list[str]) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("w", encoding="utf-8-sig", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(filas)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("complementaria", type=Path)
    parser.add_argument("activa", type=Path)
    parser.add_argument("--salida-normalizada", type=Path, required=True)
    args = parser.parse_args()

    nuevas_raw = leer_csv(args.complementaria)
    if len(nuevas_raw) != 7:
        raise ValueError(f"Se esperaban 7 adjudicaciones complementarias; hay {len(nuevas_raw)}")

    nuevas = []
    for fila in nuevas_raw:
        etiqueta = normalizar_etiqueta(fila.get("etiqueta_adjudicada", ""))
        if etiqueta not in CLASES:
            raise ValueError(
                f"Etiqueta inválida en pos={fila.get('pos')}: "
                f"{fila.get('etiqueta_adjudicada')!r}"
            )
        nuevas.append(
            {
                "pos": str(int(fila["pos"])),
                "etiqueta_adjudicada": etiqueta,
                "notas": fila.get("notas", "").strip(),
            }
        )

    posiciones_nuevas = [int(fila["pos"]) for fila in nuevas]
    if len(set(posiciones_nuevas)) != len(posiciones_nuevas):
        raise ValueError("La adjudicación complementaria contiene posiciones duplicadas")

    activas = leer_csv(args.activa)
    por_pos = {int(fila["pos"]): fila for fila in activas}
    agregadas = 0
    for fila in nuevas:
        pos = int(fila["pos"])
        if pos in por_pos:
            existente = normalizar_etiqueta(por_pos[pos]["etiqueta_adjudicada"])
            if existente != fila["etiqueta_adjudicada"]:
                raise ValueError(
                    f"Conflicto en pos={pos}: activa={existente}, "
                    f"complementaria={fila['etiqueta_adjudicada']}"
                )
            continue
        activas.append(fila)
        por_pos[pos] = fila
        agregadas += 1

    activas = sorted(activas, key=lambda fila: int(fila["pos"]))
    escribir_csv(
        args.salida_normalizada,
        nuevas,
        ["pos", "etiqueta_adjudicada", "notas"],
    )
    escribir_csv(
        args.activa,
        activas,
        ["pos", "etiqueta_adjudicada", "notas"],
    )
    print(
        f"Validadas={len(nuevas)} | agregadas={agregadas} | "
        f"adjudicaciones_activas={len(activas)}"
    )


if __name__ == "__main__":
    main()
