#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interfaz de línea de comandos (CLI) para clasificar reseñas agrícolas en inglés
desde texto directo o desde archivos HTML guardados de Amazon.

Ejemplos:
  python codigo/demo_sentimientos_agricolas/predecir_cli.py --listar-modelos
  python codigo/demo_sentimientos_agricolas/predecir_cli.py --texto "Seeds sprouted in 5 days and filled every bare spot."
  python codigo/demo_sentimientos_agricolas/predecir_cli.py --html codigo/demo_sentimientos_agricolas/ejemplos/producto_semillas_a.html --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BASE_DEMO = Path(__file__).resolve().parent
if str(BASE_DEMO) not in sys.path:
    sys.path.insert(0, str(BASE_DEMO))

from motor_v5 import MotorSentimientosV5


def _extraer_html(ruta_html: Path) -> list[str]:
    from app import extraer_resenas_archivo

    return [r["texto"] for r in extraer_resenas_archivo(ruta_html)]


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Clasifica sentimiento (Positivo, Neutral, Negativo) en reseñas agrícolas."
    )
    parser.add_argument(
        "--texto",
        action="append",
        help="Reseña en inglés a clasificar (puede repetirse varias veces).",
    )
    parser.add_argument(
        "--html",
        type=Path,
        help="Archivo HTML guardado de un producto de Amazon para extraer y clasificar reseñas.",
    )
    parser.add_argument(
        "--modelo",
        default=None,
        help="Clave del modelo disponible (consultar con --listar-modelos).",
    )
    parser.add_argument(
        "--listar-modelos",
        action="store_true",
        help="Muestra los modelos disponibles en este entorno y sale.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="salida_json",
        help="Imprime los resultados en formato JSON estructurado.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = construir_parser()
    args = parser.parse_args(argv)
    motor = MotorSentimientosV5()

    if args.listar_modelos:
        modelos = [
            {
                "clave": k,
                "nombre": motor.meta["modelos"][k]["nombre"],
                "por_defecto": k == motor.modelo_defecto,
            }
            for k in motor.claves
        ]
        if args.salida_json:
            print(json.dumps({"modelos": modelos}, ensure_ascii=False, indent=2))
        else:
            for item in modelos:
                marca = " [por defecto]" if item["por_defecto"] else ""
                print(f"- {item['clave']}: {item['nombre']}{marca}")
        return 0

    textos: list[str] = []
    if args.texto:
        textos.extend(t.strip() for t in args.texto if t and t.strip())
    if args.html:
        if not args.html.exists():
            parser.error(f"No se encontró el archivo HTML: {args.html}")
        textos.extend(_extraer_html(args.html))

    if not textos:
        parser.error("Proporciona al menos --texto, --html o --listar-modelos.")

    clave_usada, info = motor.info_modelo(args.modelo)
    resultados = motor.predecir(textos, clave=clave_usada)

    if args.salida_json:
        payload = {
            "modelo_clave": clave_usada,
            "modelo_nombre": info["nombre"],
            "total": len(resultados),
            "resultados": resultados,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"Modelo: {info['nombre']} ({clave_usada}) | Reseñas: {len(resultados)}")
        for idx, res in enumerate(resultados, start=1):
            aviso = " [revisar]" if res["requiere_revision"] else ""
            print(
                f"{idx}. [{res['prediccion']}] conf={res['confianza']:.3f} "
                f"margen={res['margen']:.3f}{aviso} | {res['texto']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
