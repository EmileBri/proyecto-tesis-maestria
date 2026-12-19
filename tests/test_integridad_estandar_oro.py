"""Pruebas de integridad del estándar de oro humano y tablas maestras de resultados."""

from __future__ import annotations

import csv
import unittest
from collections import Counter
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


class TestIntegridadDatosYResultados(unittest.TestCase):
    def test_estandar_oro_927_y_balanceado_492(self) -> None:
        ruta_927 = RAIZ / "resultados" / "estandar_oro" / "estandar_oro_927.csv"
        ruta_492 = RAIZ / "resultados" / "estandar_oro" / "muestra_balanceada.csv"
        self.assertTrue(ruta_927.exists(), "Falta estandar_oro_927.csv")
        self.assertTrue(ruta_492.exists(), "Falta muestra_balanceada.csv")

        with ruta_927.open(encoding="utf-8-sig", newline="") as f:
            filas_927 = list(csv.DictReader(f))
        with ruta_492.open(encoding="utf-8-sig", newline="") as f:
            filas_492 = list(csv.DictReader(f))

        self.assertEqual(len(filas_927), 927)
        self.assertEqual(len(filas_492), 492)

        col_etiqueta = next(
            c for c in filas_492[0].keys() if "humano" in c.lower() or "oro" in c.lower() or "etiqueta" in c.lower()
        )
        conteos = Counter(r[col_etiqueta] for r in filas_492)
        self.assertEqual(set(conteos.values()), {164})

    def test_tablas_canonicas_presentes(self) -> None:
        esperadas = [
            RAIZ / "resultados" / "sweetspot_hiperparametros" / "resumen_sweetspot_optimos.csv",
            RAIZ / "resultados" / "investigacion_espectral" / "nb2_faseB_10folds_resumen.csv",
            RAIZ / "resultados" / "pasto_v2" / "02_gate_oro927_492_comparativa_ab.csv",
            RAIZ / "resultados" / "pasto_v2" / "06_tabla_maestra_v1_vs_v2a_vs_v2b.csv",
            RAIZ / "resultados" / "pasto_v2" / "06_ood_4000_v1_vs_v2a_vs_v2b.csv",
        ]
        for ruta in esperadas:
            self.assertTrue(ruta.exists(), f"Falta tabla de resultados: {ruta}")
            with ruta.open(encoding="utf-8-sig", newline="") as f:
                filas = list(csv.reader(f))
            self.assertGreater(len(filas), 2, f"Tabla vacía: {ruta}")


if __name__ == "__main__":
    unittest.main()
