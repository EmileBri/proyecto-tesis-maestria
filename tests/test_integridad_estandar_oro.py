"""Pruebas de integridad del estándar de oro humano y tablas maestras de resultados."""

from __future__ import annotations

import csv
import json
import unittest
from collections import Counter
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
HASH_PASTO_V2 = "c01e865d37cf1a2b424a75e53a24fc189ede24574afa86de12d6865ac4d20001"


class TestIntegridadDatosYResultados(unittest.TestCase):
    def test_estandar_oro_927_y_balanceado_492(self) -> None:
        ruta_927 = RAIZ / "resultados" / "01_estandar_oro" / "estandar_oro_927.csv"
        ruta_492 = RAIZ / "resultados" / "01_estandar_oro" / "muestra_balanceada.csv"
        self.assertTrue(ruta_927.exists(), "Falta estandar_oro_927.csv")
        self.assertTrue(ruta_492.exists(), "Falta muestra_balanceada.csv")

        with ruta_927.open(encoding="utf-8-sig", newline="") as f:
            filas_927 = list(csv.DictReader(f))
        with ruta_492.open(encoding="utf-8-sig", newline="") as f:
            filas_492 = list(csv.DictReader(f))

        self.assertEqual(len(filas_927), 927)
        self.assertEqual(len(filas_492), 492)
        self.assertIn("voto_humano_final", filas_927[0])
        self.assertIn("voto_humano_final", filas_492[0])

        idxs_927 = [r["idx"] for r in filas_927]
        self.assertEqual(len(idxs_927), len(set(idxs_927)), "Hay idx duplicados en Oro 927")
        self.assertTrue(all((r.get("text") or "").strip() for r in filas_927), "Hay textos vacíos en Oro 927")

        conteos_927 = Counter(r["voto_humano_final"] for r in filas_927)
        self.assertEqual(
            dict(conteos_927),
            {"Positivo": 521, "Neutral": 242, "Negativo": 164},
        )

        # Balanceo dinámico por el mínimo de clase en Oro 927.
        min_clase = min(conteos_927.values())
        conteos_492 = Counter(r["voto_humano_final"] for r in filas_492)
        self.assertEqual(set(conteos_492.values()), {min_clase})
        self.assertEqual(len(filas_492), min_clase * len(conteos_927))

        # Cero empates pendientes dentro de la base oficial.
        if "empate_pendiente" in filas_927[0]:
            pendientes = [r for r in filas_927 if str(r["empate_pendiente"]).lower() in {"true", "1", "si", "sí"}]
            self.assertEqual(len(pendientes), 0)

    def test_tablas_canonicas_y_hash_pasto_v2(self) -> None:
        esperadas = [
            RAIZ / "resultados" / "03_sweetspot" / "resumen_sweetspot_optimos.csv",
            RAIZ / "resultados" / "04_espectrales" / "nb2_faseB_10folds_resumen.csv",
            RAIZ / "resultados" / "05_pasto_v2" / "02_gate_oro927_492_comparativa_ab.csv",
            RAIZ / "resultados" / "05_pasto_v2" / "06_tabla_maestra_v1_vs_v2a_vs_v2b.csv",
            RAIZ / "resultados" / "05_pasto_v2" / "06_ood_4000_v1_vs_v2a_vs_v2b.csv",
        ]
        for ruta in esperadas:
            self.assertTrue(ruta.exists(), f"Falta tabla de resultados: {ruta}")
            with ruta.open(encoding="utf-8-sig", newline="") as f:
                filas = list(csv.reader(f))
            self.assertGreater(len(filas), 2, f"Tabla vacía: {ruta}")

        meta_v2 = json.loads(
            (RAIZ / "resultados" / "05_pasto_v2" / "03_metadatos_particion_pasto_v2.json").read_text(encoding="utf-8")
        )
        self.assertEqual(meta_v2["sha256_10folds_pasto_v2"], HASH_PASTO_V2)


if __name__ == "__main__":
    unittest.main()
