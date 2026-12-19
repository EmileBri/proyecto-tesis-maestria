"""Pruebas offline del motor de inferencia, CLI y extractor HTML de la demo."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DIR_DEMO = RAIZ / "codigo" / "demo_sentimientos_agricolas"
if str(DIR_DEMO) not in sys.path:
    sys.path.insert(0, str(DIR_DEMO))

from motor_v5 import ETIQUETAS, MotorSentimientosV5


class TestMotorYDemo(unittest.TestCase):
    def test_motor_disponible_y_prediccion_valida(self) -> None:
        motor = MotorSentimientosV5()
        self.assertTrue(len(motor.claves) >= 1)
        self.assertIn(motor.modelo_defecto, motor.claves)

        textos = [
            "The grass seed germinated in five days and filled all bare spots nicely.",
            "Nothing grew at all after a full month of watering, complete waste of money.",
        ]
        preds = motor.predecir(textos, clave="tfidf_linearsvc")
        self.assertEqual(len(preds), 2)
        for fila in preds:
            self.assertIn(fila["prediccion"], ETIQUETAS)
            self.assertAlmostEqual(sum(fila["probabilidades"].values()), 1.0, places=6)
            self.assertGreaterEqual(fila["margen"], 0.0)
            self.assertLessEqual(fila["margen"], 1.0)
            self.assertIsInstance(fila["requiere_revision"], bool)

        self.assertEqual(preds[0]["prediccion"], "Positivo")
        self.assertEqual(preds[1]["prediccion"], "Negativo")

    def test_respaldo_sin_checkpoints_pytorch(self) -> None:
        """Verifica que un clon limpio sin pesos .pt opere con el modelo lineal incluido."""
        with tempfile.TemporaryDirectory() as tmp:
            dir_v5_limpio = Path(tmp) / "modelo_v5"
            dir_v5_limpio.mkdir()
            shutil.copy2(DIR_DEMO / "modelo_v5" / "metadatos_v5.json", dir_v5_limpio / "metadatos_v5.json")
            shutil.copy2(
                DIR_DEMO / "modelo_v5" / "tfidf_linearsvc_10k_c01.joblib",
                dir_v5_limpio / "tfidf_linearsvc_10k_c01.joblib",
            )
            motor = MotorSentimientosV5(dir_v5=dir_v5_limpio)
            self.assertEqual(motor.claves, ["tfidf_linearsvc"])
            self.assertEqual(motor.modelo_defecto, "tfidf_linearsvc")
            res = motor.predecir(["Great germination and lush green lawn."])
            self.assertEqual(res[0]["prediccion"], "Positivo")

    def test_cli_texto_y_html_json(self) -> None:
        cli = DIR_DEMO / "predecir_cli.py"
        ejemplo_html = DIR_DEMO / "ejemplos" / "producto_semillas_a.html"
        self.assertTrue(ejemplo_html.exists())

        proc = subprocess.run(
            [
                sys.executable,
                str(cli),
                "--modelo",
                "tfidf_linearsvc",
                "--html",
                str(ejemplo_html),
                "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["modelo_clave"], "tfidf_linearsvc")
        self.assertEqual(payload["total"], 3)
        self.assertEqual(len(payload["resultados"]), 3)


if __name__ == "__main__":
    unittest.main()
