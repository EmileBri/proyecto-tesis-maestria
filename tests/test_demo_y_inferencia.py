"""Pruebas offline del motor de inferencia, CLI y extractor HTML de la demo."""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DIR_DEMO = RAIZ / "demo"
if str(DIR_DEMO) not in sys.path:
    sys.path.insert(0, str(DIR_DEMO))

from html_amazon import (
    extraer_pagina_html,
    limpiar_nombre_producto,
    validar_archivo_html,
)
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

        with self.assertRaises(ValueError):
            motor.info_modelo("modelo_inexistente")

    def test_respaldo_sin_checkpoints_pytorch(self) -> None:
        """Verifica que un clon limpio sin pesos .pt opere con el modelo lineal incluido."""
        with tempfile.TemporaryDirectory() as tmp:
            dir_v5_limpio = Path(tmp) / "modelo_v5"
            dir_v5_limpio.mkdir()
            shutil.copy2(
                DIR_DEMO / "modelo_v5" / "metadatos_v5.json",
                dir_v5_limpio / "metadatos_v5.json",
            )
            shutil.copy2(
                DIR_DEMO / "modelo_v5" / "tfidf_linearsvc_10k_c01.joblib",
                dir_v5_limpio / "tfidf_linearsvc_10k_c01.joblib",
            )
            motor = MotorSentimientosV5(dir_v5=dir_v5_limpio)
            self.assertEqual(motor.claves, ["tfidf_linearsvc"])
            self.assertEqual(motor.modelo_defecto, "tfidf_linearsvc")
            res = motor.predecir(["Great germination and lush green lawn."])
            self.assertEqual(res[0]["prediccion"], "Positivo")

            # También debe fallar con error claro si faltan v5 y respaldo v4.0.
            with self.assertRaises(FileNotFoundError):
                MotorSentimientosV5(
                    dir_v5=Path(tmp) / "vacio",
                    ruta_legacy=Path(tmp) / "no_existe.joblib",
                )

    def test_extractor_html_casos_borde(self) -> None:
        html = """
        <meta property="og:title" content>
        <title>Amazon.com : Tall Fescue Blend | Amazon.com</title>
        <div data-hook="review">
          <div data-hook="reviewText"><span>Line A</span><br></br><span>Line B.</span></div>
        </div>
        <div data-hook="review">
          <div data-hook="reviewText">Read more instructions before seeding.</div>
        </div>
        <div data-hook="review">
          <div data-hook="reviewText">Unclosed review still kept Read more Report
        """
        pagina = extraer_pagina_html(html)
        textos = [r["texto"] for r in pagina["reseñas"]]
        self.assertEqual(pagina["titulo"], "Amazon.com : Tall Fescue Blend | Amazon.com")
        self.assertEqual(
            limpiar_nombre_producto(pagina["titulo"], Path("fallback.html")),
            "Tall Fescue Blend",
        )
        self.assertEqual(textos[0], "Line A Line B.")
        self.assertEqual(textos[1], "Read more instructions before seeding.")
        self.assertEqual(textos[2], "Unclosed review still kept")

        with self.assertRaises(ValueError):
            validar_archivo_html(DIR_DEMO / "ejemplos")

        html_self_closing = '<meta property="og:title" content="Self Closing Seed" />'
        self.assertEqual(
            extraer_pagina_html(html_self_closing)["titulo"],
            "Self Closing Seed",
        )

    def test_cli_texto_listar_invalido_y_html(self) -> None:
        cli = DIR_DEMO / "predecir_cli.py"
        ejemplo_html = DIR_DEMO / "ejemplos" / "producto_semillas_a.html"
        self.assertTrue(ejemplo_html.exists())

        proc_list = subprocess.run(
            [sys.executable, str(cli), "--listar-modelos", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        lista = json.loads(proc_list.stdout)
        self.assertIn("tfidf_linearsvc", [m["clave"] for m in lista["modelos"]])

        proc_txt = subprocess.run(
            [
                sys.executable,
                str(cli),
                "--modelo",
                "tfidf_linearsvc",
                "--texto",
                "Fast germination and thick green grass.",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        res_txt = json.loads(proc_txt.stdout)
        self.assertEqual(res_txt["total"], 1)
        self.assertEqual(res_txt["resultados"][0]["prediccion"], "Positivo")

        proc_bad = subprocess.run(
            [
                sys.executable,
                str(cli),
                "--modelo",
                "no_existe",
                "--texto",
                "Test review.",
            ],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc_bad.returncode, 0)

        proc_html = subprocess.run(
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
        payload = json.loads(proc_html.stdout)
        self.assertEqual(payload["modelo_clave"], "tfidf_linearsvc")
        self.assertEqual(payload["total"], 3)
        self.assertEqual(len(payload["resultados"]), 3)

    def test_metadatos_v5_consistentes_con_sweetspot(self) -> None:
        meta = json.loads((DIR_DEMO / "modelo_v5" / "metadatos_v5.json").read_text(encoding="utf-8"))
        ruta_ss = RAIZ / "resultados" / "03_sweetspot" / "resumen_sweetspot_optimos.csv"
        with ruta_ss.open(encoding="utf-8-sig", newline="") as f:
            filas = list(csv.DictReader(f))

        mapa_ss = {}
        for fila in filas:
            nombre = fila["modelo_familia"]
            if "LinearSVC" in nombre:
                mapa_ss["tfidf_linearsvc"] = fila
            elif "Kc=64" in nombre:
                mapa_ss["h2_fourier_kc64"] = fila
            elif nombre == "MiniLM-L12":
                mapa_ss["minilm_l12"] = fila

        self.assertEqual(set(mapa_ss.keys()), {"tfidf_linearsvc", "h2_fourier_kc64", "minilm_l12"})
        for clave, fila in mapa_ss.items():
            cv_meta = meta["modelos"][clave]["cv10_sweetspot"]
            self.assertAlmostEqual(cv_meta["val_f1"], float(fila["val_f1_macro"]), places=3)
            self.assertAlmostEqual(cv_meta["test_f1"], float(fila["test_f1_macro"]), places=3)
            self.assertAlmostEqual(cv_meta["oro927_f1"], float(fila["oro927_f1_macro"]), places=3)


if __name__ == "__main__":
    unittest.main()
