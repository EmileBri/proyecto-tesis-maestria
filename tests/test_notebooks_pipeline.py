"""Pruebas offline de estructura, sintaxis e higiene de los 24 cuadernos del pipeline."""

from __future__ import annotations

import ast
import json
import re
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DIR_NB = RAIZ / "notebooks"

CUADERNOS_ESPERADOS = [
    "00_inicio_y_demo.ipynb",
    "01_datos_y_estandar_oro/01_exploracion_corpus_agricola.ipynb",
    "01_datos_y_estandar_oro/02_muestreo_y_formularios_oro.ipynb",
    "01_datos_y_estandar_oro/03_consolidacion_estandar_oro_927_y_492.ipynb",
    "02_etiquetado_llm/01_comparativa_llms_anotadores.ipynb",
    "02_etiquetado_llm/02_pseudoetiquetado_masivo_57k_colab.ipynb",
    "03_modelos_clasicos/01_representaciones_y_clasificadores_clasicos.ipynb",
    "03_modelos_clasicos/02_word2vec_300d_y_lstm_secuencial.ipynb",
    "04_transformers_y_sweetspot/01_transformers_e_hibridos_h1_h4_colab.ipynb",
    "04_transformers_y_sweetspot/02_control_sobreajuste_sweetspot.ipynb",
    "04_transformers_y_sweetspot/03_exportacion_modelos_demo_v5_colab.ipynb",
    "05_operadores_espectrales/01_fundamentos_y_diagnostico_espectral.ipynb",
    "05_operadores_espectrales/02_experimentos_12_variantes_y_fase_b_colab.ipynb",
    "05_operadores_espectrales/03_fourier_1d_paso_a_paso.ipynb",
    "05_operadores_espectrales/04_wavelet_haar_1d.ipynb",
    "05_operadores_espectrales/05_dct_ii_1d.ipynb",
    "05_operadores_espectrales/06_stft_ventana_corta_1d.ipynb",
    "05_operadores_espectrales/07_fft_ifft_aprendible_1d.ipynb",
    "06_pasto_v2_y_ood/01_transferencia_ood_4familias.ipynb",
    "06_pasto_v2_y_ood/02_pasto_v2_limpieza_contexto_y_piloto_ab.ipynb",
    "06_pasto_v2_y_ood/03_pasto_v2_entrenamiento_v2a_v2b_y_ablacion.ipynb",
    "07_estadistica_errores_y_replicas/01_analisis_errores_oro927.ipynb",
    "07_estadistica_errores_y_replicas/02_analisis_estadistico_corpus_y_modelos.ipynb",
    "07_estadistica_errores_y_replicas/03_replica_semillas_vegetales_125k.ipynb",
]

PATRON_SECRETO = re.compile(
    r"(hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AIza[A-Za-z0-9_-]{30,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})"
)
PATRON_RUTA_LOCAL = re.compile(r"/Users/[A-Za-z0-9._-]+/")
RUTAS_PROHIBIDAS = (
    "codigo/",
    "modelo_fourier_colab",
    "resultados/estandar_oro/",
    "datos/etiquetados/",
    "resultados/clasificadores/",
)


def _limpiar_magics(src: str) -> str:
    return "\n".join(
        line if not line.lstrip().startswith(("%", "!")) else "pass"
        for line in src.splitlines()
    )


class TestNotebooksPipeline(unittest.TestCase):
    def test_cuadernos_completos_y_limpios(self) -> None:
        encontrados = sorted(
            str(p.relative_to(DIR_NB).as_posix())
            for p in DIR_NB.rglob("*.ipynb")
            if ".ipynb_checkpoints" not in p.parts
        )
        self.assertEqual(encontrados, sorted(CUADERNOS_ESPERADOS))

        for rel in CUADERNOS_ESPERADOS:
            ruta = DIR_NB / rel
            nb = json.loads(ruta.read_text(encoding="utf-8"))
            self.assertIn("cells", nb, f"JSON sin celdas en {rel}")
            self.assertNotIn("widgets", nb.get("metadata", {}), f"metadata.widgets residual en {rel}")

            for i, celda in enumerate(nb["cells"]):
                src = "".join(celda.get("source", []))
                for prohibida in RUTAS_PROHIBIDAS:
                    self.assertNotIn(prohibida, src, f"Ruta obsoleta '{prohibida}' en {rel}[{i}]")
                self.assertIsNone(PATRON_RUTA_LOCAL.search(src), f"Ruta local en {rel}[{i}]")
                self.assertIsNone(PATRON_SECRETO.search(src), f"Posible token en {rel}[{i}]")
                if celda.get("cell_type") == "code":
                    ast.parse(_limpiar_magics(src))
                    for out in celda.get("outputs", []):
                        self.assertNotEqual(
                            out.get("output_type"),
                            "error",
                            f"Celda con error en {rel}[{i}]: {out.get('evalue')}",
                        )
                        if "text" in out:
                            txt = "".join(out["text"]) if isinstance(out["text"], list) else str(out["text"])
                            self.assertIsNone(PATRON_RUTA_LOCAL.search(txt), f"Ruta local en salida {rel}[{i}]")
                            self.assertIsNone(PATRON_SECRETO.search(txt), f"Posible token en salida {rel}[{i}]")
                            self.assertNotIn(
                                "unauthenticated requests to the HF Hub",
                                txt,
                                f"Advertencia HF Hub residual en salida {rel}[{i}]",
                            )
                        data = out.get("data", {})
                        if isinstance(data, dict):
                            self.assertNotIn(
                                "application/vnd.jupyter.widget-view+json",
                                data,
                                f"Widget residual en salida {rel}[{i}]",
                            )
                            for mime, val in data.items():
                                if mime.startswith("image/"):
                                    continue
                                txt = "".join(val) if isinstance(val, list) else str(val)
                                self.assertIsNone(PATRON_RUTA_LOCAL.search(txt), f"Ruta local en {mime} de {rel}[{i}]")
                                self.assertIsNone(PATRON_SECRETO.search(txt), f"Posible token en {mime} de {rel}[{i}]")


if __name__ == "__main__":
    unittest.main()
