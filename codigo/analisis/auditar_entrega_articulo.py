#!/usr/bin/env python3
"""Comprueba separación de datos y artefactos de la entrega."""

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import nbformat
import pandas as pd


RAIZ = Path(__file__).resolve().parents[2]


def sha256(ruta):
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def main():
    resultados = RAIZ / "resultados/clasificadores"
    articulo = RAIZ / "documentos/articulo_springer"
    demo = RAIZ / "codigo/demo_sentimientos_agricolas"
    guias = RAIZ / "output/pdf"

    metricas = pd.read_csv(resultados / "protocolo_80_20_metricas.csv")
    resumen = pd.read_csv(resultados / "protocolo_80_20_resumen.csv")
    predicciones = pd.read_csv(resultados / "protocolo_80_20_predicciones.csv")
    protocolo = json.loads(
        (resultados / "reporte_protocolo_80_20.json").read_text(encoding="utf-8")
    )
    lstm = pd.read_csv(resultados / "lstm_80_20_metricas.csv")
    reporte_lstm = json.loads(
        (resultados / "reporte_lstm_80_20.json").read_text(encoding="utf-8")
    )

    assert set(resumen["Modelo"]) == {
        "Naive Bayes",
        "SVM lineal",
        "Regresión logística",
        "MLP",
    }
    esperados = {
        "Entrenamiento 80 %": 45_744,
        "Prueba pseudoetiquetada 20 %": 11_437,
        "Estándar de oro": 927,
    }
    for conjunto, n in esperados.items():
        assert metricas.query("Conjunto == @conjunto")["n"].eq(n).all()
        assert lstm.query("Conjunto == @conjunto")["n"].eq(n).all()
    assert protocolo["folds"] == 10
    assert protocolo["estandar_oro_usado_en_entrenamiento"] is False
    assert protocolo["estandar_oro_usado_en_seleccion"] is False
    assert reporte_lstm["estandar_oro_usado_en_entrenamiento"] is False
    assert reporte_lstm["estandar_oro_usado_en_seleccion"] is False
    assert predicciones.query("Conjunto == 'Estándar de oro'")["idx"].nunique() == 927

    artefacto = joblib.load(demo / "modelo/tfidf_regresion_logistica.joblib")
    metadatos = artefacto["metadatos"]
    assert metadatos["version"] == "4.0"
    assert "ajuste_humano" not in artefacto
    assert metadatos["entrenamiento"] == 57_181
    assert metadatos["evaluacion"] == 927
    assert metadatos["etiquetas_humanas_entrenamiento"] == 0

    notebooks = sorted((RAIZ / "notebooks").rglob("*.ipynb"))
    for ruta in notebooks:
        nbformat.validate(nbformat.read(ruta, as_version=4))

    tex = (articulo / "main.tex").read_text(encoding="utf-8")
    for fragmento in (
        "Trabajos relacionados",
        "45,744",
        "11,437",
        "10 folds",
        "prueba externa",
        "LSTM",
        "Capturas de la demo",
    ):
        assert fragmento in tex
    assert "Ajuste con el estándar de oro" not in tex
    assert "capa final se ajustó con las 927" not in tex
    assert ";" not in tex

    for figura in ("demo_prediccion.png", "demo_ranking.png", "metodologia.png"):
        assert (articulo / "figuras" / figura).stat().st_size > 20_000

    for guia in (
        "guia_demo_sentimientos_agricolas.pdf",
        "guia_codigo_demo_sentimientos_agricolas.pdf",
    ):
        assert (guias / guia).stat().st_size > 5_000

    ruta_pdf = articulo / "main.pdf"
    ruta_zip = articulo / "articulo_springer_es.zip"
    assert ruta_pdf.stat().st_size > 400_000
    with zipfile.ZipFile(ruta_zip) as archivo_zip:
        assert archivo_zip.testzip() is None
        assert {"main.tex", "main.pdf", "referencias.bib"}.issubset(
            archivo_zip.namelist()
        )

    reporte = {
        "generado_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "estado": "correcto",
        "protocolo": {
            "desarrollo": 45_744,
            "prueba_pseudoetiquetada": 11_437,
            "folds": 10,
            "modelos_clasicos": len(resumen),
            "lstm": True,
            "gold_solo_prueba": True,
        },
        "demo": {
            "version": metadatos["version"],
            "pruebas": "correctas",
            "guias_pdf": 2,
        },
        "notebooks_validos": len(notebooks),
        "pdf": {"bytes": ruta_pdf.stat().st_size, "sha256": sha256(ruta_pdf)},
        "zip": {"bytes": ruta_zip.stat().st_size, "sha256": sha256(ruta_zip)},
    }
    salida = RAIZ / "resultados/consolidacion/auditoria_entrega_articulo.json"
    salida.write_text(
        json.dumps(reporte, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Auditoría correcta: {salida}")


if __name__ == "__main__":
    main()
