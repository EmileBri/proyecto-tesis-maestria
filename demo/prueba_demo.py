import argparse
import csv
from pathlib import Path

from app import (
    BASE,
    DEMO,
    ETIQUETAS,
    MOTOR,
    clasificar_html,
    clasificar_texto,
    comparar_productos,
    detalle_prediccion,
    grafica_comparacion,
    grafica_producto,
    predecir,
    filas_exportacion,
    guardar_csv,
    panel_modelo,
    resumen_modelo_breve,
    tabla_predicciones,
    tabla_ranking,
)
from html_amazon import extraer_resenas_archivo, extraer_resenas_html


HTML_MINIMO = """
<div data-hook="review">
  <span data-hook="review-star-rating">5 de 5 estrellas</span>
  <a data-hook="reviewTitle">Great seed</a>
  <div data-hook="reviewText">The grass grew quickly and looks healthy.</div>
</div>
<div data-hook="review">
  <span data-hook="review-star-rating">1 de 5 estrellas</span>
  <a data-hook="reviewTitle">No growth</a>
  <div data-hook="reviewText">Nothing germinated after several weeks.</div>
</div>
"""


def main():
    parser = argparse.ArgumentParser(description="Comprueba extractor y modelo.")
    parser.add_argument("--html", type=Path)
    argumentos = parser.parse_args()

    configuracion = DEMO.get_config_file()
    descargas = [
        componente
        for componente in configuracion["components"]
        if componente["type"] == "downloadbutton"
    ]
    assert len(descargas) == 3

    reseñas = extraer_resenas_html(HTML_MINIMO)
    assert len(reseñas) == 2
    assert reseñas[0]["texto"] == "The grass grew quickly and looks healthy."

    resultados = predecir([reseña["texto"] for reseña in reseñas])
    assert all(resultado["prediccion"] in ETIQUETAS for resultado in resultados)
    assert all(
        abs(sum(resultado["probabilidades"].values()) - 1) < 1e-9
        for resultado in resultados
    )
    assert all(0 <= resultado["margen"] <= 1 for resultado in resultados)
    assert all(isinstance(resultado["requiere_revision"], bool) for resultado in resultados)
    etiqueta, texto, estado = detalle_prediccion(resultados[0])
    assert set(etiqueta) == set(ETIQUETAS)
    assert texto == reseñas[0]["texto"]
    assert "clases principales" in estado

    productos = [
        {
            "producto": "Producto A",
            "resultados": resultados,
            "conteos": {"Negativo": 1, "Neutral": 0, "Positivo": 1},
            "porcentajes": {"Negativo": 50.0, "Neutral": 0.0, "Positivo": 50.0},
            "puntaje": 50.0,
            "total": 2,
            "revisiones": 0,
            "porcentaje_revision": 0.0,
        },
        {
            "producto": "Producto B",
            "resultados": resultados[:1],
            "conteos": {"Negativo": 0, "Neutral": 0, "Positivo": 1},
            "porcentajes": {"Negativo": 0.0, "Neutral": 0.0, "Positivo": 100.0},
            "puntaje": 100.0,
            "total": 1,
            "revisiones": 0,
            "porcentaje_revision": 0.0,
        },
    ]
    ranking = tabla_ranking(productos)
    assert ranking.iloc[0]["Producto"] == "Producto B"
    assert list(ranking["Posición"]) == [1, 2]
    tabla = tabla_predicciones(productos)
    assert len(tabla) == 3
    assert "estrellas" not in " ".join(tabla["Texto"]).lower()
    assert list(grafica_producto(productos[0])["Reseñas"]) == [1, 0, 1]
    assert len(grafica_comparacion(productos)) == 6

    _, texto_upd, _, csv_texto = clasificar_texto(
        "The seeds germinated quickly and the lawn looks great."
    )
    assert isinstance(texto_upd, dict) and texto_upd.get("visible") is True
    assert texto_upd.get("value")
    ruta_texto = Path(csv_texto)
    try:
        assert ruta_texto.exists() and ruta_texto.stat().st_size > 0
    finally:
        ruta_texto.unlink(missing_ok=True)

    ruta_csv = Path(guardar_csv(filas_exportacion(productos), "prueba_demo"))
    try:
        with ruta_csv.open(encoding="utf-8-sig", newline="") as archivo_csv:
            filas = list(csv.DictReader(archivo_csv))
        assert len(filas) == 3
        assert filas[0]["producto"] == "Producto B"
        panel = panel_modelo()
        resumen_breve = resumen_modelo_breve()
        entrenamiento_txt = f"{MOTOR.meta.get('entrenamiento_n', 57181):,}"
        oro_n = MOTOR.meta.get("oro_927_n", 927)
        assert "Modelos vigentes integrados" in panel
        assert "10 folds" in panel
        assert f"{entrenamiento_txt} reseñas" in panel
        assert "pseudoetiquetadas" in panel
        assert "Prueba externa con etiquetas humanas" in panel
        assert MOTOR.meta["ensamble_docente"] in resumen_breve
        assert f"Oro Oficial ({oro_n})" in resumen_breve
    finally:
        ruta_csv.unlink(missing_ok=True)

    carpeta_muestras = BASE / "productos"
    archivos_demo = sorted(carpeta_muestras.glob("*.html"))[:5]
    if len(archivos_demo) < 2:
        archivos_demo = sorted((BASE / "ejemplos").glob("*.html"))[:5]
    if len(archivos_demo) >= 2:
        total_esperado = sum(
            len(extraer_resenas_archivo(archivo)) for archivo in archivos_demo
        )
        _, ranking, grafica, detalle, csv_multi = comparar_productos(archivos_demo)
        ruta_multi = Path(csv_multi)
        try:
            assert len(ranking["value"]) == len(archivos_demo)
            assert len(grafica["value"]) == len(archivos_demo) * 3
            assert len(detalle["value"]) == total_esperado
            with ruta_multi.open(encoding="utf-8-sig", newline="") as archivo_csv:
                assert len(list(csv.DictReader(archivo_csv))) == total_esperado
        finally:
            ruta_multi.unlink(missing_ok=True)

    if argumentos.html:
        reales = extraer_resenas_archivo(argumentos.html)
        assert reales, "No se extrajeron reseñas del HTML real."
        resumen, grafica, tabla, etiqueta, texto, estado, csv_html, datos = (
            clasificar_html(argumentos.html)
        )
        ruta_html = Path(csv_html)
        ruta_comp = None
        try:
            assert len(tabla["value"]) == len(reales)
            assert len(grafica["value"]) == 3
            assert len(datos) == len(reales)
            assert set(etiqueta["value"]) == set(ETIQUETAS)
            assert "Reseñas visibles" in resumen
            assert ruta_html.exists()
            comparacion = comparar_productos([argumentos.html, argumentos.html])
            resumen_comparacion, ranking, grafica_ranking, detalle, csv_comparacion = comparacion
            ruta_comp = Path(csv_comparacion)
            assert len(ranking["value"]) == 2
            assert len(grafica_ranking["value"]) == 6
            assert len(detalle["value"]) == len(reales) * 2
            assert "No mide la calidad general" in resumen_comparacion
            assert ruta_comp.exists()
        finally:
            ruta_html.unlink(missing_ok=True)
            if ruta_comp is not None:
                ruta_comp.unlink(missing_ok=True)
        print(f"HTML real: {len(reales)} reseñas extraídas.")

    print("Prueba correcta: extractor y modelo disponibles.")


if __name__ == "__main__":
    main()
