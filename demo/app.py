import argparse
import csv
import re
import tempfile
from html import escape
from pathlib import Path

import gradio as gr
import pandas as pd

from html_amazon import extraer_pagina_archivo
from motor_v5 import MotorSentimientosV5


BASE = Path(__file__).resolve().parent
MARGEN_REVISION = 0.15
ETIQUETAS = ["Negativo", "Neutral", "Positivo"]
ESTILOS = {
    "Negativo": {"color": "#c62828"},
    "Neutral": {"color": "#b26a00"},
    "Positivo": {"color": "#188038"},
}
CSS = """
.gradio-container {
  margin-left: auto !important;
  margin-right: auto !important;
  max-width: 1180px !important;
  padding: 24px 20px 48px !important;
  width: min(96%, 1180px) !important;
}
.encabezado-demo {
  margin: 8px auto 24px;
  max-width: 780px;
  text-align: center;
}
.encabezado-demo h1 { margin-bottom: 8px; }
.encabezado-demo p {
  color: var(--body-text-color-subdued);
  font-size: 1.05rem;
  line-height: 1.55;
}
.nota-modelo {
  background: var(--background-fill-secondary);
  border: 1px solid var(--border-color-primary);
  border-radius: 10px;
  margin: 0 auto 18px;
  max-width: 980px;
  padding: 10px 14px;
  text-align: center;
}
.nota-modelo strong { color: var(--body-text-color); }
.panel-entrada, .panel-resultado {
  min-height: 360px;
}
.panel-resultado {
  border-left: 1px solid var(--border-color-primary);
  padding-left: 18px;
}
.resumen-producto {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
  margin: 8px 0 14px;
}
.resumen-producto .nombre {
  grid-column: 1 / -1;
  text-align: left;
}
.dato-resumen {
  background: var(--block-background-fill);
  border: 1px solid var(--border-color-primary);
  border-radius: 10px;
  padding: 12px 14px;
  text-align: center;
}
.dato-resumen strong { display: block; font-size: 1.45rem; line-height: 1.2; }
.dato-resumen span { color: var(--body-text-color-subdued); font-size: .88rem; }
.nota-alcance {
  color: var(--body-text-color-subdued);
  font-size: .9rem;
  line-height: 1.45;
}
.metricas-modelo {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
  margin: 12px 0;
}
.metrica-modelo {
  background: var(--block-background-fill);
  border: 1px solid var(--border-color-primary);
  border-radius: 10px;
  padding: 10px;
  text-align: center;
}
.metrica-modelo strong { display: block; font-size: 1.35rem; }
.tabla-modelos { border-collapse: collapse; margin-top: 12px; width: 100%; }
.tabla-modelos th, .tabla-modelos td { border-bottom: 1px solid var(--border-color-primary); padding: 8px; text-align: left; }
.tabla-modelos th:nth-child(n+3), .tabla-modelos td:nth-child(n+3) { text-align: right; }
.boton-principal button { width: 100%; }
@media (max-width: 640px) {
  .metricas-modelo { grid-template-columns: 1fr; }
  .panel-entrada, .panel-resultado { min-height: 0; }
  .panel-resultado { border-left: 0; padding-left: 0; }
}
"""


MOTOR = MotorSentimientosV5()


def predecir(textos, modelo_clave=None):
    return MOTOR.predecir(textos, clave=modelo_clave)


def resumir_producto(pagina, modelo_clave=None):
    resultados = predecir([reseña["texto"] for reseña in pagina["reseñas"]], modelo_clave=modelo_clave)
    conteos = {etiqueta: 0 for etiqueta in ETIQUETAS}
    for resultado in resultados:
        conteos[resultado["prediccion"]] += 1
    total = len(resultados)
    porcentajes = {
        etiqueta: 100 * conteos[etiqueta] / total for etiqueta in ETIQUETAS
    }
    puntaje = (
        100 * conteos["Positivo"] + 50 * conteos["Neutral"]
    ) / total
    revisiones = sum(resultado["requiere_revision"] for resultado in resultados)
    return {
        "producto": pagina["producto"],
        "resultados": resultados,
        "conteos": conteos,
        "porcentajes": porcentajes,
        "puntaje": puntaje,
        "total": total,
        "revisiones": revisiones,
        "porcentaje_revision": 100 * revisiones / total,
    }


def ordenar_productos(productos):
    return sorted(
        productos,
        key=lambda producto: (
            -producto["puntaje"],
            -producto["porcentajes"]["Positivo"],
            producto["porcentajes"]["Negativo"],
            -producto["total"],
            producto["producto"].casefold(),
        ),
    )


def tabla_predicciones(productos):
    filas = []
    for producto in productos:
        for numero, resultado in enumerate(producto["resultados"], start=1):
            filas.append(
                {
                    "Producto": producto["producto"],
                    "Reseña": numero,
                    "Texto": resultado["texto"],
                    "Predicción": resultado["prediccion"],
                    "Puntuación interna": f"{resultado['confianza']:.1%}",
                    "Margen": f"{resultado['margen']:.1%}",
                    "Revisión": "Revisar" if resultado["requiere_revision"] else "No",
                }
            )
    return pd.DataFrame(filas)


def tabla_ranking(productos):
    filas = []
    for posicion, producto in enumerate(ordenar_productos(productos), start=1):
        porcentajes = producto["porcentajes"]
        filas.append(
            {
                "Posición": posicion,
                "Producto": producto["producto"],
                "Índice": round(producto["puntaje"], 1),
                "Positivo": f"{porcentajes['Positivo']:.1f}%",
                "Neutral": f"{porcentajes['Neutral']:.1f}%",
                "Negativo": f"{porcentajes['Negativo']:.1f}%",
                "Reseñas": producto["total"],
                "Revisión": f"{producto['porcentaje_revision']:.1f}%",
            }
        )
    return pd.DataFrame(filas)


def grafica_producto(producto):
    return pd.DataFrame(
        {
            "Sentimiento": ETIQUETAS,
            "Reseñas": [producto["conteos"][etiqueta] for etiqueta in ETIQUETAS],
        }
    )


def grafica_comparacion(productos):
    filas = []
    for posicion, producto in enumerate(ordenar_productos(productos), start=1):
        for etiqueta in ETIQUETAS:
            filas.append(
                {
                    "Producto": f"#{posicion}",
                    "Sentimiento": etiqueta,
                    "Porcentaje": producto["porcentajes"][etiqueta],
                }
            )
    return pd.DataFrame(filas)


def detalle_prediccion(resultado, numero=1):
    revision = resultado["requiere_revision"]
    estado = (
        "Revisión sugerida. Las dos clases principales están separadas por "
        f"{resultado['margen']:.1%}, menos que el margen exploratorio de {MARGEN_REVISION:.0%}."
        if revision
        else "Sin señal de revisión. Las dos clases principales están separadas por "
        f"{resultado['margen']:.1%}."
    )
    return (
        resultado["probabilidades"],
        resultado["texto"],
        f"**Reseña {numero}. {estado}**",
    )


def seleccionar_resena(resultados, evento: gr.SelectData):
    if not resultados:
        return {}, "", ""
    indice = evento.index[0] if isinstance(evento.index, (list, tuple)) else evento.index
    indice = max(0, min(int(indice), len(resultados) - 1))
    return detalle_prediccion(resultados[indice], indice + 1)


def resumen_producto_html(producto):
    return f"""
    <section class="resumen-producto">
      <div class="dato-resumen nombre"><strong>{escape(producto['producto'])}</strong><span>Producto identificado</span></div>
      <div class="dato-resumen"><strong>{producto['total']}</strong><span>Reseñas visibles</span></div>
      <div class="dato-resumen"><strong>{producto['revisiones']}</strong><span>Revisión sugerida</span></div>
    </section>
    <p class="nota-alcance">La clasificación usa solo el texto visible en el HTML. Las puntuaciones internas no son probabilidades calibradas de acierto.</p>
    """


def resumen_comparacion_html(productos):
    ordenados = ordenar_productos(productos)
    total = sum(producto["total"] for producto in ordenados)
    primero = ordenados[0]
    return f"""
    <section class="resumen-producto">
      <div class="dato-resumen nombre"><strong>{len(ordenados)} productos comparados</strong><span>{total} reseñas visibles en total</span></div>
      <div class="dato-resumen"><strong>#1</strong><span>Mayor índice observado</span></div>
      <div class="dato-resumen"><strong>{primero['puntaje']:.1f}/100</strong><span>{escape(primero['producto'])}</span></div>
    </section>
    <p class="nota-alcance">El orden describe únicamente el sentimiento de las reseñas visibles. No mide la calidad general del producto.</p>
    """


def guardar_csv(resultados, prefijo="predicciones"):
    campos = [
        "producto",
        "posicion_ranking",
        "numero_resena",
        "texto",
        "prediccion",
        "confianza_interna",
        "margen_dos_clases",
        "revision_sugerida",
        "prob_negativo",
        "prob_neutral",
        "prob_positivo",
        "indice_sentimiento_producto",
    ]
    archivo = tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", prefix=f"{prefijo}_", delete=False,
        encoding="utf-8-sig", newline=""
    )
    with archivo:
        escritor = csv.DictWriter(archivo, fieldnames=campos)
        escritor.writeheader()
        escritor.writerows(resultados)
    return archivo.name


def filas_exportacion(productos):
    ordenados = ordenar_productos(productos)
    filas = []
    for posicion, producto in enumerate(ordenados, start=1):
        for numero, resultado in enumerate(producto["resultados"], start=1):
            probabilidades = resultado["probabilidades"]
            filas.append(
                {
                    "producto": producto["producto"],
                    "posicion_ranking": posicion,
                    "numero_resena": numero,
                    "texto": resultado["texto"],
                    "prediccion": resultado["prediccion"],
                    "confianza_interna": resultado["confianza"],
                    "margen_dos_clases": resultado["margen"],
                    "revision_sugerida": resultado["requiere_revision"],
                    "prob_negativo": probabilidades["Negativo"],
                    "prob_neutral": probabilidades["Neutral"],
                    "prob_positivo": probabilidades["Positivo"],
                    "indice_sentimiento_producto": producto["puntaje"],
                }
            )
    return filas


def _fmt_brecha(valor):
    if valor is None:
        return "no reportada"
    return f"{valor * 100:+.2f} pp"


def panel_modelo(modelo_clave=None):
    clave, info = MOTOR.info_modelo(modelo_clave)
    m_reaj = info["oro_927_reajuste"]
    cv = info["cv10_sweetspot"]
    entrenamiento_n = MOTOR.meta.get("entrenamiento_n", 57181)
    ensamble_doc = MOTOR.meta.get("ensamble_docente", "7B-9B")
    oro_n = MOTOR.meta.get("oro_927_n", 927)
    filas = "".join(
        f"<tr><td>{escape(m['nombre'])}</td>"
        f"<td>{m['cv10_sweetspot']['val_f1']*100:.2f}%</td>"
        f"<td>{m['cv10_sweetspot']['test_f1']*100:.2f}%</td>"
        f"<td>{m['cv10_sweetspot']['oro927_f1']*100:.2f}%</td>"
        f"<td>{_fmt_brecha(m['cv10_sweetspot'].get('brecha_tr_te'))}</td></tr>"
        for k in MOTOR.claves
        for m in [MOTOR.meta["modelos"][k]]
    )
    return f"""
    <h3>Modelo activo (v{escape(str(MOTOR.meta.get('version', '5.0')))})</h3>
    <p>La plataforma opera con <strong>{escape(info['nombre'])}</strong>, reajustado sobre las {entrenamiento_n:,} reseñas en inglés pseudoetiquetadas por <strong>{escape(ensamble_doc)}</strong>. Ninguna etiqueta humana del estándar de oro participó en el entrenamiento ni en la selección de hiperparámetros.</p>
    <h3>Prueba externa con etiquetas humanas (Oro Oficial N={oro_n})</h3>
    <div class="metricas-modelo">
      <div class="metrica-modelo"><strong>{m_reaj['exactitud']*100:.2f}%</strong>Exactitud (reajuste)</div>
      <div class="metrica-modelo"><strong>{m_reaj['f1_macro']*100:.2f}%</strong>F1 macro (reajuste)</div>
      <div class="metrica-modelo"><strong>{m_reaj['kappa']:.3f}</strong>Kappa (reajuste)</div>
    </div>
    <p>Validación cruzada 10 folds (Train 100%): Val 10-CV <strong>{cv['val_f1']*100:.2f}%</strong>, Test interno <strong>{cv['test_f1']*100:.2f}%</strong>, Oro {oro_n} medio <strong>{cv['oro927_f1']*100:.2f}%</strong>, brecha Train-Test <strong>{_fmt_brecha(cv.get('brecha_tr_te'))}</strong>.</p>
    <h3>Modelos vigentes integrados (10 folds)</h3>
    <table class="tabla-modelos">
      <thead><tr><th>Modelo</th><th>Val 10-CV</th><th>Test (11,437)</th><th>Oro {oro_n}</th><th>Brecha Tr-Te</th></tr></thead>
      <tbody>{filas}</tbody>
    </table>
    <p class="nota-alcance">Prototipo local complementario (semilla {MOTOR.meta.get('semilla', 42)}). No se conecta a Amazon ni usa calificación en estrellas. Evaluación sobre reseñas agrícolas en inglés.</p>
    """


def resumen_modelo_breve(modelo_clave=None):
    _, info = MOTOR.info_modelo(modelo_clave)
    m_reaj = info["oro_927_reajuste"]
    cv = info["cv10_sweetspot"]
    entrenamiento_n = MOTOR.meta.get("entrenamiento_n", 57181)
    ensamble_doc = MOTOR.meta.get("ensamble_docente", "7B-9B")
    oro_n = MOTOR.meta.get("oro_927_n", 927)
    return f"""
    <div class="nota-modelo">
      <strong>Modelo activo (v{escape(str(MOTOR.meta.get('version', '5.0')))}): {escape(info['nombre'])}.</strong>
      Reajustado con {entrenamiento_n:,} pseudoetiquetas ({escape(ensamble_doc)}, sin fuga de Oro).
      Evaluación externa en Oro Oficial ({oro_n}): <strong>{m_reaj['f1_macro']*100:.2f}% F1 macro</strong> y
      <strong>{m_reaj['kappa']:.3f} kappa</strong> (10-CV: {cv['oro927_f1']*100:.2f}% Oro {oro_n},
      brecha {_fmt_brecha(cv.get('brecha_tr_te'))}). Las estrellas no intervienen.
    </div>
    """


def clasificar_texto(texto, modelo_clave=None):
    texto = re.sub(r"\s+", " ", texto or "").strip()
    if not texto:
        raise gr.Error("Escribe una reseña antes de clasificar.")
    if len(texto) > 10_000:
        raise gr.Error("La reseña supera el límite de 10,000 caracteres.")
    resultado = predecir([texto], modelo_clave=modelo_clave)[0]
    producto = {
        "producto": "Reseña individual",
        "resultados": [resultado],
        "porcentajes": {etiqueta: 100.0 if resultado["prediccion"] == etiqueta else 0.0 for etiqueta in ETIQUETAS},
        "puntaje": {"Negativo": 0.0, "Neutral": 50.0, "Positivo": 100.0}[resultado["prediccion"]],
        "total": 1,
    }
    ruta_csv = guardar_csv(filas_exportacion([producto]), "resena")
    etiqueta, reseña, estado = detalle_prediccion(resultado)
    return etiqueta, gr.update(value=reseña, visible=True), estado, ruta_csv


def clasificar_html(archivo, modelo_clave=None):
    if not archivo:
        raise gr.Error("Selecciona un archivo HTML.")
    try:
        pagina = extraer_pagina_archivo(archivo)
    except (OSError, ValueError) as error:
        raise gr.Error(str(error)) from error
    if not pagina["reseñas"]:
        raise gr.Error(
            "No encontré reseñas visibles. Guarda la página del producto después de cargar su sección de opiniones."
        )

    producto = resumir_producto(pagina, modelo_clave=modelo_clave)
    etiqueta, reseña, estado = detalle_prediccion(producto["resultados"][0])
    return (
        resumen_producto_html(producto),
        gr.update(value=grafica_producto(producto), visible=True),
        gr.update(
            value=tabla_predicciones([producto]).drop(columns=["Producto"]),
            visible=True,
        ),
        gr.update(value=etiqueta, visible=True),
        gr.update(value=reseña, visible=True),
        estado,
        guardar_csv(filas_exportacion([producto]), "producto"),
        producto["resultados"],
    )


def comparar_productos(archivos, modelo_clave=None):
    if isinstance(archivos, (str, Path)):
        archivos = [archivos]
    archivos = [archivo for archivo in (archivos or []) if archivo]
    if not 2 <= len(archivos) <= 5:
        raise gr.Error("Selecciona entre 2 y 5 archivos HTML.")

    productos = []
    for archivo in archivos:
        try:
            pagina = extraer_pagina_archivo(archivo)
        except (OSError, ValueError) as error:
            raise gr.Error(str(error)) from error
        if not pagina["reseñas"]:
            raise gr.Error(
                f"No encontré reseñas visibles en {Path(archivo).name}."
            )
        productos.append(resumir_producto(pagina, modelo_clave=modelo_clave))
    return (
        resumen_comparacion_html(productos),
        gr.update(value=tabla_ranking(productos), visible=True),
        gr.update(value=grafica_comparacion(productos), visible=True),
        gr.update(
            value=tabla_predicciones(ordenar_productos(productos)), visible=True
        ),
        guardar_csv(filas_exportacion(productos), "ranking_productos"),
    )


def construir_demo():
    with gr.Blocks(title="Demo de sentimientos agrícolas", delete_cache=(3600, 3600)) as demo:
        gr.Markdown(
            "# Análisis de sentimiento en reseñas agrícolas\n"
            "Carga una página guardada de Amazon. La demo extrae las reseñas visibles "
            "y las clasifica como Positivo, Neutral o Negativo.",
            elem_classes=["encabezado-demo"],
        )
        etiqueta_selector = (
            "Modelo clasificador activo (Sweet Spot 7B-9B)"
            if MOTOR.es_v5
            else "Modelo clasificador activo (respaldo clásico v4.0)"
        )
        selector_modelo = gr.Dropdown(
            choices=MOTOR.opciones_dropdown(),
            value=MOTOR.modelo_defecto,
            label=etiqueta_selector,
        )
        nota_modelo_html = gr.HTML(resumen_modelo_breve(MOTOR.modelo_defecto))

        with gr.Tabs(selected="producto"):
            with gr.Tab("Analizar un producto", id="producto"):
                estado_producto = gr.State([])
                with gr.Row(equal_height=False):
                    with gr.Column(scale=2, elem_classes=["panel-entrada"]):
                        gr.Markdown(
                            "## 1. Carga el archivo\n"
                            "Guarda la página después de mostrar su sección de reseñas. "
                            "La demo no se conecta a Amazon."
                        )
                        archivo = gr.File(
                            label="Página del producto (.html o .htm)",
                            file_types=[".html", ".htm"],
                            type="filepath",
                            height=190,
                        )
                        boton_html = gr.Button(
                            "Analizar reseñas", variant="primary",
                            elem_classes=["boton-principal"]
                        )
                    with gr.Column(scale=3, elem_classes=["panel-resultado"]):
                        gr.Markdown("## 2. Revisa el resultado")
                        resumen_html = gr.HTML(
                            '<p class="nota-alcance">El resumen aparecerá después del análisis.</p>'
                        )
                        grafica_html = gr.BarPlot(
                            pd.DataFrame(
                                {
                                    "Sentimiento": pd.Series(dtype="str"),
                                    "Reseñas": pd.Series(dtype="int64"),
                                }
                            ),
                            x="Sentimiento",
                            y="Reseñas",
                            color="Sentimiento",
                            color_map={
                                "Negativo": ESTILOS["Negativo"]["color"],
                                "Neutral": ESTILOS["Neutral"]["color"],
                                "Positivo": ESTILOS["Positivo"]["color"],
                            },
                            title="Distribución de predicciones",
                            height=260,
                            buttons=[],
                            visible=False,
                        )

                tabla_html = gr.Dataframe(
                    headers=["Reseña", "Texto", "Predicción", "Puntuación interna", "Margen", "Revisión"],
                    label="Reseñas clasificadas. Selecciona una fila para ver el detalle",
                    interactive=False,
                    wrap=True,
                    max_height=430,
                    column_widths=[70, 420, 110, 130, 90, 90],
                    show_search="search",
                    visible=False,
                )
                with gr.Row(equal_height=False):
                    detalle_clases = gr.Label(
                        label="Puntuaciones internas de la reseña seleccionada",
                        num_top_classes=3,
                        scale=2,
                        visible=False,
                    )
                    with gr.Column(scale=3):
                        detalle_texto = gr.Textbox(
                            label="Texto completo",
                            lines=5,
                            interactive=False,
                            visible=False,
                        )
                        detalle_estado = gr.Markdown()
                descarga_html = gr.DownloadButton(
                    "Descargar predicciones CSV", variant="secondary"
                )
                boton_html.click(
                    clasificar_html,
                    [archivo, selector_modelo],
                    [
                        resumen_html,
                        grafica_html,
                        tabla_html,
                        detalle_clases,
                        detalle_texto,
                        detalle_estado,
                        descarga_html,
                        estado_producto,
                    ],
                )
                tabla_html.select(
                    seleccionar_resena,
                    estado_producto,
                    [detalle_clases, detalle_texto, detalle_estado],
                    show_progress="hidden",
                )

            with gr.Tab("Comparar productos", id="comparar"):
                gr.Markdown(
                    "## Ranking por sentimiento observado\n"
                    "Selecciona entre 2 y 5 páginas HTML de productos del mismo tipo. "
                    "Puedes elegir varios archivos en una sola ventana."
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=2, elem_classes=["panel-entrada"]):
                        archivos_comparacion = gr.File(
                            label="Páginas de productos (.html o .htm)",
                            file_count="multiple",
                            file_types=[".html", ".htm"],
                            type="filepath",
                            height=220,
                        )
                        boton_comparar = gr.Button(
                            "Comparar productos", variant="primary",
                            elem_classes=["boton-principal"]
                        )
                        gr.Markdown(
                            "El índice asigna 100 puntos a Positivo, 50 a Neutral y "
                            "0 a Negativo. Describe solo las reseñas visibles."
                        )
                    with gr.Column(scale=3, elem_classes=["panel-resultado"]):
                        resumen_comparacion = gr.HTML(
                            '<p class="nota-alcance">El ranking aparecerá después del análisis.</p>'
                        )
                        grafica_comparativa = gr.BarPlot(
                            pd.DataFrame(
                                {
                                    "Producto": pd.Series(dtype="str"),
                                    "Sentimiento": pd.Series(dtype="str"),
                                    "Porcentaje": pd.Series(dtype="float64"),
                                }
                            ),
                            x="Producto",
                            y="Porcentaje",
                            color="Sentimiento",
                            color_map={
                                "Negativo": ESTILOS["Negativo"]["color"],
                                "Neutral": ESTILOS["Neutral"]["color"],
                                "Positivo": ESTILOS["Positivo"]["color"],
                            },
                            title="Distribución por producto",
                            y_title="Porcentaje de reseñas",
                            y_lim=[0, 100],
                            height=320,
                            buttons=[],
                            visible=False,
                        )

                tabla_comparacion = gr.Dataframe(
                    label="Ranking",
                    interactive=False,
                    wrap=True,
                    max_height=360,
                    column_widths=[70, 390, 80, 90, 90, 90, 80, 90],
                    visible=False,
                )
                detalle_comparacion = gr.Dataframe(
                    label="Predicciones incluidas en el ranking",
                    interactive=False,
                    wrap=True,
                    max_height=430,
                    show_search="filter",
                    column_widths=[260, 70, 420, 110, 130, 90, 90],
                    visible=False,
                )
                descarga_comparacion = gr.DownloadButton(
                    "Descargar ranking y predicciones CSV", variant="secondary"
                )
                boton_comparar.click(
                    comparar_productos,
                    [archivos_comparacion, selector_modelo],
                    [
                        resumen_comparacion,
                        tabla_comparacion,
                        grafica_comparativa,
                        detalle_comparacion,
                        descarga_comparacion,
                    ],
                )

        with gr.Accordion("Prueba rápida con una reseña", open=False):
            gr.Markdown(
                "Escribe una reseña agrícola en inglés. Esta prueba usa el mismo modelo."
            )
            with gr.Row(equal_height=False):
                texto = gr.Textbox(
                    label="Reseña en inglés",
                    lines=6,
                    placeholder="The seeds germinated quickly and the lawn looks great...",
                    scale=3,
                )
                salida_texto = gr.Label(
                    label="Puntuaciones internas",
                    num_top_classes=3,
                    scale=2,
                )
            boton_texto = gr.Button("Clasificar reseña", variant="primary")
            texto_clasificado = gr.Textbox(
                label="Texto analizado", interactive=False, visible=False
            )
            estado_texto = gr.Markdown()
            descarga_texto = gr.DownloadButton(
                "Descargar predicción CSV", variant="secondary"
            )
            boton_texto.click(
                clasificar_texto,
                [texto, selector_modelo],
                [salida_texto, texto_clasificado, estado_texto, descarga_texto],
            )
            gr.Examples(
                examples=[
                    ["The seeds germinated quickly and the lawn looks great."],
                    ["Some seeds grew, but many areas remained bare."],
                    ["Nothing germinated and I wasted my money."],
                ],
                inputs=texto,
            )

        with gr.Accordion("Modelo, métricas y limitaciones", open=False):
            panel_modelo_html = gr.HTML(panel_modelo(MOTOR.modelo_defecto))

        selector_modelo.change(
            lambda m: (resumen_modelo_breve(m), panel_modelo(m)),
            selector_modelo,
            [nota_modelo_html, panel_modelo_html],
        )
        return demo


DEMO = construir_demo()


def main():
    parser = argparse.ArgumentParser(description="Inicia la demo local.")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    argumentos = parser.parse_args()
    DEMO.launch(
        inbrowser=not argumentos.no_browser,
        share=False,
        server_name="127.0.0.1",
        server_port=argumentos.port,
        max_file_size="25mb",
        show_error=True,
        theme=gr.themes.Soft(),
        css=CSS,
    )


if __name__ == "__main__":
    main()
