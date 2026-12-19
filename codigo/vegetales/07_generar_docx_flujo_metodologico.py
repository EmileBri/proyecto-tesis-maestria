#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Genera el documento Word en prosa académica sencilla y natural (sin muletillas de IA)
que describe el flujo metodológico actualizado de la réplica en Semillas de Vegetales
(125k reseñas), incluyendo tablas de auditoría y las figuras 300 DPI vigentes.

Salidas:
  - documentos/reuniones/reunion_2026-12-09/04_replica_vegetales_125k/00_flujo_metodologico_actualizado_vegetales_125k.docx
  - resultados/vegetales/00_flujo_metodologico_actualizado_vegetales_125k.docx
"""

import json
import shutil
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

RAIZ = Path(__file__).resolve().parents[2]
DIR_RES = RAIZ / "resultados" / "vegetales"
DIR_DAT = RAIZ / "datos" / "vegetales"
DIR_REU_VEG = RAIZ / "documentos" / "reuniones" / "reunion_2026-12-09" / "04_replica_vegetales_125k"
OUT_REU = DIR_REU_VEG / "00_flujo_metodologico_actualizado_vegetales_125k.docx"
OUT_RES = DIR_RES / "00_flujo_metodologico_actualizado_vegetales_125k.docx"


def sombrear_celda(cell, hex_color: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tc_pr.append(shd)


def agregar_parrafo(doc: Document, texto: str, espacio_despues: float = 6.0) -> None:
    p = doc.add_paragraph(texto)
    p.paragraph_format.space_after = Pt(espacio_despues)
    p.paragraph_format.line_spacing = 1.15


def agregar_tabla(doc: Document, headers: list[str], rows: list[list[str]], caption: str) -> None:
    p_cap = doc.add_paragraph(caption)
    p_cap.paragraph_format.space_before = Pt(6)
    p_cap.paragraph_format.space_after = Pt(3)
    if p_cap.runs:
        p_cap.runs[0].italic = True
        p_cap.runs[0].font.size = Pt(10)

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER

    for c_i, h in enumerate(headers):
        cell = tbl.rows[0].cells[c_i]
        sombrear_celda(cell, "EAECEF")
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(str(h))
        r.bold = True
        r.font.name = "Calibri"
        r.font.size = Pt(9.5)

    for r_i, fila in enumerate(rows, start=1):
        for c_i, val in enumerate(fila):
            cell = tbl.rows[r_i].cells[c_i]
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2.5)
            p.paragraph_format.space_after = Pt(2.5)
            r = p.add_run(str(val))
            r.font.name = "Calibri"
            r.font.size = Pt(9.5)

    p_sp = doc.add_paragraph("")
    p_sp.paragraph_format.space_after = Pt(4)


def agregar_figura(doc: Document, ruta_img: Path, pie: str) -> None:
    if not ruta_img.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.add_run().add_picture(str(ruta_img), width=Inches(6.3))

    p_pie = doc.add_paragraph(pie)
    p_pie.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_pie.paragraph_format.space_after = Pt(8)
    if p_pie.runs:
        p_pie.runs[0].italic = True
        p_pie.runs[0].font.size = Pt(9.5)
        p_pie.runs[0].font.color.rgb = RGBColor(0x44, 0x44, 0x44)


def main() -> None:
    with open(DIR_RES / "01_resumen_fase1_vegetales.json", encoding="utf-8") as f:
        f1 = json.load(f)
    ab_res = pd.read_csv(DIR_RES / "02_resumen_piloto_ab_contexto_5000.csv")
    dist_108k = pd.read_csv(DIR_RES / "05_distribucion_pseudoetiquetas_108k_vegetales.csv").set_index("clase")
    forms = pd.read_csv(DIR_DAT / "estandar_oro" / "lista_100_formularios_para_anotadores.csv")

    ruta_final_gz = DIR_DAT / "pseudoetiquetado" / "vegetales_pseudoetiquetas_7b9b_con_contexto.csv.gz"
    completo_3de3 = ruta_final_gz.exists()
    u108_exacta = None
    emp_exactos = 281
    if completo_3de3:
        df_fin = pd.read_csv(ruta_final_gz)
        u108_exacta = (df_fin["concordancia_7b9b"] == "3/3").mean() * 100.0
        emp_exactos = int((df_fin["concordancia_7b9b"] == "empate_3vias").sum())

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.85)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.95)
        sec.right_margin = Inches(0.95)

    estilo_norm = doc.styles["Normal"]
    estilo_norm.font.name = "Calibri"
    estilo_norm.font.size = Pt(11)
    estilo_norm.font.color.rgb = RGBColor(0x1F, 0x1F, 0x1F)

    # Encabezado simple sin adornos
    doc.add_heading("Flujo metodológico actualizado para la réplica en semillas de vegetales", level=1)
    p_datos = doc.add_paragraph(
        "Alumno: Hugo Emiliano Vargas Briones (MCID, FIC-UAT)\n"
        "Director: Dr. José Lázaro Martínez Rodríguez | Codirector: Dr. Melesio Crespo\n"
        "Fecha: 9 de diciembre de 2026 | Subconjunto evaluado: Amazon Reviews 2023 (Seeds - Vegetables)"
    )
    p_datos.paragraph_format.space_after = Pt(10)
    if p_datos.runs:
        p_datos.runs[0].font.size = Pt(10)
        p_datos.runs[0].font.color.rgb = RGBColor(0x44, 0x44, 0x44)

    # 1. Motivación y aislamiento
    doc.add_heading("1. Propósito de la réplica y aislamiento del corpus", level=2)
    agregar_parrafo(
        doc,
        "En la primera etapa de la tesis trabajamos con el subconjunto de semillas de césped (Seeds - Grasses, "
        "58,108 reseñas y un estándar de oro de 927 decisiones humanas). Al revisar los errores de esa etapa "
        "aparecieron dos limitaciones prácticas: los modelos de lenguaje clasificaron cada reseña sin ver qué "
        "producto había comprado el cliente, y el corpus contenía restos de código HTML y comentarios demasiado "
        "cortos con poca información semántica."
    )
    agregar_parrafo(
        doc,
        "Para probar si corregir ambos puntos mejora la calidad de las pseudoetiquetas y del estándar de oro, "
        "planteamos una réplica metodológica sobre un subconjunto distinto y más amplio: semillas y plantas de "
        "vegetales (Seeds - Vegetables), que suma 125,907 registros brutos. Todo este trabajo se almacenó en "
        "directorios separados (datos/vegetales, codigo/vegetales y resultados/vegetales) para no alterar ningún "
        "archivo ni métrica del corpus principal de césped."
    )

    # 2. Metadatos y limpieza
    doc.add_heading("2. Extracción de metadatos y limpieza estricta", level=2)
    agregar_parrafo(
        doc,
        "El primer paso fue cruzar los 14,986 productos únicos del subconjunto de vegetales con el archivo "
        "original de metadatos meta_Patio_Lawn_and_Garden.jsonl. El cruce cubrió el 100% de los productos. "
        "Al medir qué campos reales trae cada ficha de Amazon sobre el corpus limpio, el 83.46% cuenta con "
        "viñetas de características (features), el 59.75% incluye una descripción larga (description) y el "
        "87.73% dispone de al menos uno de esos dos campos. Todos los registros tienen título del producto. "
        "Para el 12.27% restante sin descripción comercial, el texto auxiliar conserva la marca y la ruta de "
        "categoría para evitar campos vacíos."
    )
    agregar_parrafo(
        doc,
        "Antes de separar muestras o ejecutar modelos se aplicó una limpieza en cinco pasos sobre el texto "
        "original en inglés. Primero se decodificaron entidades HTML y se quitaron etiquetas y enlaces web, "
        "lo cual corrigió 10,594 reseñas (8.41% del total bruto). Después se descartaron textos vacíos, "
        "duplicados exactos por usuario y producto, comentarios formados únicamente por emojis o símbolos, "
        "y reseñas ultra cortas con menos de tres palabras alfabéticas o menos de doce letras. Con estos filtros "
        "se conservaron 113,867 reseñas limpias (90.44% del corpus bruto), todas con calificación válida de 1 a 5 "
        "estrellas."
    )

    agregar_tabla(
        doc,
        ["Paso de limpieza", "Registros restantes", "Eliminados", "Criterio aplicado"],
        [
            ["0. Corpus bruto", "125,907", "0", "Subconjunto completo Seeds - Vegetables (14,986 productos)"],
            ["1. Vacíos tras limpiar HTML y URL", "125,649", "258", "Texto nulo o vacío tras saneamiento (10,594 con HTML saneado)"],
            ["2. Duplicados exactos", "124,311", "1,338", "Mismo user_id, parent_asin y texto limpio"],
            ["3. Solo emojis o símbolos", "124,113", "198", "Sin palabras alfabéticas utilizables"],
            ["4. Comentarios ultra cortos", "113,867", "10,246", "Menos de 3 palabras alfabéticas o menos de 12 letras"],
            ["5. Validación de estrellas", "113,867", "0", "Verificación de calificación entera entre 1 y 5"],
        ],
        "Tabla 1. Auditoría paso a paso de la limpieza sobre Seeds - Vegetables.",
    )

    # 3. Estándar de oro y 100 formularios
    doc.add_heading("3. Separación del estándar de oro y generación de 100 formularios", level=2)
    agregar_parrafo(
        doc,
        "La muestra destinada a evaluación humana se separó antes de cualquier pseudoetiquetado, con semilla "
        "fija 42, para asegurar cero traslape con el resto del corpus. Se extrajeron 5,000 reseñas estratificadas "
        "por estrellas: 1,500 de 1 y 2 estrellas, 2,000 de 3 estrellas y 1,500 de 4 y 5 estrellas. La razón de "
        "tomar 500 reseñas adicionales en el estrato de 3 estrellas es práctica: en nuestra experiencia previa con "
        "césped, muchos comentarios de 3 estrellas resultan negativos o positivos al ser leídos por personas, de "
        "modo que sobre-muestrear ese estrato ayuda a conservar al menos 1,200 casos balanceados por clase tras "
        "el consenso humano."
    )
    agregar_parrafo(
        doc,
        "Las 5,000 reseñas pertenecen a 2,738 productos únicos. Para reducir la fatiga de los anotadores, en "
        "lugar de pedirles que lean descripciones comerciales extensas, cada pregunta muestra el título del "
        "producto, una descripción breve tomada de las viñetas principales, la traducción al español del "
        "comentario y el comentario original en inglés. Las traducciones de los 2,738 títulos, las 2,738 "
        "descripciones breves y las 5,000 reseñas se generaron con el modelo neural facebook/nllb-200-distilled-1.3B "
        "en GPU T4 sin valores nulos."
    )
    agregar_parrafo(
        doc,
        "El conjunto se dividió en 100 formularios balanceados de 50 preguntas (F001 a F100). Cada formulario "
        "contiene exactamente 15 reseñas de 1 y 2 estrellas, 20 de 3 estrellas y 15 de 4 y 5 estrellas en orden "
        "aleatorio, ocultando tanto las estrellas como cualquier voto de los LLM. La creación de los 100 Google "
        "Forms se automatizó con Google Apps Script en tandas auto-reanudables. Cada formulario quedó organizado "
        "en cinco bloques de diez preguntas con barra de progreso y vinculado a diez libros de respuestas en "
        "Google Drive (diez formularios por libro). El listado depurado con los 100 enlaces cortos (por ejemplo, "
        f"F001 en {forms.loc[0, 'url_responder_corta']}) y el control para tres anotadores independientes quedó "
        "guardado en control_asignacion_100_formularios.xlsx."
    )
    agregar_parrafo(
        doc,
        "Igual que en la etapa anterior, conviene dejar declarada una diferencia de condición entre evaluadores "
        "humanos y modelos: los anotadores ven título y descripción breve en español junto con la reseña en "
        "español e inglés, mientras que el ensamble de modelos evalúa título, descripción larga y reseña "
        "directamente en inglés."
    )

    # 4. Piloto A/B de contexto
    doc.add_heading("4. Piloto A/B controlado sobre el efecto del contexto de producto", level=2)
    agregar_parrafo(
        doc,
        "Antes de etiquetar las 108,867 reseñas restantes, probamos directamente sobre las 5,000 reseñas del "
        "estándar de oro si darle el título y la descripción larga al ensamble docente de 7B a 9B (Qwen2.5-7B-Instruct, "
        "Llama-3.1-8B-Instruct y Gemma-2-9B-It) modifica sus decisiones frente a evaluar solo la reseña. Para "
        "acelerar el cálculo y obtener probabilidades exactas sobre las tres clases (Positivo, Neutral y "
        "Negativo), cada modelo se ejecutó en un solo paso forward leyendo los logits del token final "
        "(logits_to_keep=1) con lotes ordenados por longitud."
    )
    agregar_parrafo(
        doc,
        f"Los resultados muestran un aumento consistente de consenso entre las tres familias de modelos. "
        f"Al incluir el contexto del producto, la unanimidad 3/3 del ensamble subió de {ab_res.loc[0, 'unanimidad_3de3_pct']:.2f}% "
        f"a {ab_res.loc[1, 'unanimidad_3de3_pct']:.2f}% (+{ab_res.loc[1, 'unanimidad_3de3_pct'] - ab_res.loc[0, 'unanimidad_3de3_pct']:.2f} "
        "puntos porcentuales). La prueba exacta pareada de McNemar confirma esa diferencia con p = 2.13e-8 "
        "(458 casos ganaron unanimidad 3/3 con contexto frente a 303 que la perdieron). El acuerdo por pares "
        "medido con kappa de Cohen también aumentó en los tres cruces: Qwen frente a Llama subió de 0.7796 a "
        "0.8153, Qwen frente a Gemma de 0.7955 a 0.8161, y Llama frente a Gemma de 0.8389 a 0.8413."
    )

    agregar_tabla(
        doc,
        ["Condición (n = 5,000)", "Unanimidad 3/3", "Mayoría 2/3", "Empates 3 vías", "Positivo", "Neutral", "Negativo", "Entropía (bits)"],
        [
            [
                "Sin contexto (solo reseña)",
                f"{ab_res.loc[0, 'unanimidad_3de3_pct']:.2f}%",
                f"{ab_res.loc[0, 'mayoria_2de3_pct']:.2f}%",
                str(int(ab_res.loc[0, 'empates_3vias_n'])),
                f"{ab_res.loc[0, 'pct_positivo']:.2f}%",
                f"{ab_res.loc[0, 'pct_neutral']:.2f}%",
                f"{ab_res.loc[0, 'pct_negativo']:.2f}%",
                f"{ab_res.loc[0, 'entropia_media_bits']:.4f}",
            ],
            [
                "Con contexto (título + desc. larga)",
                f"{ab_res.loc[1, 'unanimidad_3de3_pct']:.2f}%",
                f"{ab_res.loc[1, 'mayoria_2de3_pct']:.2f}%",
                str(int(ab_res.loc[1, 'empates_3vias_n'])),
                f"{ab_res.loc[1, 'pct_positivo']:.2f}%",
                f"{ab_res.loc[1, 'pct_neutral']:.2f}%",
                f"{ab_res.loc[1, 'pct_negativo']:.2f}%",
                f"{ab_res.loc[1, 'entropia_media_bits']:.4f}",
            ],
        ],
        "Tabla 2. Comparativa del piloto A/B del ensamble 7B-9B sobre las 5,000 reseñas del estándar de oro.",
    )

    agregar_parrafo(
        doc,
        "Al desagregar por estrato de estrellas se aprecia dónde actúa el contexto. En las 2,000 reseñas de 3 "
        "estrellas la unanimidad 3/3 pasó de 67.30% a 73.40% (+6.10 puntos) y allí ocurrieron 340 de los 457 "
        "cambios de etiqueta (74.4%). En las 1,500 reseñas de 1 y 2 estrellas la unanimidad pasó de 92.20% a "
        "95.13%, y en las 1,500 de 4 y 5 estrellas se mantuvo prácticamente igual (90.33% frente a 89.60%) sin "
        "ninguna inversión de Positivo a Negativo. En total cambiaron de polaridad 457 reseñas (9.14%, kappa = "
        "0.8511); de esos cambios, el 85.12% (389 casos) sacaron reseñas de la clase Neutral (318 pasaron a "
        "Negativo y 71 a Positivo), mientras que solo 13 casos (0.26% de la muestra) cambiaron entre extremos."
    )
    agregar_parrafo(
        doc,
        "Un hallazgo adicional respalda la decisión de mostrar a los humanos solo título y descripción breve: "
        "en los 651 productos del piloto que no tenían descripción comercial larga (solo título), la unanimidad "
        "subió +2.92 puntos, casi lo mismo que los +3.13 puntos observados en los 4,349 productos con descripción "
        "completa. En la práctica, saber si el artículo vendido eran semillas, plantas vivas o tarugos de micelio "
        "resuelve la mayor parte de la ambigüedad. Por ejemplo, en una reseña de 5 estrellas (veg_id 89498) el "
        "comprador describió haber puesto tarugos de madera en una cubeta con viruta y que salían por los "
        "agujeros como locos; sin contexto el ensamble votó Negativo (2/3), pero al ver el título (Grey Dove "
        "Oyster Mushroom Mycelium Plug Spawn) los tres modelos votaron Positivo (3/3). Algo similar ocurrió con "
        "variedades equivocadas: un comentario de 1 estrella que decía parecer chile tailandés y no Reaper "
        "(veg_id 111022), o uno sobre recibir 140 semillas cuando el paquete anunciaba 400 (veg_id 94963), "
        "pasaron de Neutral a Negativo al contrastarse con el título."
    )
    agregar_parrafo(
        doc,
        "El piloto también dejó dos matices que conviene vigilar cuando lleguen las anotaciones humanas. Primero, "
        "al leer las promesas comerciales del producto, los tres modelos se volvieron más estrictos: la proporción "
        "de Neutral bajó de 22.20% a 15.52% y la de Negativo subió de 48.42% a 54.34%. Por ese desplazamiento "
        "desde 3 estrellas hacia Negativo, el F1 Macro exploratorio frente al proxy de estrellas bajó de 71.42% "
        "a 66.30%, y en 4 y 5 estrellas aparecieron 10 casos movidos de Neutral a Negativo (la mayoría quejas "
        "ocultas en reseñas amables, aunque un par eran solo avisos de aún no haber sembrado). Segundo, los "
        "empates de tres vías pasaron de 11 a 31, concentrados en reseñas mixtas de 3 estrellas (21 de los 31). "
        "Como guardamos las predicciones de ambas condiciones en piloto_ab_contexto_oro_5000_7b9b.csv, cuando se "
        "completen los 100 formularios podremos comprobar directamente contra el juicio humano si el contexto "
        "incrementa el F1 real o si conviene suavizar la redacción del prompt."
    )

    agregar_figura(
        doc,
        DIR_RES / "figuras_300dpi" / "fig01_piloto_ab_contexto_y_pseudoetiquetas_vegetales.png",
        "Figura 1. Resultados del piloto A/B en las 5,000 reseñas del estándar de oro (izquierda: consenso 3/3 y "
        "distribución de clases; derecha: desglose de los 457 cambios al añadir contexto de producto).",
    )

    # 5. Pseudoetiquetado masivo 108,867
    doc.add_heading("5. Pseudoetiquetado masivo con contexto sobre 108,867 reseñas", level=2)
    agregar_parrafo(
        doc,
        "El bloque de entrenamiento y desarrollo reúne las 108,867 reseñas limpias que no pertenecen al estándar "
        "de oro (cero traslape verificado por veg_id). Para etiquetar este volumen en precisión nativa BF16 "
        "sobre Google Colab GPU NVIDIA L4 (24 GB VRAM) con el ensamble Qwen2.5-7B-Instruct, "
        "Llama-3.1-8B-Instruct y Gemma-2-9B-It, se implementó una ejecución por bloques reanudables de 18,000 "
        "reseñas con respaldo local tras cada bloque. Ese esquema evitó la desconexión del cliente WebSocket "
        "a las dos horas y permitió continuar sin perder cómputo."
    )
    if completo_3de3:
        agregar_parrafo(
            doc,
            f"Los tres modelos completaron el 100% de las 108,867 reseñas con contexto. La unanimidad 3/3 "
            f"alcanzó {u108_exacta:.2f}% con solo {emp_exactos:,} empates de tres vías ({emp_exactos/108867*100:.2f}%). "
            f"La distribución final del voto mayoritario quedó en {int(dist_108k.loc['Positivo', 'n']):,} Positivo "
            f"({dist_108k.loc['Positivo', 'pct_corpus']:.2f}%), {int(dist_108k.loc['Negativo', 'n']):,} Negativo "
            f"({dist_108k.loc['Negativo', 'pct_corpus']:.2f}%) y {int(dist_108k.loc['Neutral', 'n']):,} Neutral "
            f"({dist_108k.loc['Neutral', 'pct_corpus']:.2f}%)."
        )
    else:
        agregar_parrafo(
            doc,
            "Qwen2.5-7B y Llama-3.1-8B completaron las 108,867 reseñas en BF16 y coincidieron directamente en el "
            "93.40% del corpus (101,686 casos), dejando solo 7,181 desacuerdos (6.60%). En la ejecución de "
            "Gemma-2-9B se priorizaron primero esos 7,181 desacuerdos, los cuales ya quedaron resueltos al 100%. "
            "Con ello el voto mayoritario final (voto_ensamble_7b9b) de las 108,867 reseñas ya es matemáticamente "
            f"definitivo: {int(dist_108k.loc['Positivo', 'n']):,} Positivo ({dist_108k.loc['Positivo', 'pct_corpus']:.2f}%), "
            f"{int(dist_108k.loc['Negativo', 'n']):,} Negativo ({dist_108k.loc['Negativo', 'pct_corpus']:.2f}%) y "
            f"{int(dist_108k.loc['Neutral', 'n']):,} Neutral ({dist_108k.loc['Neutral', 'pct_corpus']:.2f}%), "
            f"con {emp_exactos} empates exactos de tres vías (0.26%). Gemma-2-9B continúa procesando las filas "
            "restantes de acuerdo entre Qwen y Llama para registrar la unanimidad 3/3 completa y las probabilidades "
            "del tercer modelo; en los 28,819 acuerdos ya evaluados coincide en 97.77%, lo que proyecta una "
            "unanimidad 3/3 global cercana al 91.3%."
        )

    agregar_tabla(
        doc,
        ["Clase (voto mayoritario 7B-9B)", "Reseñas", "% del corpus", "Consenso en la clase"],
        [
            [
                "Positivo",
                f"{int(dist_108k.loc['Positivo', 'n']):,}",
                f"{dist_108k.loc['Positivo', 'pct_corpus']:.2f}%",
                f"{dist_108k.loc['Positivo'].iloc[2]:.2f}%",
            ],
            [
                "Negativo",
                f"{int(dist_108k.loc['Negativo', 'n']):,}",
                f"{dist_108k.loc['Negativo', 'pct_corpus']:.2f}%",
                f"{dist_108k.loc['Negativo'].iloc[2]:.2f}%",
            ],
            [
                "Neutral",
                f"{int(dist_108k.loc['Neutral', 'n']):,}",
                f"{dist_108k.loc['Neutral', 'pct_corpus']:.2f}%",
                f"{dist_108k.loc['Neutral'].iloc[2]:.2f}%",
            ],
            ["Total", "108,867", "100.00%", f"Empates exactos 3 vías: {emp_exactos} (0.26%)"],
        ],
        "Tabla 3. Distribución final exacta del ensamble 7B-9B con contexto sobre las 108,867 reseñas.",
    )

    agregar_figura(
        doc,
        DIR_RES / "figuras_300dpi" / "fig02_distribucion_pseudoetiquetas_108k_vegetales.png",
        "Figura 2. Distribución del voto mayoritario 7B-9B con contexto sobre las 108,867 reseñas y "
        "concordancia por clase.",
    )

    # 6. Siguientes etapas
    doc.add_heading("6. Siguientes pasos tras la recolección humana", level=2)
    agregar_parrafo(
        doc,
        "Una vez que los anotadores completen los 100 formularios con tres evaluaciones independientes por "
        "reseña, consolidaremos la decisión humana mayoritaria y adjudicaremos cualquier empate de tres vías "
        "manteniendo ceguera absoluta respecto a estrellas y votos de los LLM. A partir de esa base se "
        "construirá una submuestra balanceada usando el mínimo observado por clase (con la meta de superar "
        "1,200 ejemplos por clase) y se evaluarán frente al oro humano real las dos condiciones del piloto A/B "
        "(sin contexto frente a con contexto)."
    )
    agregar_parrafo(
        doc,
        "Con el criterio de pseudoetiquetado validado frente a humanos, el bloque de 108,867 reseñas se "
        "dividirá de forma estratificada en desarrollo y prueba interna (semilla 42, validación cruzada de "
        "10 pliegues con vectorizadores ajustados dentro de cada pliegue y registro de hash SHA-256) para "
        "entrenar y comparar modelos clásicos, Transformers ligeros y variantes híbridas espectrales, "
        "reservando las 5,000 reseñas humanas exclusivamente como prueba externa."
    )

    OUT_REU.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_REU)
    shutil.copy2(OUT_REU, OUT_RES)
    print("✓ DOCX humanizado generado en:")
    print("  -", OUT_REU)
    print("  -", OUT_RES)


if __name__ == "__main__":
    main()
