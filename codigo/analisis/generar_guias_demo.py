"""Genera las dos guías PDF de la demo desde archivos Markdown sencillos."""

import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    ListFlowable,
    ListItem,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
)


RAIZ = Path(__file__).resolve().parents[2]
FUENTES = RAIZ / "documentos/notas"
SALIDA = RAIZ / "output/pdf"
AUTOR = "Hugo Emiliano Vargas Briones"


def texto_reportlab(texto):
    limpio = html.escape(texto)
    return re.sub(
        r"`([^`]+)`",
        r'<font name="Courier">\1</font>',
        limpio,
    )


def estilos():
    base = getSampleStyleSheet()
    base.add(
        ParagraphStyle(
            "TituloGuia",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=24,
            textColor=colors.HexColor("#243447"),
            alignment=TA_CENTER,
            spaceAfter=18,
        )
    )
    base.add(
        ParagraphStyle(
            "H2Guia",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=16,
            textColor=colors.HexColor("#334e68"),
            spaceBefore=12,
            spaceAfter=5,
            keepWithNext=True,
        )
    )
    base.add(
        ParagraphStyle(
            "CuerpoGuia",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.7,
            leading=13.4,
            textColor=colors.HexColor("#202b33"),
            spaceAfter=6,
        )
    )
    base.add(
        ParagraphStyle(
            "CodigoGuia",
            parent=base["Code"],
            fontName="Courier",
            fontSize=8.6,
            leading=12,
            leftIndent=10,
            rightIndent=10,
            borderColor=colors.HexColor("#cbd5e1"),
            borderWidth=0.5,
            borderPadding=7,
            backColor=colors.HexColor("#f5f7fa"),
            spaceAfter=9,
        )
    )
    return base


def pie_pagina(lienzo, documento):
    lienzo.saveState()
    lienzo.setFont("Helvetica", 8)
    lienzo.setFillColor(colors.HexColor("#64748b"))
    lienzo.drawString(2 * cm, 1.25 * cm, AUTOR)
    lienzo.drawRightString(A4[0] - 2 * cm, 1.25 * cm, f"Página {documento.page}")
    lienzo.restoreState()


def convertir_markdown(ruta, hoja):
    elementos = []
    bloque_codigo = False
    codigo = []
    viñetas = []

    def vaciar_viñetas():
        if not viñetas:
            return
        items = [
            ListItem(Paragraph(texto_reportlab(x), hoja["CuerpoGuia"]))
            for x in viñetas
        ]
        elementos.append(
            ListFlowable(items, bulletType="bullet", leftIndent=18, bulletFontSize=7)
        )
        elementos.append(Spacer(1, 5))
        viñetas.clear()

    for linea in ruta.read_text(encoding="utf-8").splitlines():
        if linea.startswith("```"):
            if bloque_codigo:
                elementos.append(
                    Paragraph("<br/>".join(html.escape(x) for x in codigo), hoja["CodigoGuia"])
                )
                codigo.clear()
            bloque_codigo = not bloque_codigo
            continue
        if bloque_codigo:
            codigo.append(linea)
            continue
        if linea.startswith("# "):
            vaciar_viñetas()
            elementos.append(Paragraph(texto_reportlab(linea[2:]), hoja["TituloGuia"]))
            elementos.append(Paragraph(AUTOR, hoja["CuerpoGuia"]))
            continue
        if linea.startswith("## "):
            vaciar_viñetas()
            elementos.append(Paragraph(texto_reportlab(linea[3:]), hoja["H2Guia"]))
            continue
        if linea.startswith("- "):
            viñetas.append(linea[2:])
            continue
        if not linea.strip():
            vaciar_viñetas()
            continue
        vaciar_viñetas()
        elementos.append(Paragraph(texto_reportlab(linea), hoja["CuerpoGuia"]))
    vaciar_viñetas()
    return elementos


def generar(nombre_fuente, nombre_salida, titulo):
    hoja = estilos()
    salida = SALIDA / nombre_salida
    salida.parent.mkdir(parents=True, exist_ok=True)
    documento = SimpleDocTemplate(
        str(salida),
        pagesize=A4,
        rightMargin=1.7 * cm,
        leftMargin=1.7 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
        title=titulo,
        author=AUTOR,
    )
    elementos = convertir_markdown(FUENTES / nombre_fuente, hoja)
    documento.build(elementos, onFirstPage=pie_pagina, onLaterPages=pie_pagina)
    print(f"Guía creada: {salida}")


def main():
    generar(
        "guia_demo_sentimientos_agricolas.md",
        "guia_demo_sentimientos_agricolas.pdf",
        "Guía de la demo de sentimientos agrícolas",
    )
    generar(
        "guia_codigo_demo_sentimientos_agricolas.md",
        "guia_codigo_demo_sentimientos_agricolas.pdf",
        "Guía del código de la demo de sentimientos agrícolas",
    )


if __name__ == "__main__":
    main()
