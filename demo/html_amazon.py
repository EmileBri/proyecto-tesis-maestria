"""Extractor offline de reseñas visibles desde páginas HTML guardadas de Amazon."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

LIMITE_HTML = 25 * 1024 * 1024
GANCHOS = {
    "reviewText": "texto",
    "review-body": "texto",
}
ELEMENTOS_VACIOS = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}
RUIDO_EXACTO = (
    "Brief content visible, double tap to read full content.",
    "Full content visible, double tap to read brief content.",
)
PATRON_BOTON_UI = re.compile(
    r"(?:^|\s)(?:Read more|Read less|Leer m[aá]s|Leer menos)(?:\s+(?:Report|Informar))?\s*$",
    re.IGNORECASE,
)


class AmazonReviewParser(HTMLParser):
    """Recorre el HTML buscando bloques `data-hook="review"` y su texto visible."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.reseñas = []
        self._en_reseña = False
        self._profundidad_reseña = 0
        self._campo = None
        self._profundidad_campo = 0
        self._actual = None
        self.titulo_pagina = ""
        self._en_titulo = False
        self._partes_titulo = []

    def handle_starttag(self, tag, attrs):
        atributos = dict(attrs)
        gancho = atributos.get("data-hook")

        if not self._en_reseña:
            if tag == "meta" and atributos.get("property") == "og:title":
                self.titulo_pagina = (atributos.get("content") or "").strip()
            elif tag == "title":
                self._en_titulo = True
            if gancho == "review":
                self._en_reseña = True
                self._profundidad_reseña = 1
                self._actual = {"texto": []}
            return

        if tag in ELEMENTOS_VACIOS:
            if tag == "br" and self._campo:
                self._actual[self._campo].append(" ")
            return

        self._profundidad_reseña += 1
        if self._campo:
            self._profundidad_campo += 1
        elif gancho in GANCHOS:
            self._campo = GANCHOS[gancho]
            self._profundidad_campo = 1

    def handle_startendtag(self, tag, attrs):
        atributos = dict(attrs)
        if not self._en_reseña and tag == "meta" and atributos.get("property") == "og:title":
            self.titulo_pagina = (atributos.get("content") or "").strip()
        elif self._en_reseña and tag == "br" and self._campo:
            self._actual[self._campo].append(" ")

    def handle_data(self, data):
        if self._en_titulo:
            self._partes_titulo.append(data)
        if self._en_reseña and self._campo:
            self._actual[self._campo].append(data)

    def handle_endtag(self, tag):
        if tag == "title" and self._en_titulo:
            self._en_titulo = False
            if not self.titulo_pagina:
                self.titulo_pagina = limpiar_texto(self._partes_titulo)
        if not self._en_reseña or tag in ELEMENTOS_VACIOS:
            return

        if self._campo:
            self._profundidad_campo -= 1
            if self._profundidad_campo == 0:
                self._campo = None

        self._profundidad_reseña -= 1
        if self._profundidad_reseña == 0:
            self.cerrar_reseña_actual()

    def cerrar_reseña_actual(self):
        if self._actual is not None:
            self.reseñas.append(
                {campo: limpiar_texto(partes) for campo, partes in self._actual.items()}
            )
        self._en_reseña = False
        self._profundidad_reseña = 0
        self._campo = None
        self._profundidad_campo = 0
        self._actual = None


def limpiar_texto(partes):
    texto = " ".join(parte.strip() for parte in partes if parte.strip())
    for frase in RUIDO_EXACTO:
        texto = texto.replace(frase, " ")
    # Solo quita textos de botón al final del bloque para no mutilar frases reales.
    texto = PATRON_BOTON_UI.sub(" ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def extraer_pagina_html(contenido):
    parser = AmazonReviewParser()
    parser.feed(contenido)
    parser.close()
    if parser._en_reseña and parser._actual:
        parser.cerrar_reseña_actual()

    resultado = []
    vistos = set()
    for reseña in parser.reseñas:
        texto = reseña["texto"]
        if texto and texto not in vistos:
            vistos.add(texto)
            resultado.append({"texto": texto})
    return {"titulo": parser.titulo_pagina, "reseñas": resultado}


def extraer_resenas_html(contenido):
    return extraer_pagina_html(contenido)["reseñas"]


def validar_archivo_html(ruta):
    archivo = Path(ruta)
    if not archivo.is_file():
        raise ValueError(f"No se encontró un archivo válido en: {archivo}")
    if archivo.suffix.lower() not in {".html", ".htm"}:
        raise ValueError("El archivo debe tener extensión .html o .htm.")
    if archivo.stat().st_size > LIMITE_HTML:
        raise ValueError("El HTML supera el límite de 25 MB.")
    return archivo


def limpiar_nombre_producto(titulo, archivo):
    nombre = titulo.strip() if titulo else archivo.stem
    nombre = re.sub(r"^Amazon(?:\.[^\s:|]+)?\s*[:|]\s*", "", nombre).strip()
    nombre = re.sub(r"\s*[:|]\s*Amazon(?:\.[^\s]+)?.*$", "", nombre).strip()
    return nombre[:140] or archivo.stem[:140]


def extraer_pagina_archivo(ruta):
    archivo = validar_archivo_html(ruta)
    contenido = archivo.read_text(encoding="utf-8", errors="replace")
    pagina = extraer_pagina_html(contenido)
    pagina["producto"] = limpiar_nombre_producto(pagina["titulo"], archivo)
    return pagina


def extraer_resenas_archivo(ruta):
    return extraer_pagina_archivo(ruta)["reseñas"]
